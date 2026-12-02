#!/usr/bin/env python3
"""
Main training script for residual encoder.

Usage:
    # Single GPU
    python scripts/train.py exp_name=my_experiment

    # Multi-GPU with torchrun
    torchrun --nproc_per_node=4 scripts/train.py exp_name=my_experiment

    # With config overrides
    python scripts/train.py \
        exp_name=exp001 \
        model.residual_tokenizer.num_latent_tokens=32 \
        training.lr=1e-4
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader

from vcvu.models import VCVUModel
from vcvu.data import (
    AffineDistributedSampler,
    DummyResidualDataset,
    GOPResidualDataset,
    discover_dataset_sources,
    residual_collate_fn,
)
from vcvu.training import Trainer
from vcvu.utils import (
    setup_logging,
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    get_rank,
    set_seed,
    seed_worker,
    log_env_info,
)
from vcvu.utils.logging import setup_wandb
from vcvu.utils.distributed import wrap_model_ddp
from vcvu.utils.seed import get_generator
from vcvu.utils.config import resolve_sources, validate_training_config


def build_dataloaders(cfg: DictConfig, is_distributed: bool):
    """Build training and validation dataloaders and return loader bundle."""
    data_cfg = cfg.data
    train_cfg = cfg.training
    curriculum_cfg = train_cfg.get("curriculum", None)
    curriculum_enabled = bool(curriculum_cfg and curriculum_cfg.get("enabled", False))

    # Build datasets based on configuration
    dataset_type = data_cfg.dataset.type
    
    if dataset_type == "gop_residual":
        # Real GOP dataset from processed videos
        reference_frame_mode = data_cfg.get("reference_frame_mode", "i_frame")
        eval_first_ref_only = bool(data_cfg.get("eval_first_ref_only", False))
        cache_cfg = data_cfg.get("cache", None)
        cache_enabled = True
        cache_dir = None
        if cache_cfg is not None:
            cache_enabled = bool(cache_cfg.get("enabled", True))
            cache_dir = cache_cfg.get("dir", None)
        index_build_num_workers = int(data_cfg.get("index_build_num_workers", 1))
        index_build_chunksize = int(data_cfg.get("index_build_chunksize", 64))
        index_build_progress_interval = int(
            data_cfg.get("index_build_progress_interval", 10)
        )

        sources = resolve_sources(data_cfg) if data_cfg.get("sources", None) else None
        parent_roots_cfg = data_cfg.get("gop_data_parent_roots", None)
        if parent_roots_cfg and sources is None:
            if isinstance(parent_roots_cfg, (str, Path)):
                parent_roots = [str(parent_roots_cfg)]
            else:
                parent_roots = list(parent_roots_cfg)
            dataset_index_filename = str(
                data_cfg.get("dataset_index_filename", "dataset_index.json")
            )
            video_roots_cfg = data_cfg.get("video_roots", None)
            if video_roots_cfg is None:
                raise ValueError(
                    "data.video_roots is required when data.gop_data_parent_roots is set"
                )
            video_roots_container = OmegaConf.to_container(
                video_roots_cfg, resolve=True
            )
            if not isinstance(video_roots_container, dict):
                raise ValueError("data.video_roots must be a mapping")
            video_roots = {str(k): str(v) for k, v in video_roots_container.items()}
            sources = discover_dataset_sources(
                parent_roots=[str(p) for p in parent_roots],
                video_roots=video_roots,
                dataset_index_filename=dataset_index_filename,
            )

        train_dataset = GOPResidualDataset(
            gop_data_root=data_cfg.get("gop_data_root", None),
            video_root=data_cfg.get("video_root", None),
            dataset_index_path=data_cfg.get("dataset_index_path", None),
            max_residual_frames=data_cfg.max_residual_frames,
            curriculum_enabled=curriculum_enabled,
            reference_frame_mode=reference_frame_mode,
            image_size=data_cfg.image_size,
            block_size=data_cfg.block_size,
            split="train",
            val_ratio=data_cfg.val_split,
            seed=cfg.seed,
            eval_first_ref_only=False,
            cache_enabled=cache_enabled,
            cache_dir=cache_dir,
            cache_eval_first_ref_only=eval_first_ref_only,
            sources=sources,
            index_build_num_workers=index_build_num_workers,
            index_build_chunksize=index_build_chunksize,
            index_build_progress_interval=index_build_progress_interval,
        )
        
        val_dataset = GOPResidualDataset(
            gop_data_root=data_cfg.get("gop_data_root", None),
            video_root=data_cfg.get("video_root", None),
            dataset_index_path=data_cfg.get("dataset_index_path", None),
            max_residual_frames=data_cfg.max_residual_frames,
            curriculum_enabled=curriculum_enabled,
            reference_frame_mode=reference_frame_mode,
            image_size=data_cfg.image_size,
            block_size=data_cfg.block_size,
            split="val",
            val_ratio=data_cfg.val_split,
            seed=cfg.seed,
            eval_first_ref_only=eval_first_ref_only,
            cache_enabled=cache_enabled,
            cache_dir=cache_dir,
            cache_eval_first_ref_only=eval_first_ref_only,
            sources=sources,
            index_build_num_workers=index_build_num_workers,
            index_build_chunksize=index_build_chunksize,
            index_build_progress_interval=index_build_progress_interval,
        )
    
    elif dataset_type == "dummy":
        # Dummy dataset for testing
        train_dataset = DummyResidualDataset(
            num_samples=1000,
            max_residual_frames=data_cfg.max_residual_frames,
            image_size=data_cfg.image_size,
            use_motion_vectors=True,  # Always use 5-channel format
            variable_length=True,  # Enable variable-length sequences
            curriculum_enabled=curriculum_enabled,
        )
        
        val_dataset = DummyResidualDataset(
            num_samples=100,
            max_residual_frames=data_cfg.max_residual_frames,
            image_size=data_cfg.image_size,
            use_motion_vectors=True,
            variable_length=True,
            curriculum_enabled=curriculum_enabled,
        )
    
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

    # Samplers for distributed training
    train_sampler = None
    val_sampler = None

    if is_distributed:
        train_sampler = AffineDistributedSampler(
            train_dataset,
            shuffle=True,
            seed=int(cfg.seed),
        )
        val_sampler = AffineDistributedSampler(
            val_dataset,
            shuffle=False,
            seed=int(cfg.seed),
        )

    # Create dataloaders
    train_loader_kwargs = {
        "batch_size": train_cfg.batch_size,
        "shuffle": (train_sampler is None),
        "sampler": train_sampler,
        "num_workers": data_cfg.num_workers,
        "pin_memory": data_cfg.pin_memory,
        "collate_fn": residual_collate_fn,
        "worker_init_fn": seed_worker,
        "generator": get_generator(cfg.seed),
        "drop_last": True,
    }
    if data_cfg.num_workers > 0:
        prefetch_factor = data_cfg.get("prefetch_factor", None)
        if prefetch_factor is not None:
            train_loader_kwargs["prefetch_factor"] = prefetch_factor
        persistent_workers = data_cfg.get("persistent_workers", None)
        if persistent_workers is not None:
            train_loader_kwargs["persistent_workers"] = persistent_workers

    train_loader = DataLoader(
        train_dataset,
        **train_loader_kwargs,
    )

    val_batch_size = train_cfg.get("val_batch_size", None) or train_cfg.batch_size
    val_num_workers = data_cfg.get("val_num_workers", data_cfg.num_workers)
    val_prefetch_factor = data_cfg.get("val_prefetch_factor", data_cfg.get("prefetch_factor", None))
    val_persistent_workers = data_cfg.get(
        "val_persistent_workers",
        data_cfg.get("persistent_workers", None),
    )
    val_loader_kwargs = {
        "batch_size": val_batch_size,
        "shuffle": False,
        "sampler": val_sampler,
        "num_workers": val_num_workers,
        "pin_memory": data_cfg.pin_memory,
        "collate_fn": residual_collate_fn,
    }
    if val_num_workers > 0:
        if val_prefetch_factor is not None:
            val_loader_kwargs["prefetch_factor"] = val_prefetch_factor
        if val_persistent_workers is not None:
            val_loader_kwargs["persistent_workers"] = val_persistent_workers

    val_loader = DataLoader(
        val_dataset,
        **val_loader_kwargs,
    )

    dataloader_bundle = {
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "train_sampler": train_sampler,
        "val_sampler": val_sampler,
        "train_loader_kwargs": train_loader_kwargs,
        "val_loader_kwargs": val_loader_kwargs,
    }

    return train_loader, val_loader, dataloader_bundle


def save_val_video_ids(output_dir: Path, val_dataset: object) -> None:
    """Save validation video IDs into the output directory."""
    videos = getattr(val_dataset, "videos", None)
    if not videos:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "val_video_ids.txt"
    with open(output_path, "w") as f:
        for video in videos:
            if isinstance(video, dict):
                video_id = video.get("video_id", None)
            else:
                video_id = video
            if video_id is None:
                continue
            f.write(f"{video_id}\n")


def build_model(cfg: DictConfig) -> VCVUModel:
    """Build the VCVU model."""
    model = VCVUModel.from_config(cfg)

    # Log parameter counts
    if is_main_process():
        param_counts = model.count_parameters()
        print(f"\nModel parameters:")
        for name, count in param_counts.items():
            print(f"  {name}: {count:,}")
        print()

    return model


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training function."""
    validate_training_config(cfg)
    # Setup distributed training
    is_distributed = setup_distributed(backend=cfg.distributed.backend)
    rank = get_rank()

    # Setup logging
    setup_logging(
        output_dir=cfg.output_dir,
        log_level="INFO",
        log_file=True,
        rank=rank,
    )

    # Log environment info
    if is_main_process():
        OmegaConf.save(cfg, str(Path(cfg.output_dir) / "resolved_config.yaml"), resolve=True)
        log_env_info()
        print("\n" + "=" * 60)
        print("Configuration")
        print("=" * 60)
        print(OmegaConf.to_yaml(cfg))
        print("=" * 60 + "\n")

    # Set seed for reproducibility
    set_seed(cfg.seed, deterministic=cfg.deterministic)

    # Build model
    model = build_model(cfg)

    # Move to device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Wrap with DDP if distributed
    if is_distributed:
        find_unused = cfg.distributed.find_unused_parameters
        if cfg.model.reconstruction_module.get("use_empty_kv", False) or cfg.model.reconstruction_module.get("use_positional_kv_only", False):
            find_unused = True
        model = wrap_model_ddp(
            model,
            find_unused_parameters=find_unused,
        )

    # Build dataloaders
    train_loader, val_loader, dataloader_bundle = build_dataloaders(cfg, is_distributed)
    if is_main_process():
        save_val_video_ids(Path(cfg.output_dir), val_loader.dataset)

    # Setup WandB
    wandb_run = None
    if is_main_process():
        wandb_run = setup_wandb(
            project=cfg.wandb.project,
            name=cfg.exp_name,
            config=OmegaConf.to_container(cfg, resolve=True),
            output_dir=cfg.output_dir,
            enabled=cfg.wandb.enabled,
            offline=cfg.wandb.offline,
            rank=rank,
        )

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        dataloader_bundle=dataloader_bundle,
        is_distributed=is_distributed,
    )
    trainer.wandb_run = wandb_run

    # Train or eval-only
    try:
        if cfg.training.get("eval_only", False):
            final_metrics = trainer.evaluate_only()
        else:
            final_metrics = trainer.train()

        if is_main_process():
            print(f"\nTraining complete!")
            print(f"Final metrics: {final_metrics}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user")

    finally:
        # Cleanup
        if wandb_run is not None:
            wandb_run.finish()

        if is_distributed:
            cleanup_distributed()


if __name__ == "__main__":
    main()

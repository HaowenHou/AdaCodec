"""Main trainer class for residual encoder training."""

from typing import Optional, Dict, Any, Callable, List
from pathlib import Path
import time
import re
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from omegaconf import DictConfig
from loguru import logger

from .optimizer import get_optimizer
from .scheduler import get_scheduler
from .checkpoint import CheckpointManager
from ..losses import get_alignment_loss
from ..utils.distributed import (
    is_main_process,
    get_world_size,
    get_rank,
    reduce_dict,
)


class Trainer:
    """
    Main trainer class for residual encoder.

    Features:
    - DDP support via torchrun
    - AMP (mixed precision) training
    - Gradient accumulation
    - Gradient clipping
    - Checkpoint save/resume
    - WandB logging
    - Overfit sanity check mode
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        cfg: Optional[DictConfig] = None,
        dataloader_bundle: Optional[Dict[str, Any]] = None,
        # Optimizer settings
        optimizer_type: str = "adamw",
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        # Scheduler settings
        scheduler_type: str = "cosine",
        warmup_steps: int = 1000,
        min_lr: float = 0.0,
        # Training settings
        max_steps: int = 100000,
        max_epochs: Optional[int] = None,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
        # AMP settings
        use_amp: bool = True,
        amp_dtype: str = "bfloat16",
        # Loss settings
        loss_type: str = "combined",
        l1_weight: float = 1.0,
        cosine_weight: float = 0.1,
        dir_weight: float = 1.0,
        mag_weight: float = 1.0,
        val_weight: float = 1.0,
        tau: float = 1.4,
        clamp_c: float = 1.2,
        loss_eps: float = 1e-3,
        smooth_l1_beta: float = 0.2,
        # Logging settings
        log_interval: int = 10,
        eval_interval: int = 1000,
        log_quantiles: bool = False,
        # Checkpoint settings
        output_dir: str = "outputs",
        save_interval: int = 1000,
        keep_last_n: int = 3,
        resume: bool = False,
        resume_from: Optional[str] = None,
        # Sanity check
        overfit_one_batch: bool = False,
        # Distributed
        is_distributed: bool = False,
    ):
        """
        Initialize trainer.

        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Optional validation data loader
            cfg: Optional Hydra config (overrides other args)
            dataloader_bundle: Optional loader bundle for rebuilding loaders
            optimizer_type: Optimizer type
            lr: Learning rate
            weight_decay: Weight decay
            betas: Adam betas
            eps: Adam epsilon
            scheduler_type: LR scheduler type
            warmup_steps: Warmup steps
            min_lr: Minimum learning rate
            max_steps: Maximum training steps
            max_epochs: Maximum epochs (alternative to max_steps)
            gradient_accumulation_steps: Gradient accumulation steps
            max_grad_norm: Max gradient norm for clipping
            use_amp: Whether to use automatic mixed precision
            amp_dtype: AMP dtype ("bfloat16" or "float16")
            loss_type: Loss function type
            l1_weight: L1 loss weight
            cosine_weight: Cosine loss weight
            dir_weight: Direction loss weight
            mag_weight: Magnitude loss weight
            val_weight: Value loss weight
            tau: Direction loss threshold
            clamp_c: Value clamp range
            loss_eps: Epsilon for normalization/log
            smooth_l1_beta: SmoothL1 beta for value loss
            log_interval: Steps between logging
            eval_interval: Steps between evaluation
            log_quantiles: Whether to log teacher token quantiles
            output_dir: Output directory
            save_interval: Steps between checkpoint saves
            resume: Whether to resume from checkpoint
            resume_from: Optional checkpoint path to resume from
            overfit_one_batch: Overfit sanity check mode
            is_distributed: Whether using DDP
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.is_distributed = is_distributed
        self._dataloader_bundle = dataloader_bundle

        # Apply config if provided
        if cfg is not None:
            self._apply_config(cfg)
        else:
            self.lr = lr
            self.weight_decay = weight_decay
            self.optimizer_type = optimizer_type
            self.betas = betas
            self.eps = eps
            self.scheduler_type = scheduler_type
            self.warmup_steps = warmup_steps
            self.min_lr = min_lr
            self.max_steps = max_steps
            self.max_epochs = max_epochs
            self.gradient_accumulation_steps = gradient_accumulation_steps
            self.max_grad_norm = max_grad_norm
            self.use_amp = use_amp
            self.amp_dtype = amp_dtype
            self.loss_type = loss_type
            self.l1_weight = l1_weight
            self.cosine_weight = cosine_weight
            self.dir_weight = dir_weight
            self.mag_weight = mag_weight
            self.val_weight = val_weight
            self.tau = tau
            self.clamp_c = clamp_c
            self.loss_eps = loss_eps
            self.smooth_l1_beta = smooth_l1_beta
            self.deepstack_weights = {}
            self.log_interval = log_interval
            self.eval_interval = eval_interval
            self.log_quantiles = log_quantiles
            self.output_dir = Path(output_dir)
            self.save_interval = save_interval
            self.keep_last_n = keep_last_n
            self.resume = resume
            self.resume_from = resume_from
            self.overfit_one_batch = overfit_one_batch

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

        # Setup optimizer
        self.optimizer = get_optimizer(
            model,
            optimizer_type=self.optimizer_type,
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=self.betas,
            eps=self.eps,
        )

        # Setup scheduler
        self.scheduler = get_scheduler(
            self.optimizer,
            scheduler_type=self.scheduler_type,
            warmup_steps=self.warmup_steps,
            total_steps=self.max_steps,
            min_lr=self.min_lr,
        )

        # Setup AMP scaler
        self.scaler = GradScaler() if self.use_amp and self.amp_dtype == "float16" else None

        # Setup loss function
        loss_kwargs = {}
        if self.loss_type == "combined":
            loss_kwargs = {
                "l1_weight": self.l1_weight,
                "cosine_weight": self.cosine_weight,
            }
        elif self.loss_type == "dir_mag_val":
            loss_kwargs = {
                "dir_weight": self.dir_weight,
                "mag_weight": self.mag_weight,
                "val_weight": self.val_weight,
                "tau": self.tau,
                "clamp_c": self.clamp_c,
                "eps": self.loss_eps,
                "smooth_l1_beta": self.smooth_l1_beta,
            }
        self.loss_fn = get_alignment_loss(self.loss_type, **loss_kwargs)

        # Setup checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            output_dir=str(self.output_dir / "checkpoints"),
            max_keep=self.keep_last_n,
            save_periodic=True,
            periodic_interval=self.save_interval,
        )

        # Training state
        self.global_step = 0
        self.epoch = 0
        self.last_grad_norm: Optional[float] = None
        self.current_lr = self.lr
        self._accum_steps = 0
        self._accum_target = self.gradient_accumulation_steps

        self._base_train_batch_size = getattr(self.train_loader, "batch_size", None)
        if self._base_train_batch_size is None:
            self._base_train_batch_size = self.train_loader.batch_sampler.batch_size
        self._current_train_batch_size = self._base_train_batch_size
        self._base_gradient_accumulation_steps = self.gradient_accumulation_steps

        self._train_dataset = None
        self._train_loader_kwargs = None
        if self._dataloader_bundle is not None:
            self._train_dataset = self._dataloader_bundle.get("train_dataset")
            self._train_loader_kwargs = self._dataloader_bundle.get("train_loader_kwargs")

        # Resume if requested
        if self.resume_from is not None:
            self._resume_training(self.resume_from)
        elif self.resume and self.checkpoint_manager.has_checkpoint():
            self._resume_training()

        # WandB handle (set externally)
        self.wandb_run = None
        self._init_curriculum(cfg)

        logger.info(
            f"Trainer initialized:\n"
            f"  - Device: {self.device}\n"
            f"  - LR: {self.lr}\n"
            f"  - Max steps: {self.max_steps}\n"
            f"  - Gradient accumulation: {self.gradient_accumulation_steps}\n"
            f"  - AMP: {self.use_amp} ({self.amp_dtype})"
        )

    def _apply_config(self, cfg: DictConfig) -> None:
        """Apply Hydra config to trainer settings."""
        train_cfg = cfg.training

        self.lr = train_cfg.lr
        self.weight_decay = train_cfg.weight_decay
        self.optimizer_type = train_cfg.optimizer
        self.betas = tuple(train_cfg.get("betas", (0.9, 0.999)))
        self.eps = train_cfg.get("eps", 1e-8)
        self.scheduler_type = train_cfg.scheduler
        self.warmup_steps = train_cfg.warmup_steps
        self.min_lr = train_cfg.get("min_lr", 0.0)
        self.max_steps = train_cfg.max_steps
        self.max_epochs = train_cfg.get("max_epochs", None)
        self.gradient_accumulation_steps = train_cfg.gradient_accumulation_steps
        self.max_grad_norm = train_cfg.max_grad_norm
        self.use_amp = train_cfg.amp.enabled
        self.amp_dtype = train_cfg.amp.dtype
        self.loss_type = train_cfg.loss.type
        self.l1_weight = train_cfg.loss.get("l1_weight", 1.0)
        self.cosine_weight = train_cfg.loss.get("cosine_weight", 0.1)
        self.dir_weight = train_cfg.loss.get("dir_weight", 1.0)
        self.mag_weight = train_cfg.loss.get("mag_weight", 1.0)
        self.val_weight = train_cfg.loss.get("val_weight", 1.0)
        self.tau = train_cfg.loss.get("tau", 1.4)
        self.clamp_c = train_cfg.loss.get("clamp_c", 1.2)
        self.loss_eps = train_cfg.loss.get("eps", 1e-3)
        self.smooth_l1_beta = train_cfg.loss.get("smooth_l1_beta", 0.2)
        deepstack_weights = train_cfg.loss.get("deepstack_weights", None)
        if deepstack_weights:
            self.deepstack_weights = {str(k): float(v) for k, v in deepstack_weights.items()}
        else:
            self.deepstack_weights = {}
        self.log_interval = train_cfg.log_interval
        self.eval_interval = train_cfg.eval_interval
        self.log_quantiles = bool(
            train_cfg.get("log_quantiles", {}).get("enabled", False)
        )
        self.output_dir = Path(cfg.output_dir)
        self.save_interval = train_cfg.save_interval
        self.keep_last_n = train_cfg.get("keep_last_n", 5)
        self.resume = train_cfg.get("resume", False)
        self.resume_from = train_cfg.get("resume_from", None)
        root_resume_from = cfg.get("resume_from", None)
        if root_resume_from is not None and self.resume_from is None:
            self.resume_from = root_resume_from
        elif root_resume_from is not None and self.resume_from != root_resume_from:
            logger.warning(
                "Both training.resume_from and resume_from are set; "
                "using training.resume_from."
            )
        self.overfit_one_batch = train_cfg.get("overfit_one_batch", False)

    def _resume_training(self, resume_from: Optional[str] = None) -> None:
        """Resume training from checkpoint."""
        logger.info("Resuming from checkpoint...")

        if resume_from is not None:
            resume_path = Path(resume_from).expanduser()
            metadata = self.checkpoint_manager.load(
                resume_path,
                self.model,
                self.optimizer,
                self.scheduler,
                self.scaler,
                is_distributed=self.is_distributed,
            )
        else:
            metadata = self.checkpoint_manager.load_latest(
                self.model,
                self.optimizer,
                self.scheduler,
                self.scaler,
                is_distributed=self.is_distributed,
            )

        self.global_step = metadata["step"]
        self.epoch = metadata["epoch"]

        logger.info(
            f"Resumed from step {self.global_step}, epoch {self.epoch}"
        )

    def _init_curriculum(self, cfg: Optional[DictConfig]) -> None:
        self.curriculum_enabled = False
        self.curriculum_segments: List[Dict[str, Any]] = []
        self.curriculum_phases: List[Dict[str, Any]] = []
        self.curriculum_update_interval = 1
        self.curriculum_eval_lengths: List[int] = []
        self.curriculum_sync_val = True
        self._curriculum_last_segment_idx: Optional[int] = None
        self._curriculum_active_segment: Optional[Dict[str, Any]] = None

        if cfg is None:
            return
        curriculum_cfg = cfg.training.get("curriculum", None)
        if not curriculum_cfg or not curriculum_cfg.get("enabled", False):
            return

        self.curriculum_enabled = True
        self.curriculum_update_interval = max(
            1, int(curriculum_cfg.get("update_interval_steps", 1))
        )
        eval_lengths = curriculum_cfg.get("eval_lengths", []) or []
        self.curriculum_eval_lengths = list(eval_lengths)
        self.curriculum_sync_val = bool(
            curriculum_cfg.get("sync_val_with_train", True)
        )

        self.curriculum_segments, self.curriculum_phases = (
            self._build_curriculum_schedule(curriculum_cfg)
        )

        if self._dataloader_bundle is None:
            for segment in self.curriculum_segments:
                if segment["batch_size"] != self._base_train_batch_size:
                    raise ValueError(
                        "Curriculum stage batch_size override requires "
                        "dataloader_bundle to rebuild loaders."
                    )

        max_len = max(
            seg["max_residual_frames"] for seg in self.curriculum_segments
        )
        model_max_len = cfg.model.time_embedding.max_seq_len
        data_max_len = cfg.data.max_residual_frames
        if model_max_len < max_len:
            raise ValueError(
                "Curriculum requires model.time_embedding.max_seq_len >= "
                f"{max_len}, got {model_max_len}"
            )
        if data_max_len < max_len:
            raise ValueError(
                "Curriculum requires data.max_residual_frames >= "
                f"{max_len}, got {data_max_len}"
            )

        self._maybe_update_curriculum(self.global_step, force=True)

    def _build_curriculum_schedule(
        self, curriculum_cfg: Dict[str, Any]
    ) -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
        phases_cfg = curriculum_cfg.get("phases", [])
        if not phases_cfg:
            raise ValueError("Curriculum enabled but phases are empty.")

        lr_decay = curriculum_cfg.get("lr_decay", None)
        default_warmup_steps = int(curriculum_cfg.get("lr_warmup_steps", 0))
        default_warmup_start = float(
            curriculum_cfg.get("lr_warmup_start_factor", 0.0)
        )

        segments: List[Dict[str, Any]] = []
        phases: List[Dict[str, Any]] = []
        cursor = 0

        for phase_idx, phase in enumerate(phases_cfg):
            phase_name = phase.get("name", f"phase_{phase_idx + 1}")
            max_frames = int(phase["max_residual_frames"])
            phase_batch_size = phase.get("batch_size", self._base_train_batch_size)
            phase_accum = phase.get(
                "gradient_accumulation_steps",
                self._base_gradient_accumulation_steps,
            )
            phase_lr_scale = phase.get("lr_scale", None)
            if phase_lr_scale is None:
                if lr_decay is None:
                    phase_lr_scale = 1.0
                else:
                    phase_lr_scale = float(lr_decay) ** phase_idx
            phase_lr_scale = float(phase_lr_scale)

            phase_warmup_steps = int(
                phase.get("lr_warmup_steps", default_warmup_steps)
            )
            phase_warmup_start = float(
                phase.get("lr_warmup_start_factor", default_warmup_start)
            )

            stages_cfg = phase.get("stages", None) or phase.get("mix_stages", None)
            if stages_cfg is None:
                phase_steps = phase.get("steps", None)
                if phase_steps is None:
                    raise ValueError(
                        f"Phase {phase_name} missing steps or stages."
                    )
                stages_cfg = [
                    {
                        "steps": phase_steps,
                        "short_max": phase.get("short_max", max_frames),
                        "short_prob": phase.get("short_prob", 1.0),
                    }
                ]

            phase_start = cursor
            stage_steps_sum = 0
            for stage_idx, stage in enumerate(stages_cfg):
                stage_steps = int(stage.get("steps", 0))
                if stage_steps <= 0:
                    continue
                short_max = int(stage.get("short_max", max_frames))
                short_prob = float(stage.get("short_prob", 1.0))
                stage_batch_size = stage.get("batch_size", phase_batch_size)
                stage_accum = stage.get(
                    "gradient_accumulation_steps",
                    phase_accum,
                )
                if stage_batch_size <= 0:
                    raise ValueError(
                        f"Curriculum {phase_name} stage {stage_idx + 1}: "
                        f"invalid batch_size={stage_batch_size}"
                    )
                if stage_accum <= 0:
                    raise ValueError(
                        f"Curriculum {phase_name} stage {stage_idx + 1}: "
                        f"invalid gradient_accumulation_steps={stage_accum}"
                    )
                segment = {
                    "start_step": cursor,
                    "end_step": cursor + stage_steps,
                    "phase_idx": phase_idx,
                    "phase_name": phase_name,
                    "max_residual_frames": max_frames,
                    "short_max": short_max,
                    "short_prob": short_prob,
                    "batch_size": int(stage_batch_size),
                    "gradient_accumulation_steps": int(stage_accum),
                    "lr_scale": phase_lr_scale,
                    "lr_warmup_steps": phase_warmup_steps,
                    "lr_warmup_start_factor": phase_warmup_start,
                    "phase_start_step": phase_start,
                }
                segments.append(segment)
                cursor += stage_steps
                stage_steps_sum += stage_steps

            phase_steps = int(phase.get("steps", stage_steps_sum))
            if stage_steps_sum != phase_steps:
                logger.warning(
                    f"Curriculum {phase_name}: stage steps {stage_steps_sum} "
                    f"!= phase steps {phase_steps}"
                )

            phases.append(
                {
                    "phase_idx": phase_idx,
                    "name": phase_name,
                    "start_step": phase_start,
                    "end_step": cursor,
                    "lr_scale": phase_lr_scale,
                    "lr_warmup_steps": phase_warmup_steps,
                    "lr_warmup_start_factor": phase_warmup_start,
                }
            )

        total_steps = segments[-1]["end_step"] if segments else 0
        if total_steps < self.max_steps:
            if curriculum_cfg.get("extend_last_stage", True) and segments:
                segments[-1]["end_step"] = self.max_steps
                phases[-1]["end_step"] = self.max_steps
            else:
                logger.warning(
                    "Curriculum steps shorter than max_steps: "
                    f"{total_steps} < {self.max_steps}"
                )
        elif total_steps > self.max_steps:
            logger.warning(
                "Curriculum steps exceed max_steps, truncating: "
                f"{total_steps} > {self.max_steps}"
            )
            trimmed_segments: List[Dict[str, Any]] = []
            for segment in segments:
                if segment["start_step"] >= self.max_steps:
                    break
                if segment["end_step"] > self.max_steps:
                    segment = dict(segment)
                    segment["end_step"] = self.max_steps
                trimmed_segments.append(segment)
            segments = trimmed_segments
            phases[-1]["end_step"] = self.max_steps

        return segments, phases

    def _get_curriculum_segment_index(self, step: int) -> Optional[int]:
        for idx, segment in enumerate(self.curriculum_segments):
            if step < segment["end_step"]:
                return idx
        return None

    def _get_curriculum_phase(self, step: int) -> Optional[Dict[str, Any]]:
        for phase in self.curriculum_phases:
            if step < phase["end_step"]:
                return phase
        return None

    def _compute_curriculum_lr_scale(self, step: int) -> float:
        if not self.curriculum_enabled:
            return 1.0
        phase = self._get_curriculum_phase(step)
        if phase is None:
            return 1.0
        lr_scale = phase["lr_scale"]
        warmup_steps = phase["lr_warmup_steps"]
        if warmup_steps <= 0:
            return lr_scale
        warmup_start = lr_scale * phase["lr_warmup_start_factor"]
        progress = min(
            max(step - phase["start_step"], 0),
            warmup_steps,
        ) / max(1, warmup_steps)
        return warmup_start + (lr_scale - warmup_start) * progress

    def _apply_curriculum_lr_scale(self) -> None:
        base_lrs = self.scheduler.get_last_lr()
        lr_scale = self._compute_curriculum_lr_scale(self.global_step)
        scaled_lrs = [lr * lr_scale for lr in base_lrs]
        for param_group, lr in zip(self.optimizer.param_groups, scaled_lrs):
            param_group["lr"] = lr
        self.current_lr = scaled_lrs[0] if scaled_lrs else base_lrs[0]

    def _rebuild_train_loader(self, batch_size: int) -> None:
        if self._train_dataset is None or self._train_loader_kwargs is None:
            raise ValueError(
                "Curriculum batch_size override requires dataloader_bundle"
            )
        if hasattr(self.train_loader, "_shutdown_workers"):
            self.train_loader._shutdown_workers()
        loader_kwargs = dict(self._train_loader_kwargs)
        loader_kwargs["batch_size"] = batch_size
        self.train_loader = DataLoader(self._train_dataset, **loader_kwargs)

    def _apply_curriculum_batching(self, segment: Dict[str, Any]) -> bool:
        target_batch_size = segment.get(
            "batch_size", self._base_train_batch_size
        )
        target_accum = segment.get(
            "gradient_accumulation_steps",
            self._base_gradient_accumulation_steps,
        )
        loader_changed = False
        if target_accum != self.gradient_accumulation_steps:
            self.gradient_accumulation_steps = target_accum
        if target_batch_size != self._current_train_batch_size:
            self._rebuild_train_loader(int(target_batch_size))
            self._current_train_batch_size = int(target_batch_size)
            loader_changed = True
        return loader_changed

    def _apply_dataset_curriculum(
        self, dataset: Optional[object], segment: Dict[str, Any]
    ) -> None:
        if dataset is None:
            return
        set_curriculum = getattr(dataset, "set_curriculum", None)
        if set_curriculum is None:
            return
        set_curriculum(
            enabled=True,
            max_residual_frames=segment["max_residual_frames"],
            short_max=segment["short_max"],
            short_prob=segment["short_prob"],
            force_num_residual_frames=0,
        )

    def _set_dataset_force_length(
        self, dataset: Optional[object], length: int
    ) -> None:
        if dataset is None:
            return
        set_curriculum = getattr(dataset, "set_curriculum", None)
        if set_curriculum is None:
            return
        if length > 0:
            set_curriculum(
                enabled=True,
                force_num_residual_frames=length,
            )
        else:
            clear = getattr(dataset, "clear_forced_length", None)
            if clear is not None:
                clear()

    def _maybe_update_curriculum(self, step: int, force: bool = False) -> bool:
        if not self.curriculum_enabled or not self.curriculum_segments:
            return False
        segment_idx = self._get_curriculum_segment_index(step)
        if segment_idx is None:
            return False
        loader_changed = False
        if force or segment_idx != self._curriculum_last_segment_idx:
            segment = self.curriculum_segments[segment_idx]
            loader_changed = self._apply_curriculum_batching(segment)
        if (
            force
            or segment_idx != self._curriculum_last_segment_idx
            or step % self.curriculum_update_interval == 0
        ):
            segment = self.curriculum_segments[segment_idx]
            self._apply_dataset_curriculum(self.train_loader.dataset, segment)
            if self.curriculum_sync_val and self.val_loader is not None:
                self._apply_dataset_curriculum(self.val_loader.dataset, segment)
            self._curriculum_active_segment = segment
            if segment_idx != self._curriculum_last_segment_idx and is_main_process():
                logger.info(
                    "Curriculum update: "
                    f"step={step} phase={segment['phase_name']} "
                    f"L={segment['max_residual_frames']} "
                    f"short_max={segment['short_max']} "
                    f"short_prob={segment['short_prob']:.2f} "
                    f"batch_size={segment['batch_size']} "
                    f"grad_accum={segment['gradient_accumulation_steps']}"
                )
            self._curriculum_last_segment_idx = segment_idx
        return loader_changed

    def train(self) -> Dict[str, float]:
        """
        Run training loop.

        Returns:
            Final metrics
        """
        logger.info("Starting training...")

        self.model.train()
        self._maybe_update_curriculum(self.global_step, force=True)

        # For overfit mode, cache one batch
        if self.overfit_one_batch:
            logger.warning("OVERFIT MODE: Training on single batch")
            overfit_batch = next(iter(self.train_loader))
            overfit_batch = self._to_device(overfit_batch)

        # Training loop
        train_iter = iter(self.train_loader)
        accumulated_loss = 0.0
        step_start_time = time.time()

        while self.global_step < self.max_steps:
            if self._accum_steps == 0:
                loader_changed = self._maybe_update_curriculum(self.global_step)
                if loader_changed:
                    train_iter = iter(self.train_loader)
                    if self.overfit_one_batch:
                        overfit_batch = next(iter(self.train_loader))
                        overfit_batch = self._to_device(overfit_batch)
                self._accum_target = self.gradient_accumulation_steps

            # Get batch
            if self.overfit_one_batch:
                batch = overfit_batch
            else:
                try:
                    batch = next(train_iter)
                except StopIteration:
                    self.epoch += 1
                    train_iter = iter(self.train_loader)
                    batch = next(train_iter)

                batch = self._to_device(batch)

            will_step = (self._accum_steps + 1) >= self._accum_target
            log_now = will_step and (self.global_step + 1) % self.log_interval == 0

            # Forward pass
            loss, loss_components, extra_metrics = self._train_step(
                batch,
                self._accum_target,
                log_metrics=log_now,
            )
            accumulated_loss += loss.item()

            # Gradient accumulation
            self._accum_steps += 1
            if will_step:
                did_step = self._optimizer_step(
                    loss=loss,
                    batch=batch,
                    loss_components=loss_components,
                    extra_metrics=extra_metrics,
                )
                self._accum_steps = 0
                accumulated_loss = 0.0
                if not did_step:
                    continue

                self.global_step += 1

                # Logging
                if self.global_step % self.log_interval == 0:
                    self._log_step(
                        loss.item(),
                        step_start_time,
                        loss_components,
                        extra_metrics,
                    )
                    step_start_time = time.time()

                # Evaluation
                if (
                    self.val_loader is not None
                    and self.global_step % self.eval_interval == 0
                ):
                    self._evaluate()

                # Checkpoint
                if self.global_step % self.save_interval == 0:
                    self._save_checkpoint({"loss": loss.item()})

        # Final evaluation
        if self.val_loader is not None:
            final_metrics = self._evaluate()
        else:
            final_metrics = {"loss": loss.item()}

        # Final checkpoint
        self._save_checkpoint(final_metrics)

        logger.info(f"Training complete. Final metrics: {final_metrics}")

        return final_metrics

    def evaluate_only(self) -> Dict[str, float]:
        """Run evaluation once without training."""
        if self.val_loader is None:
            raise ValueError("val_loader is required for eval-only mode")

        logger.info("Running evaluation only...")
        metrics = self._evaluate()
        logger.info(f"Evaluation complete. Metrics: {metrics}")
        return metrics

    def _train_step(
        self,
        batch: Dict[str, Any],
        accumulation_steps: int,
        log_metrics: bool = False,
    ) -> tuple[
        torch.Tensor,
        Optional[Dict[str, float]],
        Optional[Dict[str, float]],
    ]:
        """
        Single training step.

        Args:
            batch: Input batch
            accumulation_steps: Gradient accumulation steps for scaling

        Returns:
            Loss tensor, optional loss components, and optional extra log metrics
        """
        # Get AMP context
        amp_dtype = torch.bfloat16 if self.amp_dtype == "bfloat16" else torch.float16

        extra_metrics = None
        with autocast(enabled=self.use_amp, dtype=amp_dtype):
            # Forward pass
            outputs = self.model(
                ref_frame=batch["ref_frame"],
                residual_frames=batch["residual_frames"],
                target_frame=batch["target_frame"],
                motion_vectors=batch.get("motion_vectors"),
                time_indices=batch.get("time_indices"),
                padding_mask=batch.get("padding_mask"),
            )

            # Compute loss
            loss, loss_components = self._compute_weighted_loss(outputs)

            if log_metrics and is_main_process():
                target_tokens = outputs.get("target_tokens")
                ref_tokens = outputs.get("ref_tokens")
                if target_tokens is not None:
                    with torch.no_grad():
                        target_float = target_tokens.detach().float()
                        token_norms = torch.linalg.norm(
                            target_float,
                            ord=2,
                            dim=-1,
                        )
                        extra_metrics = {
                            "teacher/l2_norm_mean": token_norms.mean().item(),
                            "teacher/l2_norm_std": token_norms.std(unbiased=False).item(),
                            "teacher/abs_mean": target_float.abs().mean().item(),
                        }
                        if self.log_quantiles:
                            l2_values = token_norms.reshape(-1)
                            l2_qs = torch.tensor(
                                [0.01, 0.05, 0.10, 0.50, 0.90, 0.99],
                                device=l2_values.device,
                            )
                            l2_qv = torch.quantile(l2_values, l2_qs)
                            for q, value in zip(
                                ["p1", "p5", "p10", "p50", "p90", "p99"], l2_qv
                            ):
                                extra_metrics[f"teacher/l2_norm_{q}"] = value.item()

                            abs_values = target_float.abs().reshape(-1)
                            abs_qs = torch.tensor([0.95, 0.99], device=abs_values.device)
                            abs_qv = torch.quantile(abs_values, abs_qs)
                            extra_metrics["teacher/abs_p95"] = abs_qv[0].item()
                            extra_metrics["teacher/abs_p99"] = abs_qv[1].item()
                        if ref_tokens is not None:
                            ref_float = ref_tokens.detach().float()
                            l1_per_token = (ref_float - target_float).abs().mean(dim=-1)
                            cos_sim = F.cosine_similarity(ref_float, target_float, dim=-1)
                            extra_metrics.update(
                                {
                                    "ref_target/l1": l1_per_token.mean().item(),
                                    "ref_target/cos": cos_sim.mean().item(),
                                }
                            )
                        target_tokens_deepstack = outputs.get("target_tokens_deepstack")
                        ref_tokens_deepstack = outputs.get("ref_tokens_deepstack")
                        if target_tokens_deepstack and ref_tokens_deepstack:
                            for layer_idx, target_layer in target_tokens_deepstack.items():
                                ref_layer = ref_tokens_deepstack.get(layer_idx)
                                if ref_layer is None:
                                    continue
                                suffix = f"@l{layer_idx}"
                                layer_float = target_layer.detach().float()
                                layer_norms = torch.linalg.norm(
                                    layer_float,
                                    ord=2,
                                    dim=-1,
                                )
                                extra_metrics.update(
                                    {
                                        f"teacher/l2_norm_mean{suffix}": layer_norms.mean().item(),
                                        f"teacher/l2_norm_std{suffix}": layer_norms.std(unbiased=False).item(),
                                        f"teacher/abs_mean{suffix}": layer_float.abs().mean().item(),
                                    }
                                )
                                ref_float = ref_layer.detach().float()
                                l1_layer = (ref_float - layer_float).abs().mean(dim=-1)
                                cos_layer = F.cosine_similarity(ref_float, layer_float, dim=-1)
                                extra_metrics.update(
                                    {
                                        f"ref_target/l1{suffix}": l1_layer.mean().item(),
                                        f"ref_target/cos{suffix}": cos_layer.mean().item(),
                                    }
                                )

            # Scale loss for gradient accumulation
            loss_for_backward = loss / accumulation_steps

        # Backward pass
        if self.scaler is not None:
            self.scaler.scale(loss_for_backward).backward()
        else:
            loss_for_backward.backward()

        return loss, loss_components, extra_metrics

    def _sync_skip_flag(self, local_skip: bool) -> bool:
        if not self.is_distributed or not dist.is_initialized():
            return local_skip
        flag = torch.tensor(
            1 if local_skip else 0,
            dtype=torch.int32,
            device=self.device,
        )
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def _summarize_batch_for_nonfinite_log(
        self, batch: Dict[str, Any]
    ) -> Dict[str, Any]:
        meta = batch.get("meta", None)
        tensor_summaries: Dict[str, Any] = {}
        for key in (
            "ref_frame",
            "target_frame",
            "residual_frames",
            "motion_vectors",
            "time_indices",
            "padding_mask",
        ):
            value = batch.get(key, None)
            if not isinstance(value, torch.Tensor):
                continue
            summary: Dict[str, Any] = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
            if value.is_floating_point():
                summary["all_finite"] = bool(torch.isfinite(value).all().item())
            tensor_summaries[key] = summary
        return {"meta": meta, "tensors": tensor_summaries}

    def _scan_nonfinite_params_and_grads(
        self, *, max_names: int = 50
    ) -> Dict[str, Any]:
        num_nonfinite_params = 0
        num_nonfinite_grads = 0
        nonfinite_param_names: List[str] = []
        nonfinite_grad_names: List[str] = []

        checked_params = 0
        checked_grads = 0

        for name, param in self.model.named_parameters():
            if param is None:
                continue
            if param.is_floating_point():
                checked_params += 1
                if not torch.isfinite(param.detach()).all().item():
                    num_nonfinite_params += 1
                    if len(nonfinite_param_names) < max_names:
                        nonfinite_param_names.append(name)

            grad = param.grad
            if grad is None:
                continue
            if not grad.is_floating_point():
                continue
            checked_grads += 1
            if not torch.isfinite(grad.detach()).all().item():
                num_nonfinite_grads += 1
                if len(nonfinite_grad_names) < max_names:
                    nonfinite_grad_names.append(name)

        return {
            "checked_params": checked_params,
            "checked_grads": checked_grads,
            "num_nonfinite_params": num_nonfinite_params,
            "num_nonfinite_grads": num_nonfinite_grads,
            "nonfinite_param_names": nonfinite_param_names,
            "nonfinite_grad_names": nonfinite_grad_names,
        }

    def _log_nonfinite_skip(
        self,
        *,
        reason: str,
        loss: torch.Tensor,
        batch: Dict[str, Any],
        loss_components: Optional[Dict[str, float]],
        extra_metrics: Optional[Dict[str, float]],
        grad_norm: Optional[float],
    ) -> None:
        loss_value = float(loss.detach().float().cpu().item())
        record = {
            "reason": reason,
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "accum_steps": int(self._accum_steps),
            "accum_target": int(self._accum_target),
            "rank": int(get_rank()),
            "world_size": int(get_world_size()),
            "loss": loss_value,
            "lr": float(self.current_lr),
            "grad_norm": grad_norm,
            "loss_components": loss_components,
            "extra_metrics": extra_metrics,
            "batch": self._summarize_batch_for_nonfinite_log(batch),
        }
        logger.error(
            "Skip optimizer step due to non-finite values: "
            + json.dumps(record, ensure_ascii=False)
        )

        if is_main_process():
            scan = self._scan_nonfinite_params_and_grads(max_names=50)
            logger.error(
                "Non-finite param/grad scan (rank0): "
                + json.dumps(scan, ensure_ascii=False)
            )

    def _optimizer_step(
        self,
        *,
        loss: torch.Tensor,
        batch: Dict[str, Any],
        loss_components: Optional[Dict[str, float]] = None,
        extra_metrics: Optional[Dict[str, float]] = None,
    ) -> bool:
        """Perform optimizer step with gradient clipping.

        Returns:
            True if step is executed; False if skipped due to non-finite loss/grad.
        """
        loss_is_finite = bool(torch.isfinite(loss.detach()).all().item())
        if self._sync_skip_flag(not loss_is_finite):
            self._log_nonfinite_skip(
                reason="non_finite_loss",
                loss=loss,
                batch=batch,
                loss_components=loss_components,
                extra_metrics=extra_metrics,
                grad_norm=None,
            )
            self.optimizer.zero_grad()
            return False

        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)

        # Gradient clipping
        if self.max_grad_norm > 0:
            total_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.max_grad_norm,
            )
            self.last_grad_norm = float(total_norm)
            grad_norm_is_finite = math.isfinite(self.last_grad_norm)
        else:
            self.last_grad_norm = None
            grad_norm_is_finite = True

        if self._sync_skip_flag(not grad_norm_is_finite):
            self._log_nonfinite_skip(
                reason="non_finite_grad_norm",
                loss=loss,
                batch=batch,
                loss_components=loss_components,
                extra_metrics=extra_metrics,
                grad_norm=self.last_grad_norm,
            )
            self.optimizer.zero_grad()
            return False

        # Optimizer step
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.scheduler.step()
        self._apply_curriculum_lr_scale()
        self.optimizer.zero_grad()
        return True

    def _evaluate(self) -> Dict[str, float]:
        """
        Run evaluation on validation set.

        Returns:
            Evaluation metrics
        """
        self.model.eval()
        metrics: Dict[str, float] = {}
        component_names: List[str] = []
        amp_dtype = torch.bfloat16 if self.amp_dtype == "bfloat16" else torch.float16

        def run_eval() -> tuple[float, Optional[Dict[str, float]]]:
            total_loss = 0.0
            num_batches = 0
            component_sums: Dict[str, float] = {}
            for batch in self.val_loader:
                batch = self._to_device(batch)

                with autocast(enabled=self.use_amp, dtype=amp_dtype):
                    outputs = self.model(
                        ref_frame=batch["ref_frame"],
                        residual_frames=batch["residual_frames"],
                        target_frame=batch["target_frame"],
                        motion_vectors=batch.get("motion_vectors"),
                        time_indices=batch.get("time_indices"),
                        padding_mask=batch.get("padding_mask"),
                    )

                    loss, loss_components = self._compute_weighted_loss(outputs)
                    if loss_components:
                        for name, value in loss_components.items():
                            component_sums[name] = component_sums.get(name, 0.0) + value

                total_loss += loss.item()
                num_batches += 1
            avg_loss = total_loss / max(1, num_batches)
            if component_sums:
                component_avgs = {
                    name: value / max(1, num_batches)
                    for name, value in component_sums.items()
                }
                return avg_loss, component_avgs
            return avg_loss, None

        with torch.no_grad():
            if self.curriculum_enabled and self.curriculum_eval_lengths:
                for length in self.curriculum_eval_lengths:
                    self._set_dataset_force_length(
                        self.val_loader.dataset, length
                    )
                    avg_loss, component_avgs = run_eval()
                    metrics[f"val_loss@{length}"] = avg_loss
                    if component_avgs:
                        component_names = [
                            name for name in component_avgs.keys() if name != "total"
                        ]
                        for name in component_names:
                            metrics[f"val_{name}@{length}"] = component_avgs[name]
                self._set_dataset_force_length(self.val_loader.dataset, 0)
                if self.curriculum_sync_val and self._curriculum_active_segment:
                    self._apply_dataset_curriculum(
                        self.val_loader.dataset,
                        self._curriculum_active_segment,
                    )
            else:
                avg_loss, component_avgs = run_eval()
                metrics["val_loss"] = avg_loss
                if component_avgs:
                    component_names = [
                        name for name in component_avgs.keys() if name != "total"
                    ]
                    for name in component_names:
                        metrics[f"val_{name}"] = component_avgs[name]

        self.model.train()

        # Reduce across processes if distributed
        if self.is_distributed:
            metrics = reduce_dict(metrics)

        if is_main_process():
            if self.curriculum_enabled and self.curriculum_eval_lengths:
                parts = []
                for length in self.curriculum_eval_lengths:
                    base = [f"loss@{length}={metrics[f'val_loss@{length}']:.6f}"]
                    for name in component_names:
                        key = f"val_{name}@{length}"
                        if key in metrics:
                            base.append(f"{name}@{length}={metrics[key]:.6f}")
                    parts.append(", ".join(base))
                logger.info(
                    f"Step {self.global_step} - Validation: " + " | ".join(parts)
                )
            else:
                base = [f"loss={metrics['val_loss']:.6f}"]
                for name in component_names:
                    key = f"val_{name}"
                    if key in metrics:
                        base.append(f"{name}={metrics[key]:.6f}")
                logger.info(
                    f"Step {self.global_step} - Validation: " + ", ".join(base)
                )

            if self.wandb_run is not None:
                self.wandb_run.log(
                    self._format_wandb_metrics(metrics),
                    step=self.global_step,
                )

        return metrics

    def _get_deepstack_weight(self, key: str, default: float) -> float:
        if not self.deepstack_weights:
            return default
        return float(self.deepstack_weights.get(key, default))

    def _compute_weighted_loss(
        self,
        outputs: Dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, Optional[Dict[str, float]]]:
        if "target_tokens" not in outputs:
            raise ValueError("target_tokens is required for loss computation.")

        def compute_level(
            pred: torch.Tensor,
            target: torch.Tensor,
            level_name: str,
        ) -> tuple[torch.Tensor, Optional[Dict[str, float]]]:
            if hasattr(self.loss_fn, "compute_all"):
                component_losses = self.loss_fn.compute_all(pred, target)
                loss = component_losses["total"]
                log_components = {}
                for name, value in component_losses.items():
                    if name == "total":
                        continue
                    key = name if level_name == "final" else f"{name}@{level_name}"
                    log_components[key] = value.detach().float().item()
                return loss, log_components
            loss = self.loss_fn(pred, target)
            return loss, None

        total_loss = 0.0
        loss_components: Dict[str, float] = {}

        final_weight = self._get_deepstack_weight("final", 1.0)
        final_loss, final_components = compute_level(
            outputs["pred_tokens"],
            outputs["target_tokens"],
            "final",
        )
        total_loss = total_loss + final_weight * final_loss
        if final_components:
            loss_components.update(final_components)

        deepstack_preds = outputs.get("pred_tokens_deepstack")
        deepstack_targets = outputs.get("target_tokens_deepstack")
        if deepstack_preds and deepstack_targets:
            for layer_idx, pred_tokens in deepstack_preds.items():
                if layer_idx not in deepstack_targets:
                    continue
                level_name = f"l{layer_idx}"
                weight = self._get_deepstack_weight(level_name, 0.0)
                level_loss, level_components = compute_level(
                    pred_tokens,
                    deepstack_targets[layer_idx],
                    level_name,
                )
                total_loss = total_loss + weight * level_loss
                if level_components:
                    loss_components.update(level_components)

        return total_loss, loss_components or None

    def _is_dir_mag_val_metric(self, key: str) -> bool:
        if key.startswith("loss_"):
            remainder = key[len("loss_") :]
        elif key.startswith("val_"):
            remainder = key[len("val_") :]
        else:
            return False
        base = remainder.split("@", 1)[0]
        return base in {"dir", "mag", "val"}

    def _extract_deepstack_layer(self, key: str) -> Optional[str]:
        match = re.search(r"@l(\d+)", key)
        if match is None:
            return None
        return match.group(1)

    def _format_wandb_metrics(
        self, metrics: Dict[str, float]
    ) -> Dict[str, float]:
        formatted: Dict[str, float] = {}
        for key, value in metrics.items():
            if "/" in key:
                formatted[key] = value
                continue
            if self._is_dir_mag_val_metric(key):
                formatted[f"dir_mag_val/{key}"] = value
                continue
            layer_idx = self._extract_deepstack_layer(key)
            if layer_idx is not None:
                formatted[f"ds_l{layer_idx}/{key}"] = value
                continue
            formatted[key] = value
        return formatted

    def _log_step(
        self,
        loss: float,
        start_time: float,
        loss_components: Optional[Dict[str, float]] = None,
        extra_metrics: Optional[Dict[str, float]] = None,
    ) -> None:
        """Log training step."""
        if not is_main_process():
            return

        elapsed = time.time() - start_time
        steps_per_sec = self.log_interval / elapsed
        lr = self.current_lr if self.current_lr is not None else self.scheduler.get_last_lr()[0]
        grad_norm = self.last_grad_norm
        grad_norm_str = f"{grad_norm:.4f}" if grad_norm is not None else "n/a"

        components_str = ""
        if loss_components:
            parts = [f"{name}={value:.6f}" for name, value in loss_components.items()]
            components_str = " | Loss parts: " + ", ".join(parts)

        curriculum_str = ""
        if self.curriculum_enabled and self._curriculum_active_segment:
            segment = self._curriculum_active_segment
            curriculum_str = (
                " | Curriculum: "
                f"L={segment['max_residual_frames']} "
                f"short_max={segment['short_max']} "
                f"short_prob={segment['short_prob']:.2f}"
            )

        extra_str = ""
        if extra_metrics:
            extra_str = (
                " | Teacher: "
                f"l2_mean={extra_metrics['teacher/l2_norm_mean']:.4f} "
                f"l2_std={extra_metrics['teacher/l2_norm_std']:.4f} "
                f"abs_mean={extra_metrics['teacher/abs_mean']:.4f}"
                " | Ref-Target: "
                f"l1={extra_metrics['ref_target/l1']:.6f} "
                f"cos={extra_metrics['ref_target/cos']:.6f}"
            )
            if "teacher/l2_norm_p1" in extra_metrics:
                extra_str += (
                    " | TeacherQ: "
                    f"l2_p1={extra_metrics['teacher/l2_norm_p1']:.4f} "
                    f"l2_p5={extra_metrics['teacher/l2_norm_p5']:.4f} "
                    f"l2_p10={extra_metrics['teacher/l2_norm_p10']:.4f} "
                    f"l2_p50={extra_metrics['teacher/l2_norm_p50']:.4f} "
                    f"l2_p90={extra_metrics['teacher/l2_norm_p90']:.4f} "
                    f"l2_p99={extra_metrics['teacher/l2_norm_p99']:.4f} "
                    f"abs_p95={extra_metrics['teacher/abs_p95']:.4f} "
                    f"abs_p99={extra_metrics['teacher/abs_p99']:.4f}"
                )
            suffixes = sorted(
                {
                    key.split("@", 1)[1]
                    for key in extra_metrics.keys()
                    if key.startswith("teacher/l2_norm_mean@")
                }
            )
            for suffix in suffixes:
                extra_str += (
                    f" | Teacher@{suffix}: "
                    f"l2_mean={extra_metrics[f'teacher/l2_norm_mean@{suffix}']:.4f} "
                    f"l2_std={extra_metrics[f'teacher/l2_norm_std@{suffix}']:.4f} "
                    f"abs_mean={extra_metrics[f'teacher/abs_mean@{suffix}']:.4f}"
                    f" | Ref-Target@{suffix}: "
                    f"l1={extra_metrics[f'ref_target/l1@{suffix}']:.6f} "
                    f"cos={extra_metrics[f'ref_target/cos@{suffix}']:.6f}"
                )

        logger.info(
            f"Step {self.global_step}/{self.max_steps} | "
            f"Loss: {loss:.6f} | "
            f"LR: {lr:.2e} | "
            f"Steps/s: {steps_per_sec:.2f} | "
            f"Grad norm: {grad_norm_str}"
            f"{components_str}"
            f"{curriculum_str}"
            f"{extra_str}"
        )

        if self.wandb_run is not None:
            metrics = {
                "train_loss": loss,
                "learning_rate": lr,
                "steps_per_second": steps_per_sec,
                "epoch": self.epoch,
            }
            if grad_norm is not None:
                metrics["grad_norm"] = grad_norm
            if loss_components:
                for name, value in loss_components.items():
                    metrics[f"loss_{name}"] = value
            if self.curriculum_enabled and self._curriculum_active_segment:
                segment = self._curriculum_active_segment
                metrics["curriculum/max_residual_frames"] = segment["max_residual_frames"]
                metrics["curriculum/short_max"] = segment["short_max"]
                metrics["curriculum/short_prob"] = segment["short_prob"]
            if extra_metrics:
                metrics.update(extra_metrics)
            self.wandb_run.log(
                self._format_wandb_metrics(metrics),
                step=self.global_step,
            )

    def _save_checkpoint(self, metrics: Dict[str, float]) -> None:
        """Save checkpoint."""
        if not is_main_process():
            return

        self.checkpoint_manager.save(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            step=self.global_step,
            epoch=self.epoch,
            metrics=metrics,
            is_distributed=self.is_distributed,
        )

    def _to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move batch to device."""
        non_blocking = self.device.type == "cuda"
        return {
            k: v.to(self.device, non_blocking=non_blocking)
            if isinstance(v, torch.Tensor)
            else v
            for k, v in batch.items()
        }

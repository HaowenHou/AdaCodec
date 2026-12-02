import json
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from safetensors.torch import save_file

from vcvu.models.qwen3vl_vision_encoder import (
    Qwen3VLVisionPatchMerger,
    Qwen3VLVisionTransformer,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tiny_teacher(tmp_path):
    """Generate actual visual weights; no downloaded checkpoint or GPU is needed."""
    torch.set_num_threads(1)
    torch.manual_seed(123)
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    vision_cfg = {
        "patch_size": 16, "temporal_patch_size": 2, "hidden_size": 32,
        "intermediate_size": 64, "depth": 3, "num_heads": 4,
        "num_position_embeddings": 16, "spatial_merge_size": 2,
        "out_hidden_size": 64, "deepstack_visual_indexes": [1, 2],
        "hidden_act": "gelu_pytorch_tanh",
    }
    visual = Qwen3VLVisionTransformer(
        image_size=32, hidden_size=32, intermediate_size=64, num_layers=3,
        num_heads=4, num_position_embeddings=16, attn_implementation="eager",
    )
    state = {f"model.visual.{key}": value for key, value in visual.state_dict().items()
             if not key.startswith("norm.")}
    merger = Qwen3VLVisionPatchMerger(32, 64, 2)
    state.update({f"model.visual.merger.{key}": value for key, value in merger.state_dict().items()})
    for i in range(2):
        deep = Qwen3VLVisionPatchMerger(32, 64, 2, use_postshuffle_norm=True)
        state.update({f"model.visual.deepstack_merger_list.{i}.{key}": value
                      for key, value in deep.state_dict().items()})
    save_file(state, str(teacher / "model.safetensors"))
    (teacher / "config.json").write_text(json.dumps({"vision_config": vision_cfg}))
    (teacher / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {key: "model.safetensors" for key in state},
    }))
    return teacher


@pytest.fixture
def tiny_config(tiny_teacher, tmp_path):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="config")
    overrides = {
        "paths.teacher_model": str(tiny_teacher), "paths.gop_root": "unused",
        "paths.video_root": "unused", "output_dir": str(tmp_path / "run"),
        "model.encoder.image_size": 32, "model.attn_implementation": "eager",
        "model.residual_tokenizer.num_latent_tokens": 4,
        "model.residual_tokenizer.num_layers": 3, "model.residual_tokenizer.num_heads": 4,
        "model.reconstruction_module.num_layers": 2, "model.reconstruction_module.num_heads": 4,
        "model.deepstack.layers": [1, 2], "model.deepstack.reconstruction_layers": [1, 2],
        "model.time_embedding.max_seq_len": 2,
        "data.dataset.type": "dummy", "data.image_size": 32, "data.max_residual_frames": 2,
        "data.num_workers": 0, "data.val_num_workers": 0, "data.pin_memory": False,
        "training.amp.enabled": False, "training.max_steps": 1,
        "training.warmup_steps": 0, "training.log_interval": 1,
        "training.eval_interval": 1, "training.save_interval": 1,
        "training.batch_size": 2, "training.val_batch_size": 100,
        "training.curriculum.eval_lengths": [1, 2],
        "training.loss.deepstack_weights": {"final": 1.0, "l1": 1.0, "l2": 1.0},
        "training.curriculum.phases": [{
            "name": "L2", "max_residual_frames": 2, "steps": 2,
            "batch_size": 2, "gradient_accumulation_steps": 1,
            "stages": [{"steps": 2, "short_max": 2, "short_prob": 1.0}],
        }],
    }
    for key, value in overrides.items():
        OmegaConf.update(cfg, key, value, merge=False)
    return cfg

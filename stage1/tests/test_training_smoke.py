import os
from pathlib import Path
import subprocess
import sys

import torch
from omegaconf import OmegaConf

from vcvu.data import DummyResidualDataset, residual_collate_fn
from vcvu.losses import get_alignment_loss
from vcvu.models import VCVUModel

ROOT = Path(__file__).resolve().parents[1]


def test_reconstruction_gradients_and_frozen_teacher(tiny_config):
    model = VCVUModel.from_config(tiny_config).train()
    batch = residual_collate_fn([
        DummyResidualDataset(num_samples=2, max_residual_frames=2, image_size=32,
                             use_motion_vectors=True)[i] for i in range(2)
    ])
    teacher_before = {key: value.clone() for key, value in model.ref_encoder.state_dict().items()}
    trainable_before = {key: value.detach().clone() for key, value in model.named_parameters()
                        if value.requires_grad}
    optimizer = torch.optim.AdamW(model.get_trainable_parameters(), lr=1e-3)
    outputs = model(**{key: value for key, value in batch.items() if key != "meta"})
    loss_fn = get_alignment_loss("combined", l1_weight=1.0, cosine_weight=1.0)
    loss = loss_fn(outputs["pred_tokens"], outputs["target_tokens"])
    for layer, prediction in outputs["pred_tokens_deepstack"].items():
        part = loss_fn(prediction, outputs["target_tokens_deepstack"][layer])
        loss = loss + part
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in model.ref_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.res_merger.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.residual_tokenizer.parameters())
    optimizer.step()
    assert all(torch.equal(value, model.ref_encoder.state_dict()[key]) for key, value in teacher_before.items())
    assert any(not torch.equal(value, dict(model.named_parameters())[key]) for key, value in trainable_before.items())


def run_training(config, config_dir):
    config_dir.mkdir(exist_ok=True)
    payload = OmegaConf.to_container(config, resolve=True)
    payload["hydra"] = {"run": {"dir": str(Path(config.output_dir) / "hydra")},
                        "job": {"chdir": False}}
    OmegaConf.save(OmegaConf.create(payload), config_dir / "smoke.yaml", resolve=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONPATH": str(ROOT / "src"), "WANDB_MODE": "disabled"}
    proc = subprocess.run([
        sys.executable, str(ROOT / "scripts/train.py"),
        "--config-path", str(config_dir), "--config-name", "smoke",
    ], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-18000:]


def test_training_entry_saves_and_resumes(tiny_config, tmp_path):
    run_training(tiny_config, tmp_path / "config")
    output = Path(tiny_config.output_dir)
    checkpoint = output / "checkpoints/latest.pt"
    first = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert first["step"] == 1
    assert first["optimizer_state_dict"]["state"]
    assert "scheduler_state_dict" in first
    assert all(torch.isfinite(torch.tensor(value)) for value in first["metrics"].values())
    assert (output / "resolved_config.yaml").is_file()
    assert (output / "checkpoints/step_00000001.pt").is_file()
    tiny_config.training.resume = True
    tiny_config.training.resume_from = str(checkpoint)
    tiny_config.training.max_steps = 2
    run_training(tiny_config, tmp_path / "config")
    second = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert second["step"] == 2
    assert (output / "checkpoints/step_00000002.pt").is_file()

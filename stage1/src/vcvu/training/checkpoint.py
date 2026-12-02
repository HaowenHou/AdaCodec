"""Checkpoint management utilities."""

from typing import Optional, Dict, Any, List
from pathlib import Path
import shutil

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.cuda.amp import GradScaler
from loguru import logger


class CheckpointManager:
    """
    Manages model checkpoints during training.

    Features:
    - Save latest checkpoint (overwritten each time)
    - Save best checkpoint (based on metric)
    - Save periodic checkpoints
    - Resume training from checkpoint
    """

    def __init__(
        self,
        output_dir: str,
        max_keep: int = 5,
        save_best: bool = True,
        save_periodic: bool = True,
        periodic_interval: int = 1000,
        best_metric: str = "loss",
        best_mode: str = "min",
    ):
        """
        Initialize checkpoint manager.

        Args:
            output_dir: Directory to save checkpoints
            max_keep: Maximum number of periodic checkpoints to keep
            save_best: Whether to save best checkpoint
            save_periodic: Whether to save periodic checkpoints
            periodic_interval: Steps between periodic saves
            best_metric: Metric name for best checkpoint
            best_mode: "min" or "max" for best metric
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.max_keep = max_keep
        self.save_best = save_best
        self.save_periodic = save_periodic
        self.periodic_interval = periodic_interval
        self.best_metric = best_metric
        self.best_mode = best_mode

        # Track best metric value
        self.best_value = float("inf") if best_mode == "min" else float("-inf")

        # Track periodic checkpoints for cleanup
        self.periodic_checkpoints: List[Path] = []

        logger.info(
            f"CheckpointManager: output_dir={output_dir}, "
            f"max_keep={max_keep}, best_metric={best_metric}"
        )

    def save(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: Optional[LRScheduler],
        scaler: Optional[GradScaler],
        step: int,
        epoch: int,
        metrics: Dict[str, float],
        is_distributed: bool = False,
    ) -> None:
        """
        Save checkpoint based on current state.

        Args:
            model: Model to save
            optimizer: Optimizer state
            scheduler: Optional scheduler state
            scaler: Optional AMP scaler state
            step: Current training step
            epoch: Current epoch
            metrics: Current metrics
            is_distributed: Whether using DDP
        """
        # Build checkpoint dict
        checkpoint = {
            "step": step,
            "epoch": epoch,
            "metrics": metrics,
            "model_state_dict": self._get_model_state(model, is_distributed),
            "optimizer_state_dict": optimizer.state_dict(),
        }

        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()

        if scaler is not None:
            checkpoint["scaler_state_dict"] = scaler.state_dict()

        # Save latest
        latest_path = self.output_dir / "latest.pt"
        torch.save(checkpoint, latest_path)
        logger.debug(f"Saved latest checkpoint at step {step}")

        # Check if this is the best
        if self.save_best and self.best_metric in metrics:
            metric_value = metrics[self.best_metric]
            is_best = (
                (self.best_mode == "min" and metric_value < self.best_value)
                or (self.best_mode == "max" and metric_value > self.best_value)
            )

            if is_best:
                self.best_value = metric_value
                best_path = self.output_dir / "best.pt"
                torch.save(checkpoint, best_path)
                logger.info(
                    f"New best checkpoint at step {step}: "
                    f"{self.best_metric}={metric_value:.6f}"
                )

        # Save periodic
        if self.save_periodic and step % self.periodic_interval == 0:
            periodic_path = self.output_dir / f"step_{step:08d}.pt"
            torch.save(checkpoint, periodic_path)
            self.periodic_checkpoints.append(periodic_path)
            logger.info(f"Saved periodic checkpoint: {periodic_path.name}")

            # Cleanup old periodic checkpoints
            self._cleanup_periodic()

    def _get_model_state(
        self,
        model: nn.Module,
        is_distributed: bool,
    ) -> Dict[str, torch.Tensor]:
        """Get model state dict, handling DDP wrapper."""
        if is_distributed:
            return model.module.state_dict()
        return model.state_dict()

    def _cleanup_periodic(self) -> None:
        """Remove old periodic checkpoints."""
        while len(self.periodic_checkpoints) > self.max_keep:
            old_path = self.periodic_checkpoints.pop(0)
            if old_path.exists():
                old_path.unlink()
                logger.debug(f"Removed old checkpoint: {old_path.name}")

    def load_latest(
        self,
        model: nn.Module,
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[LRScheduler] = None,
        scaler: Optional[GradScaler] = None,
        is_distributed: bool = False,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """
        Load latest checkpoint.

        Args:
            model: Model to load state into
            optimizer: Optional optimizer to restore
            scheduler: Optional scheduler to restore
            scaler: Optional scaler to restore
            is_distributed: Whether using DDP
            strict: Strict state dict loading

        Returns:
            Checkpoint metadata (step, epoch, metrics)
        """
        return self.load(
            self.output_dir / "latest.pt",
            model,
            optimizer,
            scheduler,
            scaler,
            is_distributed,
            strict,
        )

    def load_best(
        self,
        model: nn.Module,
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[LRScheduler] = None,
        scaler: Optional[GradScaler] = None,
        is_distributed: bool = False,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """Load best checkpoint."""
        return self.load(
            self.output_dir / "best.pt",
            model,
            optimizer,
            scheduler,
            scaler,
            is_distributed,
            strict,
        )

    def load(
        self,
        path: Path,
        model: nn.Module,
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[LRScheduler] = None,
        scaler: Optional[GradScaler] = None,
        is_distributed: bool = False,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """
        Load checkpoint from path.

        Args:
            path: Checkpoint path
            model: Model to load state into
            optimizer: Optional optimizer to restore
            scheduler: Optional scheduler to restore
            scaler: Optional scaler to restore
            is_distributed: Whether using DDP
            strict: Strict state dict loading

        Returns:
            Checkpoint metadata
        """
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        logger.info(f"Loading checkpoint from {path}")

        checkpoint = torch.load(path, map_location="cpu")

        # Load model state
        if is_distributed:
            model.module.load_state_dict(checkpoint["model_state_dict"], strict=strict)
        else:
            model.load_state_dict(checkpoint["model_state_dict"], strict=strict)

        # Load optimizer state
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # Load scheduler state
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        # Load scaler state
        if scaler is not None and "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        # Return metadata
        return {
            "step": checkpoint.get("step", 0),
            "epoch": checkpoint.get("epoch", 0),
            "metrics": checkpoint.get("metrics", {}),
        }

    def has_checkpoint(self) -> bool:
        """Check if any checkpoint exists."""
        return (self.output_dir / "latest.pt").exists()

    def get_checkpoint_path(self, name: str) -> Path:
        """Get path for named checkpoint."""
        return self.output_dir / f"{name}.pt"


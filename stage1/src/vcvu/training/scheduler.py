"""Learning rate scheduler factory."""

from typing import Literal, Optional
import math

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from loguru import logger


class WarmupCosineScheduler(LRScheduler):
    """
    Cosine annealing with linear warmup.

    LR schedule:
    - Warmup: linear from 0 to base_lr
    - Cosine decay: base_lr -> min_lr
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 0.0,
        last_epoch: int = -1,
    ):
        """
        Initialize scheduler.

        Args:
            optimizer: Optimizer
            warmup_steps: Number of warmup steps
            total_steps: Total training steps
            min_lr: Minimum learning rate
            last_epoch: Last epoch (for resume)
        """
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        """Compute learning rate for current step."""
        step = self.last_epoch

        if step < self.warmup_steps:
            # Linear warmup
            scale = step / max(1, self.warmup_steps)
        else:
            # Cosine decay
            progress = (step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))

        return [
            self.min_lr + (base_lr - self.min_lr) * scale
            for base_lr in self.base_lrs
        ]


class WarmupLinearScheduler(LRScheduler):
    """
    Linear decay with linear warmup.

    LR schedule:
    - Warmup: linear from 0 to base_lr
    - Linear decay: base_lr -> min_lr
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 0.0,
        last_epoch: int = -1,
    ):
        """
        Initialize scheduler.

        Args:
            optimizer: Optimizer
            warmup_steps: Number of warmup steps
            total_steps: Total training steps
            min_lr: Minimum learning rate
            last_epoch: Last epoch (for resume)
        """
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        """Compute learning rate for current step."""
        step = self.last_epoch

        if step < self.warmup_steps:
            # Linear warmup
            scale = step / max(1, self.warmup_steps)
        else:
            # Linear decay
            progress = (step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            scale = 1.0 - progress

        return [
            self.min_lr + (base_lr - self.min_lr) * scale
            for base_lr in self.base_lrs
        ]


class WarmupConstantScheduler(LRScheduler):
    """
    Constant learning rate with warmup.

    LR schedule:
    - Warmup: linear from 0 to base_lr
    - Constant: base_lr
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        last_epoch: int = -1,
    ):
        """
        Initialize scheduler.

        Args:
            optimizer: Optimizer
            warmup_steps: Number of warmup steps
            last_epoch: Last epoch (for resume)
        """
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        """Compute learning rate for current step."""
        step = self.last_epoch

        if step < self.warmup_steps:
            scale = step / max(1, self.warmup_steps)
        else:
            scale = 1.0

        return [base_lr * scale for base_lr in self.base_lrs]


def get_scheduler(
    optimizer: Optimizer,
    scheduler_type: Literal["cosine", "linear", "constant", "step"] = "cosine",
    warmup_steps: int = 0,
    total_steps: int = 1000,
    min_lr: float = 0.0,
    step_size: int = 100,
    gamma: float = 0.1,
    **kwargs,
) -> LRScheduler:
    """
    Create learning rate scheduler.

    Args:
        optimizer: Optimizer
        scheduler_type: Type of scheduler
        warmup_steps: Number of warmup steps
        total_steps: Total training steps
        min_lr: Minimum learning rate
        step_size: Step size for StepLR
        gamma: Decay factor for StepLR
        **kwargs: Additional arguments

    Returns:
        LR scheduler
    """
    if scheduler_type == "cosine":
        scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_lr=min_lr,
        )
    elif scheduler_type == "linear":
        scheduler = WarmupLinearScheduler(
            optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_lr=min_lr,
        )
    elif scheduler_type == "constant":
        scheduler = WarmupConstantScheduler(
            optimizer,
            warmup_steps=warmup_steps,
        )
    elif scheduler_type == "step":
        # Use PyTorch's StepLR with optional warmup
        if warmup_steps > 0:
            logger.warning("StepLR does not support warmup, ignoring warmup_steps")
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma,
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    logger.info(
        f"Created {scheduler_type} scheduler: warmup={warmup_steps}, total={total_steps}"
    )

    return scheduler


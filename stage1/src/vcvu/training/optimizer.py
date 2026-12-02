"""Optimizer factory and parameter grouping utilities."""

from typing import List, Dict, Any, Optional, Iterator, Literal

import torch
import torch.nn as nn
from loguru import logger


def get_optimizer_groups(
    model: nn.Module,
    weight_decay: float = 0.01,
    no_decay_keywords: List[str] = ["bias", "LayerNorm", "layernorm", "layer_norm", "ln_", "ln."],
    lr_scale_groups: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """
    Create optimizer parameter groups with weight decay handling.

    Args:
        model: Model to create groups for
        weight_decay: Base weight decay
        no_decay_keywords: Keywords identifying parameters without decay
        lr_scale_groups: Optional dict mapping parameter name patterns to LR scales

    Returns:
        List of parameter group dicts
    """
    # Separate parameters into decay/no-decay groups
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Check if this parameter should skip weight decay
        if any(nd in name for nd in no_decay_keywords):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    # Log parameter counts
    n_decay = sum(p.numel() for p in decay_params)
    n_no_decay = sum(p.numel() for p in no_decay_params)
    logger.info(
        f"Optimizer groups: {n_decay:,} params with decay, "
        f"{n_no_decay:,} without decay"
    )

    return groups


def get_optimizer(
    model: nn.Module,
    optimizer_type: Literal["adamw", "adam", "sgd"] = "adamw",
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    betas: tuple = (0.9, 0.999),
    eps: float = 1e-8,
    momentum: float = 0.9,
    use_param_groups: bool = True,
    **kwargs,
) -> torch.optim.Optimizer:
    """
    Create optimizer.

    Args:
        model: Model to optimize
        optimizer_type: Type of optimizer
        lr: Learning rate
        weight_decay: Weight decay
        betas: Adam betas
        eps: Adam epsilon
        momentum: SGD momentum
        use_param_groups: Whether to use parameter groups for weight decay
        **kwargs: Additional optimizer arguments

    Returns:
        Optimizer instance
    """
    # Get parameters
    if use_param_groups and optimizer_type in ["adamw", "adam"]:
        params = get_optimizer_groups(model, weight_decay=weight_decay)
    else:
        params = [p for p in model.parameters() if p.requires_grad]

    # Create optimizer
    if optimizer_type == "adamw":
        optimizer = torch.optim.AdamW(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay if not use_param_groups else 0.0,
            **kwargs,
        )
    elif optimizer_type == "adam":
        optimizer = torch.optim.Adam(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay if not use_param_groups else 0.0,
            **kwargs,
        )
    elif optimizer_type == "sgd":
        optimizer = torch.optim.SGD(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")

    logger.info(
        f"Created {optimizer_type} optimizer: lr={lr}, weight_decay={weight_decay}"
    )

    return optimizer

"""Reproducibility utilities."""

import random
import os

import torch
import numpy as np
from loguru import logger


def set_seed(seed: int, deterministic: bool = False) -> None:
    """
    Set random seed for reproducibility.

    Args:
        seed: Random seed
        deterministic: Whether to enable deterministic mode (may impact performance)
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Enable deterministic algorithms
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

        logger.info(
            f"Seed set to {seed} with deterministic mode "
            "(may reduce performance)"
        )
    else:
        torch.backends.cudnn.benchmark = True
        logger.info(f"Seed set to {seed}")


def seed_worker(worker_id: int) -> None:
    """
    Worker init function for DataLoader reproducibility.

    Use as worker_init_fn in DataLoader.

    Args:
        worker_id: DataLoader worker ID
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_generator(seed: int) -> torch.Generator:
    """
    Create a seeded random generator for DataLoader.

    Args:
        seed: Random seed

    Returns:
        Seeded generator
    """
    g = torch.Generator()
    g.manual_seed(seed)
    return g


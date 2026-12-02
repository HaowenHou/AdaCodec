"""Logging setup with loguru and optional WandB integration."""

import sys
from typing import Optional
from pathlib import Path

from loguru import logger


def setup_logging(
    output_dir: Optional[str] = None,
    log_level: str = "INFO",
    log_file: bool = True,
    rank: int = 0,
) -> None:
    """
    Setup logging with loguru.

    Args:
        output_dir: Directory for log files
        log_level: Logging level
        log_file: Whether to write to file
        rank: Process rank (for distributed)
    """
    # Remove default handler
    logger.remove()

    # Custom format
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )

    # Only log to stdout from rank 0
    if rank == 0:
        logger.add(
            sys.stdout,
            format=log_format,
            level=log_level,
            colorize=True,
        )

    # Add file handler if requested
    if log_file and output_dir is not None:
        log_path = Path(output_dir) / f"train_rank{rank}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        logger.add(
            log_path,
            format=log_format,
            level=log_level,
            rotation="100 MB",
            retention="7 days",
        )

        if rank == 0:
            logger.info(f"Logging to {log_path}")


def get_logger(name: str = None):
    """
    Get logger instance.

    Args:
        name: Logger name (unused, for compatibility)

    Returns:
        Logger instance
    """
    return logger


def setup_wandb(
    project: str,
    name: str,
    config: dict,
    output_dir: str,
    enabled: bool = True,
    offline: bool = False,
    rank: int = 0,
):
    """
    Setup Weights & Biases logging.

    Args:
        project: WandB project name
        name: Run name
        config: Configuration dict
        output_dir: Output directory
        enabled: Whether WandB is enabled
        offline: Whether to run in offline mode
        rank: Process rank

    Returns:
        WandB run object or None
    """
    if not enabled or rank != 0:
        return None

    try:
        import wandb

        run = wandb.init(
            project=project,
            name=name,
            config=config,
            dir=output_dir,
            mode="offline" if offline else "online",
        )

        logger.info(f"WandB initialized: {run.url}")

        return run

    except ImportError:
        logger.warning("WandB not installed. Skipping WandB logging.")
        return None
    except Exception as e:
        logger.warning(f"Failed to initialize WandB: {e}")
        return None


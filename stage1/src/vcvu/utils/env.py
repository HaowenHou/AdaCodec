"""Environment information utilities."""

import os
import platform
import subprocess
from typing import Dict, Any, Optional
from datetime import datetime

import torch
from loguru import logger


def get_env_info() -> Dict[str, Any]:
    """
    Collect environment information for logging.

    Returns:
        Dictionary with environment details
    """
    info = {
        "timestamp": datetime.now().isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
        "torch": {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
    }

    # CUDA info
    if torch.cuda.is_available():
        info["torch"]["cuda_version"] = torch.version.cuda
        info["torch"]["cudnn_version"] = torch.backends.cudnn.version()
        info["torch"]["num_gpus"] = torch.cuda.device_count()

        # GPU info
        info["gpus"] = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            info["gpus"].append({
                "name": props.name,
                "total_memory_gb": props.total_memory / (1024**3),
                "major": props.major,
                "minor": props.minor,
            })

    # Git info
    info["git"] = get_git_info()

    # Environment variables (selected)
    env_vars = [
        "CUDA_VISIBLE_DEVICES",
        "WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
    ]
    info["env_vars"] = {k: os.environ.get(k) for k in env_vars if k in os.environ}

    return info


def get_git_info() -> Dict[str, Optional[str]]:
    """
    Get git repository information.

    Returns:
        Dictionary with git commit, branch, etc.
    """
    git_info = {
        "commit": None,
        "branch": None,
        "dirty": None,
    }

    try:
        # Get commit hash
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            git_info["commit"] = result.stdout.strip()

        # Get branch name
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            git_info["branch"] = result.stdout.strip()

        # Check if dirty
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            git_info["dirty"] = len(result.stdout.strip()) > 0

    except Exception:
        pass

    return git_info


def log_env_info() -> None:
    """Log environment information."""
    info = get_env_info()

    logger.info("=" * 60)
    logger.info("Environment Information")
    logger.info("=" * 60)

    # Platform
    logger.info(
        f"Platform: {info['platform']['system']} {info['platform']['release']} "
        f"({info['platform']['machine']})"
    )
    logger.info(f"Python: {info['platform']['python_version']}")

    # PyTorch
    logger.info(f"PyTorch: {info['torch']['version']}")
    if info["torch"]["cuda_available"]:
        logger.info(f"CUDA: {info['torch']['cuda_version']}")
        logger.info(f"cuDNN: {info['torch']['cudnn_version']}")
        logger.info(f"GPUs: {info['torch']['num_gpus']}")
        for i, gpu in enumerate(info.get("gpus", [])):
            logger.info(f"  GPU {i}: {gpu['name']} ({gpu['total_memory_gb']:.1f} GB)")

    # Git
    git = info.get("git", {})
    if git.get("commit"):
        dirty_str = " (dirty)" if git.get("dirty") else ""
        logger.info(f"Git: {git['branch']} @ {git['commit'][:8]}{dirty_str}")

    # Distributed
    if "WORLD_SIZE" in info.get("env_vars", {}):
        logger.info(
            f"Distributed: rank {info['env_vars'].get('RANK')}/{info['env_vars'].get('WORLD_SIZE')}"
        )

    logger.info("=" * 60)


def save_env_info(output_path: str) -> None:
    """
    Save environment information to file.

    Args:
        output_path: Output file path (JSON)
    """
    import json

    info = get_env_info()

    with open(output_path, "w") as f:
        json.dump(info, f, indent=2)

    logger.info(f"Environment info saved to {output_path}")


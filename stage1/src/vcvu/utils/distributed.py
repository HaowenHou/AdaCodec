"""Distributed training utilities."""

from typing import Dict, Any, List, Optional
import os

import torch
import torch.distributed as dist
from loguru import logger


def setup_distributed(backend: str = "nccl") -> bool:
    """
    Setup distributed training.

    Should be called at the start of training when using torchrun.

    Args:
        backend: Distributed backend ("nccl" for GPU, "gloo" for CPU)

    Returns:
        Whether distributed training is enabled
    """
    # Check if we're in a distributed environment
    if "RANK" not in os.environ:
        logger.info("Not in distributed environment, running single process")
        return False

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    # Set device
    torch.cuda.set_device(local_rank)

    # Initialize process group
    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
    )

    logger.info(
        f"Distributed training initialized: rank={rank}, "
        f"local_rank={local_rank}, world_size={world_size}"
    )

    return True


def cleanup_distributed() -> None:
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    """Check if this is the main process (rank 0)."""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def get_world_size() -> int:
    """Get world size (number of processes)."""
    if not dist.is_initialized():
        return 1
    return dist.get_world_size()


def get_rank() -> int:
    """Get process rank."""
    if not dist.is_initialized():
        return 0
    return dist.get_rank()


def get_local_rank() -> int:
    """Get local rank (GPU index on current node)."""
    if "LOCAL_RANK" in os.environ:
        return int(os.environ["LOCAL_RANK"])
    return 0


def reduce_dict(
    input_dict: Dict[str, float],
    average: bool = True,
) -> Dict[str, float]:
    """
    Reduce dictionary values across all processes.

    Args:
        input_dict: Dictionary with float values
        average: Whether to average (True) or sum (False)

    Returns:
        Reduced dictionary
    """
    if not dist.is_initialized():
        return input_dict

    world_size = get_world_size()

    # Convert to tensor
    names = list(input_dict.keys())
    values = torch.tensor(
        [input_dict[k] for k in names],
        dtype=torch.float32,
        device="cuda",
    )

    # All-reduce
    dist.all_reduce(values, op=dist.ReduceOp.SUM)

    if average:
        values /= world_size

    # Convert back to dict
    reduced_dict = {k: v.item() for k, v in zip(names, values)}

    return reduced_dict


def all_gather(tensor: torch.Tensor) -> List[torch.Tensor]:
    """
    Gather tensors from all processes.

    Args:
        tensor: Local tensor

    Returns:
        List of tensors from all processes
    """
    if not dist.is_initialized():
        return [tensor]

    world_size = get_world_size()

    # Create output tensors
    tensors_gather = [
        torch.zeros_like(tensor) for _ in range(world_size)
    ]

    # All-gather
    dist.all_gather(tensors_gather, tensor)

    return tensors_gather


def broadcast(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
    """
    Broadcast tensor from source process.

    Args:
        tensor: Tensor to broadcast
        src: Source rank

    Returns:
        Broadcast tensor
    """
    if not dist.is_initialized():
        return tensor

    dist.broadcast(tensor, src=src)
    return tensor


def barrier() -> None:
    """Synchronize all processes."""
    if dist.is_initialized():
        dist.barrier()


def wrap_model_ddp(
    model: torch.nn.Module,
    device_ids: Optional[List[int]] = None,
    find_unused_parameters: bool = False,
) -> torch.nn.Module:
    """
    Wrap model with DistributedDataParallel.

    Args:
        model: Model to wrap
        device_ids: GPU device IDs
        find_unused_parameters: Whether to find unused parameters

    Returns:
        DDP-wrapped model
    """
    if not dist.is_initialized():
        return model

    local_rank = get_local_rank()

    if device_ids is None:
        device_ids = [local_rank]

    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=device_ids,
        find_unused_parameters=find_unused_parameters,
    )

    logger.info(f"Model wrapped with DDP on device {device_ids}")

    return model


"""Batch collation functions for residual video encoding."""

from typing import Dict, List, Optional, Any

import torch
from loguru import logger


def residual_collate_fn(
    batch: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Collate function for residual video dataset.

    Handles variable-length sequences by padding if necessary.

    Args:
        batch: List of sample dictionaries

    Returns:
        Batched dictionary with:
        - ref_frame: (B, C, H, W)
        - target_frame: (B, C, H, W)
        - residual_frames: (B, N, C, H, W)
        - motion_vectors: (B, N, 2, H, W) if present
        - time_indices: (B, N)
        - padding_mask: (B, N) if padding was applied
        - meta: list[dict] if present in samples
    """
    if not batch:
        raise ValueError("Empty batch")

    # Check if all samples have the same number of residual frames
    num_residuals = [sample["residual_frames"].shape[0] for sample in batch]
    max_residuals = max(num_residuals)
    needs_padding = any(n != max_residuals for n in num_residuals)

    # Stack reference and target frames
    ref_frames = torch.stack([sample["ref_frame"] for sample in batch], dim=0)
    target_frames = torch.stack([sample["target_frame"] for sample in batch], dim=0)

    # Handle residual frames
    if needs_padding:
        # Pad residual frames to max length
        padded_residuals = []
        padding_mask = []

        for sample in batch:
            residuals = sample["residual_frames"]
            n_res = residuals.shape[0]

            if n_res < max_residuals:
                # Pad with zeros
                pad_size = max_residuals - n_res
                padding = torch.zeros(
                    pad_size, *residuals.shape[1:], dtype=residuals.dtype
                )
                residuals = torch.cat([residuals, padding], dim=0)
                mask = torch.cat([
                    torch.zeros(n_res, dtype=torch.bool),
                    torch.ones(pad_size, dtype=torch.bool),
                ])
            else:
                mask = torch.zeros(n_res, dtype=torch.bool)

            padded_residuals.append(residuals)
            padding_mask.append(mask)

        residual_frames = torch.stack(padded_residuals, dim=0)
        padding_mask = torch.stack(padding_mask, dim=0)
    else:
        residual_frames = torch.stack(
            [sample["residual_frames"] for sample in batch], dim=0
        )
        padding_mask = None

    # Handle time indices
    if needs_padding:
        # Pad time indices
        padded_indices = []
        for sample in batch:
            indices = sample["time_indices"]
            n_idx = indices.shape[0]
            if n_idx < max_residuals:
                padding = torch.zeros(max_residuals - n_idx, dtype=indices.dtype)
                indices = torch.cat([indices, padding])
            padded_indices.append(indices)
        time_indices = torch.stack(padded_indices, dim=0)
    else:
        time_indices = torch.stack([sample["time_indices"] for sample in batch], dim=0)

    # Build output
    output = {
        "ref_frame": ref_frames,
        "target_frame": target_frames,
        "residual_frames": residual_frames,
        "time_indices": time_indices,
    }

    if padding_mask is not None:
        output["padding_mask"] = padding_mask

    # Handle motion vectors if present
    if "motion_vectors" in batch[0]:
        if needs_padding:
            padded_mvs = []
            for sample in batch:
                mv = sample["motion_vectors"]
                n_mv = mv.shape[0]
                if n_mv < max_residuals:
                    padding = torch.zeros(
                        max_residuals - n_mv, *mv.shape[1:], dtype=mv.dtype
                    )
                    mv = torch.cat([mv, padding], dim=0)
                padded_mvs.append(mv)
            motion_vectors = torch.stack(padded_mvs, dim=0)
        else:
            motion_vectors = torch.stack(
                [sample["motion_vectors"] for sample in batch], dim=0
            )
        output["motion_vectors"] = motion_vectors

    if "meta" in batch[0]:
        if any("meta" not in sample for sample in batch):
            raise ValueError("Inconsistent batch: some samples are missing meta")
        output["meta"] = [sample["meta"] for sample in batch]

    return output


def simple_collate_fn(
    batch: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """
    Simple collate function without padding support.

    Assumes all samples have the same dimensions.

    Args:
        batch: List of sample dictionaries

    Returns:
        Batched dictionary
    """
    if not batch:
        raise ValueError("Empty batch")

    # Get all keys from first sample
    keys = batch[0].keys()

    # Stack all tensors
    output = {}
    for key in keys:
        tensors = [sample[key] for sample in batch]
        output[key] = torch.stack(tensors, dim=0)

    return output

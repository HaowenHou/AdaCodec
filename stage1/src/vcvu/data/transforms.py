"""Data transforms for residual video encoding."""

from typing import Optional, Tuple, List, Callable
import random

import torch
import torch.nn.functional as F
from loguru import logger


class ResidualTransform:
    """
    Composite transform that applies the same spatial transform
    to all frames in a sample.

    Ensures consistency between ref, target, residuals, and MV.
    """

    def __init__(self, transforms: List[Callable]):
        """
        Initialize composite transform.

        Args:
            transforms: List of transforms to apply
        """
        self.transforms = transforms

    def __call__(
        self,
        ref_frame: torch.Tensor,
        target_frame: torch.Tensor,
        residual_frames: torch.Tensor,
        motion_vectors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Apply transforms to all frames.

        Args:
            ref_frame: Reference frame (C, H, W)
            target_frame: Target frame (C, H, W)
            residual_frames: Residual frames (N, C, H, W)
            motion_vectors: Motion vectors (N, 2, H, W) or None

        Returns:
            Transformed tensors
        """
        for transform in self.transforms:
            ref_frame, target_frame, residual_frames, motion_vectors = transform(
                ref_frame, target_frame, residual_frames, motion_vectors
            )

        return ref_frame, target_frame, residual_frames, motion_vectors


class NormalizeResidual:
    """
    Normalize residual frames.

    Options:
    - minmax: Scale to [-1, 1]
    - standard: Zero mean, unit variance
    - imagenet: ImageNet mean/std normalization
    """

    def __init__(
        self,
        method: str = "imagenet",
        mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
        std: Tuple[float, ...] = (0.229, 0.224, 0.225),
    ):
        """
        Initialize normalization.

        Args:
            method: Normalization method
            mean: Mean values per channel
            std: Std values per channel
        """
        self.method = method
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def __call__(
        self,
        ref_frame: torch.Tensor,
        target_frame: torch.Tensor,
        residual_frames: torch.Tensor,
        motion_vectors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Apply normalization."""
        # Move mean/std to device
        device = ref_frame.device
        mean = self.mean.to(device)
        std = self.std.to(device)

        if self.method == "imagenet":
            ref_frame = (ref_frame - mean) / std
            target_frame = (target_frame - mean) / std
            # For residuals, might want different treatment
            residual_frames = (residual_frames - mean.unsqueeze(0)) / std.unsqueeze(0)
        elif self.method == "minmax":
            # Scale to [-1, 1]
            ref_frame = ref_frame * 2.0 - 1.0
            target_frame = target_frame * 2.0 - 1.0
            residual_frames = residual_frames * 2.0 - 1.0
        elif self.method == "standard":
            # Zero mean, unit variance per sample
            ref_frame = (ref_frame - ref_frame.mean()) / (ref_frame.std() + 1e-8)
            target_frame = (target_frame - target_frame.mean()) / (target_frame.std() + 1e-8)
            # Per-frame normalization for residuals
            for i in range(residual_frames.shape[0]):
                residual_frames[i] = (
                    residual_frames[i] - residual_frames[i].mean()
                ) / (residual_frames[i].std() + 1e-8)

        return ref_frame, target_frame, residual_frames, motion_vectors


class RandomHorizontalFlip:
    """Random horizontal flip applied consistently to all frames."""

    def __init__(self, p: float = 0.5):
        """
        Initialize flip transform.

        Args:
            p: Probability of flipping
        """
        self.p = p

    def __call__(
        self,
        ref_frame: torch.Tensor,
        target_frame: torch.Tensor,
        residual_frames: torch.Tensor,
        motion_vectors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Apply random horizontal flip."""
        if random.random() < self.p:
            ref_frame = torch.flip(ref_frame, dims=[-1])
            target_frame = torch.flip(target_frame, dims=[-1])
            residual_frames = torch.flip(residual_frames, dims=[-1])

            if motion_vectors is not None:
                motion_vectors = torch.flip(motion_vectors, dims=[-1])
                # Negate horizontal component of MV
                motion_vectors[:, 0, :, :] = -motion_vectors[:, 0, :, :]

        return ref_frame, target_frame, residual_frames, motion_vectors


class RandomCrop:
    """Random crop applied consistently to all frames."""

    def __init__(self, size: int):
        """
        Initialize random crop.

        Args:
            size: Output size (square crop)
        """
        self.size = size

    def __call__(
        self,
        ref_frame: torch.Tensor,
        target_frame: torch.Tensor,
        residual_frames: torch.Tensor,
        motion_vectors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Apply random crop."""
        _, h, w = ref_frame.shape

        if h < self.size or w < self.size:
            # Resize if too small
            ref_frame = F.interpolate(
                ref_frame.unsqueeze(0), size=self.size, mode="bilinear"
            ).squeeze(0)
            target_frame = F.interpolate(
                target_frame.unsqueeze(0), size=self.size, mode="bilinear"
            ).squeeze(0)
            residual_frames = F.interpolate(
                residual_frames, size=self.size, mode="bilinear"
            )
            if motion_vectors is not None:
                motion_vectors = F.interpolate(
                    motion_vectors, size=self.size, mode="bilinear"
                )
            return ref_frame, target_frame, residual_frames, motion_vectors

        # Random crop position
        top = random.randint(0, h - self.size)
        left = random.randint(0, w - self.size)

        ref_frame = ref_frame[:, top : top + self.size, left : left + self.size]
        target_frame = target_frame[:, top : top + self.size, left : left + self.size]
        residual_frames = residual_frames[
            :, :, top : top + self.size, left : left + self.size
        ]

        if motion_vectors is not None:
            motion_vectors = motion_vectors[
                :, :, top : top + self.size, left : left + self.size
            ]

        return ref_frame, target_frame, residual_frames, motion_vectors


class CenterCrop:
    """Center crop applied consistently to all frames."""

    def __init__(self, size: int):
        """
        Initialize center crop.

        Args:
            size: Output size (square crop)
        """
        self.size = size

    def __call__(
        self,
        ref_frame: torch.Tensor,
        target_frame: torch.Tensor,
        residual_frames: torch.Tensor,
        motion_vectors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Apply center crop."""
        _, h, w = ref_frame.shape

        top = (h - self.size) // 2
        left = (w - self.size) // 2

        ref_frame = ref_frame[:, top : top + self.size, left : left + self.size]
        target_frame = target_frame[:, top : top + self.size, left : left + self.size]
        residual_frames = residual_frames[
            :, :, top : top + self.size, left : left + self.size
        ]

        if motion_vectors is not None:
            motion_vectors = motion_vectors[
                :, :, top : top + self.size, left : left + self.size
            ]

        return ref_frame, target_frame, residual_frames, motion_vectors


class Resize:
    """Resize all frames to target size."""

    def __init__(self, size: int, mode: str = "bilinear"):
        """
        Initialize resize.

        Args:
            size: Output size (square)
            mode: Interpolation mode
        """
        self.size = size
        self.mode = mode

    def __call__(
        self,
        ref_frame: torch.Tensor,
        target_frame: torch.Tensor,
        residual_frames: torch.Tensor,
        motion_vectors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Apply resize."""
        ref_frame = F.interpolate(
            ref_frame.unsqueeze(0),
            size=(self.size, self.size),
            mode=self.mode,
            align_corners=False if self.mode != "nearest" else None,
        ).squeeze(0)

        target_frame = F.interpolate(
            target_frame.unsqueeze(0),
            size=(self.size, self.size),
            mode=self.mode,
            align_corners=False if self.mode != "nearest" else None,
        ).squeeze(0)

        residual_frames = F.interpolate(
            residual_frames,
            size=(self.size, self.size),
            mode=self.mode,
            align_corners=False if self.mode != "nearest" else None,
        )

        if motion_vectors is not None:
            # Scale MV values when resizing
            _, _, h, w = motion_vectors.shape
            scale_h = self.size / h
            scale_w = self.size / w

            motion_vectors = F.interpolate(
                motion_vectors,
                size=(self.size, self.size),
                mode=self.mode,
                align_corners=False if self.mode != "nearest" else None,
            )
            motion_vectors[:, 0, :, :] *= scale_w
            motion_vectors[:, 1, :, :] *= scale_h

        return ref_frame, target_frame, residual_frames, motion_vectors


def get_train_transforms(
    image_size: int = 512,
    normalize_method: str = "imagenet",
    random_flip: bool = True,
    random_crop: bool = False,
) -> ResidualTransform:
    """
    Get training transforms.

    Args:
        image_size: Target image size
        normalize_method: Normalization method
        random_flip: Whether to apply random horizontal flip
        random_crop: Whether to apply random crop

    Returns:
        Composite transform
    """
    transforms = []

    # Resize to target size
    transforms.append(Resize(image_size))

    # Random augmentations
    if random_flip:
        transforms.append(RandomHorizontalFlip(p=0.5))

    if random_crop:
        # Resize slightly larger, then crop
        transforms.insert(0, Resize(int(image_size * 1.1)))
        transforms.append(RandomCrop(image_size))

    # Normalize
    transforms.append(NormalizeResidual(method=normalize_method))

    return ResidualTransform(transforms)


def get_val_transforms(
    image_size: int = 512,
    normalize_method: str = "imagenet",
) -> ResidualTransform:
    """
    Get validation transforms.

    Args:
        image_size: Target image size
        normalize_method: Normalization method

    Returns:
        Composite transform
    """
    transforms = [
        Resize(image_size),
        NormalizeResidual(method=normalize_method),
    ]

    return ResidualTransform(transforms)


"""Motion Vector (MV) adapters for incorporating motion information."""

from abc import ABC, abstractmethod
from typing import Optional, Literal

import torch
import torch.nn as nn
from loguru import logger


class MVAdapterBase(ABC, nn.Module):
    """Abstract base class for motion vector adapters."""

    @abstractmethod
    def forward(
        self,
        rgb: torch.Tensor,
        mv: torch.Tensor,
    ) -> torch.Tensor:
        """
        Incorporate motion vectors into the input.

        Args:
            rgb: RGB image of shape (B, 3, H, W)
            mv: Motion vectors of shape (B, 2, H, W)

        Returns:
            Adapted input for the vision encoder
        """
        pass


class FiveChannelAdapter(MVAdapterBase):
    """
    Five-channel adapter: concatenates RGB with MV channels.

    Extends the first conv layer from 3 channels to 5 channels.
    New channels are zero-initialized for smooth transfer from pretrained weights.
    """

    def __init__(
        self,
        original_conv: nn.Conv2d,
        mv_normalize: Literal["minmax", "grid_scale"] = "grid_scale",
        mv_scale: float = 1.0,
    ):
        """
        Initialize five-channel adapter.

        Args:
            original_conv: Original 3-channel conv layer to extend
            mv_normalize: MV normalization method
            mv_scale: Scale factor for MV values
        """
        super().__init__()

        self.mv_normalize = mv_normalize
        self.mv_scale = mv_scale

        # Create new conv with 5 input channels
        self.conv = nn.Conv2d(
            in_channels=5,
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=original_conv.bias is not None,
        )

        # Copy weights from original conv
        with torch.no_grad():
            # Copy RGB channel weights
            self.conv.weight[:, :3, :, :] = original_conv.weight

            # Zero-initialize MV channel weights
            self.conv.weight[:, 3:, :, :] = 0.0

            # Copy bias if exists
            if original_conv.bias is not None:
                self.conv.bias.copy_(original_conv.bias)

        logger.info(
            f"FiveChannelAdapter: extended conv1 from 3ch to 5ch, "
            f"mv_normalize={mv_normalize}"
        )

    def _normalize_mv(self, mv: torch.Tensor) -> torch.Tensor:
        """Normalize motion vectors."""
        if self.mv_normalize == "minmax":
            # Normalize to [-1, 1]
            mv_min = mv.amin(dim=(2, 3), keepdim=True)
            mv_max = mv.amax(dim=(2, 3), keepdim=True)
            mv_range = mv_max - mv_min + 1e-8
            mv = 2.0 * (mv - mv_min) / mv_range - 1.0
        elif self.mv_normalize == "grid_scale":
            # Scale by image dimensions (already in pixel units)
            # Normalize by typical macroblock size
            mv = mv * self.mv_scale / 16.0

        return mv

    def forward(
        self,
        rgb: torch.Tensor,
        mv: torch.Tensor,
    ) -> torch.Tensor:
        """
        Concatenate RGB and normalized MV, apply conv.

        Args:
            rgb: RGB image of shape (B, 3, H, W)
            mv: Motion vectors of shape (B, 2, H, W)

        Returns:
            Conv output of shape (B, out_channels, H', W')
        """
        # Normalize MV
        mv_norm = self._normalize_mv(mv)

        # Concatenate: (B, 5, H, W)
        x = torch.cat([rgb, mv_norm], dim=1)

        # Apply extended conv
        return self.conv(x)


class SAMStyleAdapter(MVAdapterBase):
    """
    SAM-style adapter: encodes MV as embedding and adds to patch tokens.

    Inspired by SAM's prompt encoder, this adapter:
    1. Encodes MV into an embedding using a small network
    2. Adds the MV embedding to the patch token embeddings
    """

    def __init__(
        self,
        hidden_dim: int,
        patch_size: int = 16,
        mv_embed_dim: int = 64,
        mv_normalize: Literal["minmax", "grid_scale"] = "grid_scale",
    ):
        """
        Initialize SAM-style adapter.

        Args:
            hidden_dim: Output embedding dimension (matches patch token dim)
            patch_size: Patch size for downsampling MV
            mv_embed_dim: Intermediate MV embedding dimension
            mv_normalize: MV normalization method
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.mv_normalize = mv_normalize

        # MV encoder: downsample to patch resolution and project
        self.mv_encoder = nn.Sequential(
            # Downsample to patch resolution
            nn.Conv2d(2, mv_embed_dim, kernel_size=patch_size, stride=patch_size),
            nn.GELU(),
            nn.Conv2d(mv_embed_dim, hidden_dim, kernel_size=1),
        )

        # Learnable scale for MV embedding (initialized small)
        self.mv_scale = nn.Parameter(torch.tensor(0.1))

        logger.info(
            f"SAMStyleAdapter: patch_size={patch_size}, "
            f"hidden_dim={hidden_dim}, mv_embed_dim={mv_embed_dim}"
        )

    def _normalize_mv(self, mv: torch.Tensor) -> torch.Tensor:
        """Normalize motion vectors."""
        if self.mv_normalize == "minmax":
            mv_min = mv.amin(dim=(2, 3), keepdim=True)
            mv_max = mv.amax(dim=(2, 3), keepdim=True)
            mv_range = mv_max - mv_min + 1e-8
            mv = 2.0 * (mv - mv_min) / mv_range - 1.0
        elif self.mv_normalize == "grid_scale":
            mv = mv / 16.0

        return mv

    def forward(
        self,
        rgb: torch.Tensor,
        mv: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode MV and return as patch-level embedding.

        Note: This returns the MV embedding only. The caller is responsible
        for adding it to the patch tokens.

        Args:
            rgb: RGB image of shape (B, 3, H, W) - not used, for interface compatibility
            mv: Motion vectors of shape (B, 2, H, W)

        Returns:
            MV embedding of shape (B, num_patches, hidden_dim)
        """
        # Normalize MV
        mv_norm = self._normalize_mv(mv)

        # Encode MV: (B, 2, H, W) -> (B, hidden_dim, H/p, W/p)
        mv_embed = self.mv_encoder(mv_norm)

        # Flatten: (B, hidden_dim, H/p, W/p) -> (B, num_patches, hidden_dim)
        mv_embed = mv_embed.flatten(2).transpose(1, 2)

        # Scale
        mv_embed = self.mv_scale * mv_embed

        return mv_embed

    def apply_to_tokens(
        self,
        patch_tokens: torch.Tensor,
        mv: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply MV embedding to patch tokens.

        Args:
            patch_tokens: Patch token embeddings of shape (B, num_patches, hidden_dim)
            mv: Motion vectors of shape (B, 2, H, W)

        Returns:
            Patch tokens with MV embedding added
        """
        mv_embed = self.forward(None, mv)
        return patch_tokens + mv_embed


class IdentityMVAdapter(MVAdapterBase):
    """
    Identity adapter: no MV processing, returns RGB directly.

    Useful for ablation studies or when MV is not available.
    """

    def __init__(self):
        super().__init__()
        logger.info("IdentityMVAdapter: MV will be ignored")

    def forward(
        self,
        rgb: torch.Tensor,
        mv: torch.Tensor,
    ) -> torch.Tensor:
        """Return RGB directly, ignoring MV."""
        return rgb


def get_mv_adapter(
    adapter_type: Literal["five_channel", "sam_style", "identity"],
    **kwargs,
) -> MVAdapterBase:
    """
    Factory function to create MV adapter.

    Args:
        adapter_type: Type of adapter
        **kwargs: Additional arguments for specific adapter types

    Returns:
        MV adapter module
    """
    if adapter_type == "five_channel":
        if "original_conv" not in kwargs:
            raise ValueError("FiveChannelAdapter requires 'original_conv' argument")
        return FiveChannelAdapter(**kwargs)
    elif adapter_type == "sam_style":
        return SAMStyleAdapter(**kwargs)
    elif adapter_type == "identity":
        return IdentityMVAdapter()
    else:
        raise ValueError(f"Unknown MV adapter type: {adapter_type}")


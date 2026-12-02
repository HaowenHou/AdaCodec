"""
Qwen3-VL Token Merger (2x2 patch merger).

This module provides a standalone implementation of Qwen3-VL's spatial 2x2 merger,
so it can be duplicated and trained independently for different token streams
(e.g. reference vs residual).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from .qwen3vl_vision_encoder import Qwen3VLVisionEncoder, Qwen3VLVisionPatchMerger


class Qwen3VLVisionTokenMerger(nn.Module):
    """
    Standalone Qwen3-VL patch merger wrapper.

    - Input tokens are assumed to form a square grid in row-major order.
    - The merge operation groups tokens in (spatial_merge_size x spatial_merge_size)
      windows (default 2x2), concatenates their hidden dims, then applies LN + MLP.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        out_hidden_size: int,
        spatial_merge_size: int = 2,
        deepstack_visual_indexes: Optional[list[int]] = None,
    ) -> None:
        super().__init__()
        self._hidden_dim = hidden_dim
        self._out_hidden_size = out_hidden_size
        self._spatial_merge_size = spatial_merge_size
        self._deepstack_visual_indexes = list(deepstack_visual_indexes or [])
        self._deepstack_merger_index = {
            layer_idx: idx for idx, layer_idx in enumerate(self._deepstack_visual_indexes)
        }

        self.merger = Qwen3VLVisionPatchMerger(
            hidden_size=self._hidden_dim,
            out_hidden_size=self._out_hidden_size,
            spatial_merge_size=self._spatial_merge_size,
            use_postshuffle_norm=False,
        )
        self.deepstack_merger_list = nn.ModuleList(
            [
                Qwen3VLVisionPatchMerger(
                    hidden_size=self._hidden_dim,
                    out_hidden_size=self._out_hidden_size,
                    spatial_merge_size=self._spatial_merge_size,
                    use_postshuffle_norm=True,
                )
                for _ in range(len(self._deepstack_visual_indexes))
            ]
        )

    @property
    def hidden_dim(self) -> int:
        return self._hidden_dim

    @property
    def out_hidden_size(self) -> int:
        return self._out_hidden_size

    @property
    def spatial_merge_size(self) -> int:
        return self._spatial_merge_size

    @property
    def deepstack_visual_indexes(self) -> list[int]:
        return list(self._deepstack_visual_indexes)

    @classmethod
    def from_qwen3vl_vision_encoder(
        cls,
        vision_encoder: Qwen3VLVisionEncoder,
    ) -> "Qwen3VLVisionTokenMerger":
        merger = cls(
            hidden_dim=vision_encoder.hidden_dim,
            out_hidden_size=vision_encoder.out_hidden_size,
            spatial_merge_size=vision_encoder.spatial_merge_size,
            deepstack_visual_indexes=vision_encoder.deepstack_visual_indexes,
        )
        merger.merger.load_state_dict(vision_encoder.merger.state_dict())
        merger.deepstack_merger_list.load_state_dict(
            vision_encoder.deepstack_merger_list.state_dict()
        )
        return merger

    def _reorder_tokens_for_merge(self, tokens: torch.Tensor) -> torch.Tensor:
        B, num_tokens, hidden_dim = tokens.shape
        grid_size = int(math.isqrt(num_tokens))
        if grid_size * grid_size != num_tokens:
            raise ValueError(f"Expected square token grid, got num_tokens={num_tokens}.")
        merge_size = self._spatial_merge_size
        if grid_size % merge_size != 0:
            raise ValueError(
                f"Token grid size {grid_size} not divisible by merge size {merge_size}."
            )
        if hidden_dim != self._hidden_dim:
            raise ValueError(
                f"Token hidden_dim {hidden_dim} does not match merger hidden_dim {self._hidden_dim}."
            )

        tokens = tokens.view(B, grid_size, grid_size, hidden_dim)
        tokens = tokens.view(
            B,
            grid_size // merge_size,
            merge_size,
            grid_size // merge_size,
            merge_size,
            hidden_dim,
        )
        tokens = tokens.permute(0, 1, 3, 2, 4, 5).contiguous()
        return tokens.view(B, num_tokens, hidden_dim)

    def _apply_merger(
        self,
        tokens: torch.Tensor,
        merger: Qwen3VLVisionPatchMerger,
    ) -> torch.Tensor:
        tokens = self._reorder_tokens_for_merge(tokens)
        if not merger.use_postshuffle_norm:
            tokens = merger.norm(tokens)
        B, num_tokens, hidden_dim = tokens.shape
        num_groups = num_tokens // (self._spatial_merge_size**2)
        tokens = tokens.reshape(B, num_groups, merger.hidden_size)
        if merger.use_postshuffle_norm:
            tokens = merger.norm(tokens)
        tokens = merger.linear_fc2(merger.act_fn(merger.linear_fc1(tokens)))
        return tokens

    def merge_tokens(
        self,
        tokens: torch.Tensor,
        *,
        layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        if layer_idx is None:
            return self._apply_merger(tokens, self.merger)
        if layer_idx not in self._deepstack_merger_index:
            raise ValueError(f"Layer {layer_idx} not in deepstack_visual_indexes.")
        merger_idx = self._deepstack_merger_index[layer_idx]
        merger = self.deepstack_merger_list[merger_idx]
        return self._apply_merger(tokens, merger)

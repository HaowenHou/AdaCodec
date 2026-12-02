"""
Qwen3-VL Vision Encoder Implementation.

This is a local implementation of Qwen3-VL's vision encoder (ViT backbone + patch merger).

Notes for this repository:
1. The forward path returns patch tokens without applying 2x2 spatial merge.
2. The 2x2 merger is still implemented and exposed via `merge_tokens(...)`
   (including deepstack-specific mergers).
3. Intermediate layer outputs are supported for DeepStack-style features.
4. Temporal merge (temporal_patch_size=2) is handled by duplicating input frames.
5. Unlike the official `transformers` processor, patch tokens stay in row-major order
   inside the encoder. We only reorder once right before the merger so that merger
   outputs remain numerically aligned with Qwen3-VL.
"""

import importlib.util
import math
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from .flash_attention_2 import flash_attention_2, flash_attention_2_varlen


MaskedAttentionImplementation = Literal[
    "auto", "flash_attention_2", "eager", "flex_attention"
]


def _flex_attention_available() -> bool:
    return importlib.util.find_spec("torch.nn.attention.flex_attention") is not None


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to query and key tensors."""
    if cos.device != q.device:
        cos = cos.to(device=q.device)
    if sin.device != q.device:
        sin = sin.to(device=q.device)
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    q_embed = q_embed.to(orig_q_dtype)
    k_embed = k_embed.to(orig_k_dtype)
    return q_embed, k_embed


class Qwen3VLVisionRotaryEmbedding(nn.Module):
    """Rotary positional embeddings for vision transformer."""

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(seq, self.inv_freq)
        return freqs


class Qwen3VLVisionPatchEmbed(nn.Module):
    """
    Patch embedding for Qwen3-VL.
    
    Uses Conv3d to handle temporal dimension (2 frames merged into patches).
    """

    def __init__(
        self, 
        patch_size: int = 16, 
        temporal_patch_size: int = 2,
        in_channels: int = 3, 
        embed_dim: int = 1152
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(
            self.in_channels, 
            self.embed_dim, 
            kernel_size=kernel_size, 
            stride=kernel_size, 
            bias=True
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, C, T, H, W) where T=temporal_patch_size
        
        Returns:
            Patch embeddings: (B, num_patches, embed_dim)
        """
        target_dtype = self.proj.weight.dtype
        B, C, T, H, W = hidden_states.shape
        
        # Apply Conv3d projection
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype))
        # hidden_states: (B, embed_dim, T', H', W') where T'=1, H'=H//patch_size, W'=W//patch_size
        
        # Flatten to (B, num_patches, embed_dim)
        hidden_states = hidden_states.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        
        return hidden_states


class Qwen3VLVisionMLP(nn.Module):
    """MLP block for vision transformer."""

    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str = "gelu"):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        
        # Use GELU activation (gelu_pytorch_tanh variant)
        if hidden_act == "gelu_pytorch_tanh":
            self.act_fn = nn.GELU(approximate='tanh')
        else:
            self.act_fn = nn.GELU()

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen3VLVisionPatchMerger(nn.Module):
    """Patch merger for Qwen3-VL spatial merge."""

    def __init__(
        self,
        hidden_size: int,
        out_hidden_size: int,
        spatial_merge_size: int,
        use_postshuffle_norm: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size * (spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        norm_dim = self.hidden_size if use_postshuffle_norm else hidden_size
        self.norm = nn.LayerNorm(norm_dim, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, out_hidden_size)

class Qwen3VLVisionAttention(nn.Module):
    """Self-attention block for vision transformer."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,
        attn_implementation: str = "flash_attention_2",
        masked_attn_implementation: MaskedAttentionImplementation = "eager",
    ) -> None:
        super().__init__()
        self.dim = hidden_size
        self.num_heads = num_heads
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = dropout
        self.attn_implementation = attn_implementation
        if masked_attn_implementation not in (
            "auto",
            "flash_attention_2",
            "eager",
            "flex_attention",
        ):
            raise ValueError(
                f"Unsupported masked_attn_implementation: {masked_attn_implementation}"
            )
        self.masked_attn_implementation = masked_attn_implementation
        self._flex_block_mask_cache: dict[
            tuple[int, int, str, str, Optional[int]], object
        ] = {}

    def _resolve_masked_attn_implementation(
        self,
        *,
        device: torch.device,
        dropout_p: float,
    ) -> Literal["flash_attention_2", "eager", "flex_attention"]:
        if self.masked_attn_implementation == "auto":
            return "eager"

        if self.masked_attn_implementation == "flex_attention":
            if dropout_p != 0.0:
                raise ValueError(
                    "masked_attn_implementation=flex_attention does not support dropout_p > 0."
                )
            if device.type != "cuda":
                raise ValueError(
                    "masked_attn_implementation=flex_attention requires CUDA tensors."
                )
            if not _flex_attention_available():
                raise ValueError(
                    "masked_attn_implementation=flex_attention requires torch FlexAttention."
                )

        return self.masked_attn_implementation

    def _get_flex_block_mask(
        self,
        *,
        seq_len: int,
        split_index: int,
        block: str,
        device: torch.device,
    ):
        from torch.nn.attention.flex_attention import create_block_mask

        cache_key = (seq_len, split_index, block, device.type, device.index)
        block_mask = self._flex_block_mask_cache.get(cache_key)
        if block_mask is not None:
            return block_mask

        if block == "prefix_cannot_see_suffix":

            def mask_mod(batch_idx, head_idx, q_idx, kv_idx):
                del batch_idx, head_idx
                return (q_idx >= split_index) | (kv_idx < split_index)

        else:

            def mask_mod(batch_idx, head_idx, q_idx, kv_idx):
                del batch_idx, head_idx
                return (q_idx < split_index) | (kv_idx >= split_index)

        block_mask = create_block_mask(
            mask_mod,
            B=None,
            H=None,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device=device,
            BLOCK_SIZE=128,
            _compile=False,
        )
        self._flex_block_mask_cache[cache_key] = block_mask
        return block_mask

    def _flex_attention_block_mask(
        self,
        *,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        split_index: int,
        block: str,
    ) -> torch.Tensor:
        from torch.nn.attention.flex_attention import flex_attention

        block_mask = self._get_flex_block_mask(
            seq_len=query_states.shape[2],
            split_index=split_index,
            block=block,
            device=query_states.device,
        )
        return flex_attention(
            query_states,
            key_states,
            value_states,
            block_mask=block_mask,
            scale=self.scaling,
        )

    def _flash_attention_block_mask(
        self,
        *,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        split_index: int,
        block: str,
        dropout_p: float,
    ) -> torch.Tensor:
        q_prefix, q_suffix = query_states[:, :split_index], query_states[:, split_index:]
        k_prefix, k_suffix = key_states[:, :split_index], key_states[:, split_index:]
        v_prefix, v_suffix = value_states[:, :split_index], value_states[:, split_index:]
        if block == "prefix_cannot_see_suffix":
            prefix_out = flash_attention_2(
                query=q_prefix,
                key=k_prefix,
                value=v_prefix,
                dropout_p=dropout_p,
                softmax_scale=self.scaling,
                causal=False,
            )
            suffix_out = flash_attention_2(
                query=q_suffix,
                key=key_states,
                value=value_states,
                dropout_p=dropout_p,
                softmax_scale=self.scaling,
                causal=False,
            )
        else:
            prefix_out = flash_attention_2(
                query=q_prefix,
                key=key_states,
                value=value_states,
                dropout_p=dropout_p,
                softmax_scale=self.scaling,
                causal=False,
            )
            suffix_out = flash_attention_2(
                query=q_suffix,
                key=k_suffix,
                value=v_suffix,
                dropout_p=dropout_p,
                softmax_scale=self.scaling,
                causal=False,
            )
        return torch.cat([prefix_out, suffix_out], dim=1)

    def _eager_attention_block_mask(
        self,
        *,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        split_index: int,
        block: str,
        dropout_p: float,
    ) -> torch.Tensor:
        q_prefix, q_suffix = query_states[:, :, :split_index], query_states[:, :, split_index:]
        k_prefix, k_suffix = key_states[:, :, :split_index], key_states[:, :, split_index:]
        v_prefix, v_suffix = value_states[:, :, :split_index], value_states[:, :, split_index:]
        if block == "prefix_cannot_see_suffix":
            prefix_out = F.scaled_dot_product_attention(
                q_prefix,
                k_prefix,
                v_prefix,
                attn_mask=None,
                dropout_p=dropout_p,
                is_causal=False,
            )
            suffix_out = F.scaled_dot_product_attention(
                q_suffix,
                key_states,
                value_states,
                attn_mask=None,
                dropout_p=dropout_p,
                is_causal=False,
            )
        else:
            prefix_out = F.scaled_dot_product_attention(
                q_prefix,
                key_states,
                value_states,
                attn_mask=None,
                dropout_p=dropout_p,
                is_causal=False,
            )
            suffix_out = F.scaled_dot_product_attention(
                q_suffix,
                k_suffix,
                v_suffix,
                attn_mask=None,
                dropout_p=dropout_p,
                is_causal=False,
            )
        return torch.cat([prefix_out, suffix_out], dim=2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        *,
        num_patches: int,
        masked_attn_split_index: Optional[int] = None,
        masked_attn_block: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B*num_patches, hidden_dim)
            position_embeddings: (cos, sin) tensors for rotary embeddings
            num_patches: Number of patch tokens per image (H//patch_size * W//patch_size).
        
        Returns:
            Attention output: (B*num_patches, hidden_dim)
        """
        if not isinstance(num_patches, int) or num_patches <= 0:
            raise ValueError(f"Invalid num_patches={num_patches}.")
        if (masked_attn_split_index is None) ^ (masked_attn_block is None):
            raise ValueError(
                "masked_attn_split_index/masked_attn_block must be both set or both None."
            )
        if masked_attn_block is not None and masked_attn_block not in (
            "prefix_cannot_see_suffix",
            "suffix_cannot_see_prefix",
        ):
            raise ValueError(f"Unsupported masked_attn_block: {masked_attn_block}")

        seq_length = hidden_states.shape[0]
        if seq_length % num_patches != 0:
            raise ValueError(
                f"hidden_states length must be divisible by num_patches: seq_length={seq_length} num_patches={num_patches}"
            )
        batch_size = seq_length // num_patches

        # Reshape to (B, N, D) to avoid cross-image attention over a flattened (B*N) sequence.
        hidden_states = hidden_states.reshape(batch_size, num_patches, self.dim)

        # QKV projection: (B, N, 3*D) -> (B, N, 3, H, Hd)
        qkv = self.qkv(hidden_states)
        qkv = qkv.reshape(batch_size, num_patches, 3, self.num_heads, self.head_dim)
        query_states, key_states, value_states = qkv.unbind(dim=2)  # (B, N, H, Hd)

        # Apply rotary positional embeddings (cos/sin are provided per token, already expanded across batch).
        if position_embeddings is not None:
            cos, sin = position_embeddings
            cos = cos.reshape(batch_size, num_patches, -1)
            sin = sin.reshape(batch_size, num_patches, -1)
            query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        # SDPA expects (B, H, N, Hd)
        query_states = query_states.permute(0, 2, 1, 3).contiguous()
        key_states = key_states.permute(0, 2, 1, 3).contiguous()
        value_states = value_states.permute(0, 2, 1, 3).contiguous()

        if masked_attn_split_index is not None:
            if masked_attn_split_index < 0 or masked_attn_split_index > num_patches:
                raise ValueError(
                    f"Invalid masked_attn_split_index={masked_attn_split_index} for num_patches={num_patches}."
                )

        dropout_p = self.attention_dropout if self.training else 0.0
        resolved_masked_attn_implementation = None
        if masked_attn_split_index is not None:
            resolved_masked_attn_implementation = self._resolve_masked_attn_implementation(
                device=query_states.device,
                dropout_p=dropout_p,
            )

        if masked_attn_split_index is not None:
            if resolved_masked_attn_implementation == "flex_attention":
                attn_output = self._flex_attention_block_mask(
                    query_states=query_states,
                    key_states=key_states,
                    value_states=value_states,
                    split_index=masked_attn_split_index,
                    block=masked_attn_block,
                )
            elif resolved_masked_attn_implementation == "flash_attention_2":
                q = query_states.permute(0, 2, 1, 3).contiguous()
                k = key_states.permute(0, 2, 1, 3).contiguous()
                v = value_states.permute(0, 2, 1, 3).contiguous()
                attn_output = self._flash_attention_block_mask(
                    query_states=q,
                    key_states=k,
                    value_states=v,
                    split_index=masked_attn_split_index,
                    block=masked_attn_block,
                    dropout_p=dropout_p,
                )
                attn_output = attn_output.permute(0, 2, 1, 3).contiguous()
            elif resolved_masked_attn_implementation == "eager":
                attn_output = self._eager_attention_block_mask(
                    query_states=query_states,
                    key_states=key_states,
                    value_states=value_states,
                    split_index=masked_attn_split_index,
                    block=masked_attn_block,
                    dropout_p=dropout_p,
                )
            else:
                raise ValueError(
                    "Unsupported resolved masked_attn_implementation: "
                    f"{resolved_masked_attn_implementation}"
                )
        elif self.attn_implementation == "flash_attention_2":
            q = query_states.permute(0, 2, 1, 3).contiguous()
            k = key_states.permute(0, 2, 1, 3).contiguous()
            v = value_states.permute(0, 2, 1, 3).contiguous()
            cu_seqlens = torch.arange(
                0,
                (batch_size + 1) * num_patches,
                step=num_patches,
                device=q.device,
                dtype=torch.int32,
            )
            q_flat = q.reshape(batch_size * num_patches, self.num_heads, self.head_dim)
            k_flat = k.reshape(batch_size * num_patches, self.num_heads, self.head_dim)
            v_flat = v.reshape(batch_size * num_patches, self.num_heads, self.head_dim)
            out_flat = flash_attention_2_varlen(
                query=q_flat,
                key=k_flat,
                value=v_flat,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=num_patches,
                max_seqlen_k=num_patches,
                dropout_p=dropout_p,
                softmax_scale=self.scaling,
                causal=False,
            )
            attn_output = out_flat.reshape(batch_size, num_patches, self.num_heads, self.head_dim)
            attn_output = attn_output.permute(0, 2, 1, 3).contiguous()
        elif self.attn_implementation == "eager":
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=None,
                dropout_p=dropout_p,
                is_causal=False,
            )
        else:
            raise ValueError(f"Unsupported attn_implementation: {self.attn_implementation}")

        # Back to (B*N, D)
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous()
        attn_output = attn_output.reshape(seq_length, self.dim)
        return self.proj(attn_output)


class Qwen3VLVisionBlock(nn.Module):
    """Vision Transformer block with pre-norm."""

    def __init__(
        self, 
        hidden_size: int, 
        num_heads: int, 
        intermediate_size: int,
        dropout: float = 0.0,
        hidden_act: str = "gelu_pytorch_tanh",
        attn_implementation: str = "flash_attention_2",
        masked_attn_implementation: MaskedAttentionImplementation = "eager",
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(
            hidden_size,
            num_heads,
            dropout,
            attn_implementation=attn_implementation,
            masked_attn_implementation=masked_attn_implementation,
        )
        self.mlp = Qwen3VLVisionMLP(hidden_size, intermediate_size, hidden_act)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        *,
        num_patches: int,
        masked_attn_split_index: Optional[int] = None,
        masked_attn_block: Optional[str] = None,
    ) -> torch.Tensor:
        # Self-attention with residual
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            position_embeddings=position_embeddings,
            num_patches=num_patches,
            masked_attn_split_index=masked_attn_split_index,
            masked_attn_block=masked_attn_block,
        )
        # MLP with residual
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Qwen3VLVisionTransformer(nn.Module):
    """
    Simplified Qwen3-VL Vision Transformer.
    
    Differences from full Qwen3-VL:
    1. No DeepStack features
    2. No spatial merge (keeps all patch tokens)
    3. Temporal merge handled by input preprocessing
    """

    def __init__(
        self,
        image_size: int = 512,
        patch_size: int = 16,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        hidden_size: int = 1152,
        intermediate_size: int = 4304,
        num_layers: int = 27,
        num_heads: int = 16,
        num_position_embeddings: int = 2304,
        dropout: float = 0.0,
        hidden_act: str = "gelu_pytorch_tanh",
        attn_implementation: str = "flash_attention_2",
        masked_attn_implementation: MaskedAttentionImplementation = "eager",
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.hidden_size = hidden_size
        self.attn_implementation = attn_implementation
        
        # Patch embedding
        self.patch_embed = Qwen3VLVisionPatchEmbed(
            patch_size=patch_size,
            temporal_patch_size=temporal_patch_size,
            in_channels=in_channels,
            embed_dim=hidden_size,
        )
        
        # Positional embedding (learned)
        self.pos_embed = nn.Embedding(num_position_embeddings, hidden_size)
        self.num_grid_per_side = int(num_position_embeddings**0.5)
        
        # Rotary positional embedding
        head_dim = hidden_size // num_heads
        self.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(head_dim // 2)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            Qwen3VLVisionBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                intermediate_size=intermediate_size,
                dropout=dropout,
                hidden_act=hidden_act,
                attn_implementation=attn_implementation,
                masked_attn_implementation=masked_attn_implementation,
            )
            for _ in range(num_layers)
        ])
        
        # Final LayerNorm (will be initialized from merger.norm in pretrained model)
        self.norm = nn.LayerNorm(hidden_size, eps=1e-6)
        
        logger.info(
            f"Initialized Qwen3-VL Vision Transformer: "
            f"image_size={image_size}, patch_size={patch_size}, "
            f"hidden_size={hidden_size}, num_layers={num_layers}, "
            f"num_patches={self.num_patches}"
        )

    def interpolate_pos_embed(self, grid_h: int, grid_w: int) -> torch.Tensor:
        """
        Interpolate positional embeddings for arbitrary grid sizes.

        This follows the official Qwen3-VL bilinear interpolation weights, but keeps
        row-major token order instead of the processor-side merge order used in
        `transformers`.
        
        Args:
            grid_h: Height of the grid (in patches)
            grid_w: Width of the grid (in patches)
        
        Returns:
            Interpolated positional embeddings: (grid_h*grid_w, hidden_size)
        """
        h_idxs = torch.linspace(0, self.num_grid_per_side - 1, grid_h)
        w_idxs = torch.linspace(0, self.num_grid_per_side - 1, grid_w)
        
        h_idxs_floor = h_idxs.int()
        w_idxs_floor = w_idxs.int()
        h_idxs_ceil = (h_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
        w_idxs_ceil = (w_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
        
        dh = h_idxs - h_idxs_floor
        dw = w_idxs - w_idxs_floor
        
        base_h = h_idxs_floor * self.num_grid_per_side
        base_h_ceil = h_idxs_ceil * self.num_grid_per_side
        
        indices = [
            (base_h[None].T + w_idxs_floor[None]).flatten(),
            (base_h[None].T + w_idxs_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
        ]
        
        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]
        
        # Stack tensors (indices and weights are already tensors from operations above)
        idx_tensor = torch.stack([idx.to(dtype=torch.long, device=self.pos_embed.weight.device) for idx in indices])
        weight_tensor = torch.stack([w.to(dtype=self.pos_embed.weight.dtype, device=self.pos_embed.weight.device) for w in weights])
        
        pos_embeds = self.pos_embed(idx_tensor) * weight_tensor[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
        
        return patch_pos_embeds

    def get_rotary_pos_emb(self, grid_h: int, grid_w: int) -> torch.Tensor:
        """
        Generate rotary positional embeddings for the grid.
        
        Args:
            grid_h: Height of the grid (in patches)
            grid_w: Width of the grid (in patches)
        
        Returns:
            Rotary embeddings: (grid_h*grid_w, hidden_size)
        """
        max_hw = max(grid_h, grid_w)
        device = self.pos_embed.weight.device
        freq_table = self.rotary_pos_emb(max_hw)  # (max_hw, dim // 2)
        if freq_table.device != device:
            freq_table = freq_table.to(device=device)
        
        # Generate row-major 2D grid positions. Official Qwen3-VL builds the same
        # coordinates after its processor-side merge-order reindex; here we keep the
        # encoder path strictly row-major and only reorder right before merger.
        row_idx = torch.arange(grid_h, device=device).unsqueeze(1).expand(grid_h, grid_w).flatten()
        col_idx = torch.arange(grid_w, device=device).unsqueeze(0).expand(grid_h, grid_w).flatten()
        
        # Lookup rotary embeddings
        row_embeds = freq_table[row_idx]  # (grid_h*grid_w, dim // 2)
        col_embeds = freq_table[col_idx]  # (grid_h*grid_w, dim // 2)
        embeddings = torch.cat([row_embeds, col_embeds], dim=-1)  # (grid_h*grid_w, dim)
        
        return embeddings

    def forward(
        self,
        pixel_values: torch.Tensor,
        return_intermediate_layers: Optional[list[int]] = None,
        apply_final_norm: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """
        Forward pass of the vision transformer.
        
        Args:
            pixel_values: (B, C, T, H, W) where T=temporal_patch_size (usually 2)
            return_intermediate_layers: Optional list of layer indices to return
            apply_final_norm: Whether to apply the final LayerNorm
        
        Returns:
            Patch token embeddings: (B, num_patches, hidden_size)
            If return_intermediate_layers is provided, returns a tuple of:
              - final patch tokens
              - dict of {layer_idx: patch tokens} for requested layers
        """
        B, C, T, H, W = pixel_values.shape
        
        # Compute grid size
        grid_h = H // self.patch_size
        grid_w = W // self.patch_size
        num_patches = grid_h * grid_w

        intermediate_outputs = None
        layer_set = None
        if return_intermediate_layers:
            layer_set = set(return_intermediate_layers)
            invalid = [idx for idx in layer_set if idx < 0 or idx >= len(self.blocks)]
            if invalid:
                raise ValueError(f"Intermediate layer indices out of range: {invalid}")
            intermediate_outputs = {}

        if B == 0 or num_patches == 0:
            empty = pixel_values.new_empty(
                (B, num_patches, self.hidden_size), dtype=self.patch_embed.proj.weight.dtype
            )
            if intermediate_outputs is not None:
                for layer_idx in layer_set:
                    intermediate_outputs[layer_idx] = empty
                return empty, intermediate_outputs
            return empty
        
        # Patch embedding: (B, C, T, H, W) -> (B, num_patches, hidden_size)
        hidden_states = self.patch_embed(pixel_values)
        
        # Add positional embeddings
        pos_embeds = self.interpolate_pos_embed(grid_h, grid_w)  # (num_patches, hidden_size)
        hidden_states = hidden_states + pos_embeds.unsqueeze(0)  # Broadcast to (B, num_patches, hidden_size)
        
        # Flatten for transformer: (B, num_patches, hidden_size) -> (B*num_patches, hidden_size)
        hidden_states = hidden_states.reshape(B * num_patches, self.hidden_size)
        
        # Get rotary positional embeddings
        rotary_pos_emb = self.get_rotary_pos_emb(grid_h, grid_w)  # (num_patches, dim)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        # Expand for batch dimension: (num_patches, dim) -> (B*num_patches, dim)
        emb = emb.unsqueeze(0).expand(B, -1, -1).reshape(B * num_patches, -1)
        position_embeddings = (emb.cos(), emb.sin())
        
        # Apply transformer blocks
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(hidden_states, position_embeddings=position_embeddings, num_patches=num_patches)
            if layer_set is not None and layer_num in layer_set:
                intermediate_outputs[layer_num] = hidden_states.reshape(
                    B, num_patches, self.hidden_size
                )
        
        # Apply final LayerNorm
        if apply_final_norm:
            hidden_states = self.norm(hidden_states)
        
        # Reshape to (B, num_patches, hidden_size)
        hidden_states = hidden_states.reshape(B, num_patches, self.hidden_size)
        
        if intermediate_outputs is not None:
            return hidden_states, intermediate_outputs
        return hidden_states

    def forward_patch_embeddings(
        self,
        patch_embeddings: torch.Tensor,
        *,
        grid_h: int,
        grid_w: int,
        return_intermediate_layers: Optional[list[int]] = None,
        apply_final_norm: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """
        Forward the vision transformer from patch embeddings (i.e., after patch_embed, before pos embed).

        This is used for architecture-equivalence testing and for modules that want to bypass patch_embed.

        Args:
            patch_embeddings: (B, num_patches, hidden_size), in row-major patch order.
            grid_h/grid_w: patch grid size (e.g., 32x32 for 512@p16).
        """
        if patch_embeddings.dim() != 3:
            raise ValueError("patch_embeddings must have shape (B, num_patches, hidden_size).")
        B, num_patches, hidden_size = patch_embeddings.shape
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"patch_embeddings hidden_size mismatch: {hidden_size} vs {self.hidden_size}"
            )
        if num_patches != grid_h * grid_w:
            raise ValueError(
                f"num_patches mismatch: {num_patches} vs grid_h*grid_w={grid_h*grid_w}"
            )

        intermediate_outputs = None
        layer_set = None
        if return_intermediate_layers:
            layer_set = set(return_intermediate_layers)
            invalid = [idx for idx in layer_set if idx < 0 or idx >= len(self.blocks)]
            if invalid:
                raise ValueError(f"Intermediate layer indices out of range: {invalid}")
            intermediate_outputs = {}

        if B == 0 or num_patches == 0:
            if intermediate_outputs is not None:
                for layer_idx in layer_set:
                    intermediate_outputs[layer_idx] = patch_embeddings
                return patch_embeddings, intermediate_outputs
            return patch_embeddings

        # Add positional embeddings (row-major order).
        pos_embeds = self.interpolate_pos_embed(grid_h, grid_w)  # (num_patches, hidden_size)
        hidden_states = patch_embeddings + pos_embeds.unsqueeze(0)

        # Flatten for transformer: (B, N, D) -> (B*N, D)
        hidden_states = hidden_states.reshape(B * num_patches, self.hidden_size)

        # Build rotary position embeddings (row-major order).
        rotary_pos_emb = self.get_rotary_pos_emb(grid_h, grid_w)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        emb = emb.unsqueeze(0).expand(B, -1, -1).reshape(B * num_patches, -1)
        position_embeddings = (emb.cos(), emb.sin())

        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(hidden_states, position_embeddings=position_embeddings, num_patches=num_patches)
            if layer_set is not None and layer_num in layer_set:
                intermediate_outputs[layer_num] = hidden_states.reshape(
                    B, num_patches, self.hidden_size
                )

        if apply_final_norm:
            hidden_states = self.norm(hidden_states)

        hidden_states = hidden_states.reshape(B, num_patches, self.hidden_size)
        if intermediate_outputs is not None:
            return hidden_states, intermediate_outputs
        return hidden_states

    def forward_tokens(
        self,
        tokens: torch.Tensor,
        *,
        grid_h: int,
        grid_w: int,
        num_patch_tokens: int,
        return_intermediate_layers: Optional[list[int]] = None,
        apply_final_norm: bool = True,
        masked_attn_split_index: Optional[int] = None,
        masked_attn_block: Optional[str] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """
        Forward the vision transformer from tokens (already added pos embeds for patch tokens).

        This supports optional extra tokens appended after patch tokens (e.g., append-based compression),
        together with a simple block-wise masked attention.

        Args:
            tokens: (B, total_tokens, hidden_size). Patch tokens must be the first num_patch_tokens.
            grid_h/grid_w: patch grid size.
            num_patch_tokens: number of patch tokens (=grid_h*grid_w).
            masked_attn_split_index/masked_attn_block: optional block-mask settings.

        Returns:
            Final tokens of shape (B, total_tokens, hidden_size). If return_intermediate_layers is set,
            also returns a dict of {layer_idx: tokens} at requested layers.
        """
        if tokens.dim() != 3:
            raise ValueError("tokens must have shape (B, total_tokens, hidden_size).")
        B, total_tokens, hidden_size = tokens.shape
        if hidden_size != self.hidden_size:
            raise ValueError(f"tokens hidden_size mismatch: {hidden_size} vs {self.hidden_size}")
        if num_patch_tokens != grid_h * grid_w:
            raise ValueError(
                f"num_patch_tokens mismatch: {num_patch_tokens} vs grid_h*grid_w={grid_h*grid_w}"
            )
        if total_tokens < num_patch_tokens:
            raise ValueError(
                f"total_tokens must be >= num_patch_tokens, got {total_tokens} < {num_patch_tokens}"
            )

        intermediate_outputs = None
        layer_set = None
        if return_intermediate_layers:
            layer_set = set(return_intermediate_layers)
            invalid = [idx for idx in layer_set if idx < 0 or idx >= len(self.blocks)]
            if invalid:
                raise ValueError(f"Intermediate layer indices out of range: {invalid}")
            intermediate_outputs = {}

        if B == 0 or total_tokens == 0:
            if intermediate_outputs is not None:
                for layer_idx in layer_set:
                    intermediate_outputs[layer_idx] = tokens
                return tokens, intermediate_outputs
            return tokens

        # Build rotary embeddings for patch tokens (row-major), and pad identity (0 -> cos=1/sin=0) for extra tokens.
        rotary_pos_emb = self.get_rotary_pos_emb(grid_h, grid_w)
        emb_patch = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)  # (num_patch_tokens, head_dim)
        emb_patch = emb_patch.unsqueeze(0).expand(B, -1, -1)  # (B, num_patch_tokens, head_dim)
        num_extra = total_tokens - num_patch_tokens
        if num_extra:
            emb_extra = tokens.new_zeros(B, num_extra, emb_patch.shape[-1])
            emb = torch.cat([emb_patch, emb_extra], dim=1)
        else:
            emb = emb_patch
        emb = emb.reshape(B * total_tokens, -1)
        position_embeddings = (emb.cos(), emb.sin())

        hidden_states = tokens.reshape(B * total_tokens, self.hidden_size)

        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                position_embeddings=position_embeddings,
                num_patches=total_tokens,
                masked_attn_split_index=masked_attn_split_index,
                masked_attn_block=masked_attn_block,
            )
            if layer_set is not None and layer_num in layer_set:
                intermediate_outputs[layer_num] = hidden_states.reshape(
                    B, total_tokens, self.hidden_size
                )

        if apply_final_norm:
            hidden_states = self.norm(hidden_states)

        hidden_states = hidden_states.reshape(B, total_tokens, self.hidden_size)
        if intermediate_outputs is not None:
            return hidden_states, intermediate_outputs
        return hidden_states


class Qwen3VLVisionEncoder(nn.Module):
    """
    Wrapper for Qwen3-VL Vision Encoder for the AdaCodec model.
    
    This encoder:
    1. Takes single frames but duplicates them to simulate temporal merge
    2. Returns patch tokens without spatial merging
    3. Can be frozen for training
    """

    def __init__(
        self,
        model_path: str,
        image_size: int = 512,
        patch_size: int = 16,
        attn_implementation: str = "flash_attention_2",
        freeze: bool = True,
        in_channels: int = 3,
        freeze_merger: bool = True,
    ):
        super().__init__()
        self.model_path = model_path
        self.image_size = image_size
        self._patch_size = patch_size
        self._num_patches = (image_size // patch_size) ** 2
        self._freeze_merger = freeze_merger
        
        # Load config from model path
        import json
        import os
        config_path = os.path.join(model_path, "config.json")
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        vision_config = config["vision_config"]

        # Initialize the vision transformer
        self.model = Qwen3VLVisionTransformer(
            image_size=image_size,
            patch_size=vision_config["patch_size"],
            temporal_patch_size=vision_config.get("temporal_patch_size", 2),
            in_channels=in_channels,
            hidden_size=vision_config["hidden_size"],
            intermediate_size=vision_config["intermediate_size"],
            num_layers=vision_config["depth"],
            num_heads=vision_config["num_heads"],
            num_position_embeddings=vision_config["num_position_embeddings"],
            dropout=0.0,
            hidden_act=vision_config.get("hidden_act", "gelu_pytorch_tanh"),
            attn_implementation=attn_implementation,
        )

        self._hidden_dim = vision_config["hidden_size"]
        self._spatial_merge_size = vision_config.get("spatial_merge_size", 2)
        self._out_hidden_size = vision_config.get("out_hidden_size", self._hidden_dim)
        self._deepstack_visual_indexes = vision_config.get("deepstack_visual_indexes", [])
        self._deepstack_merger_index = {
            layer_idx: idx for idx, layer_idx in enumerate(self._deepstack_visual_indexes)
        }

        # Patch mergers for spatial merge alignment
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

        # Load pretrained weights
        self._load_pretrained_weights(model_path)

        # Freeze if requested
        if freeze:
            self.freeze()
        else:
            self._apply_merger_freeze()
        
        logger.info(
            f"Loaded Qwen3-VL vision encoder from {model_path}, "
            f"hidden_dim={self._hidden_dim}, num_patches={self._num_patches}"
        )

    def _load_pretrained_weights(self, model_path: str):
        """Load pretrained weights from safetensors."""
        from safetensors.torch import load_file
        import os
        import json
        
        # Load index file
        index_path = os.path.join(model_path, "model.safetensors.index.json")
        with open(index_path, 'r') as f:
            index = json.load(f)
        
        weight_map = index["weight_map"]
        
        # Collect vision model weights
        vision_weights = {}
        shard_files = set()
        
        for param_name, shard_file in weight_map.items():
            if param_name.startswith("model.visual."):
                # Remove "model.visual." prefix to match our model structure
                local_name = param_name.replace("model.visual.", "")
                vision_weights[local_name] = shard_file
                shard_files.add(shard_file)
        
        # Load weights from shards
        loaded_weights = {}
        for shard_file in shard_files:
            shard_path = os.path.join(model_path, shard_file)
            shard_weights = load_file(shard_path)
            for param_name in vision_weights:
                full_name = f"model.visual.{param_name}"
                if full_name in shard_weights:
                    loaded_weights[param_name] = shard_weights[full_name]
        
        # Load weights into model
        model_state_dict = self.model.state_dict()
        matched_weights = {}
        
        for name, param in model_state_dict.items():
            # Map model parameter names to checkpoint names
            checkpoint_name = name
            
            # Special case: final norm should be loaded from merger.norm
            if name == "norm.weight":
                checkpoint_name = "merger.norm.weight"
            elif name == "norm.bias":
                checkpoint_name = "merger.norm.bias"
            
            if checkpoint_name in loaded_weights:
                if param.shape == loaded_weights[checkpoint_name].shape:
                    matched_weights[name] = loaded_weights[checkpoint_name]
                    if name.startswith("norm."):
                        logger.info(f"Loaded {name} from {checkpoint_name}")
                else:
                    logger.warning(
                        f"Shape mismatch for {name} (from {checkpoint_name}): "
                        f"model={param.shape}, checkpoint={loaded_weights[checkpoint_name].shape}"
                    )
            else:
                if not name.startswith("norm."):  # Don't warn for norm if already handled
                    logger.warning(f"Parameter {name} not found in checkpoint")
        
        # Load matched weights
        self.model.load_state_dict(matched_weights, strict=False)
        logger.info(f"Loaded {len(matched_weights)} parameters from checkpoint")

        # Load patch merger weights
        self._load_merger_weights(loaded_weights)

    def _load_merger_weights(self, loaded_weights: dict[str, torch.Tensor]) -> None:
        def load_module(module: nn.Module, prefix: str) -> int:
            loaded = 0
            for name, param in module.state_dict().items():
                key = f"{prefix}.{name}"
                if key not in loaded_weights:
                    logger.warning(f"Parameter {key} not found in checkpoint")
                    continue
                tensor = loaded_weights[key]
                if param.shape != tensor.shape:
                    logger.warning(
                        f"Shape mismatch for {key}: model={param.shape}, checkpoint={tensor.shape}"
                    )
                    continue
                param.copy_(tensor)
                loaded += 1
            return loaded

        loaded = load_module(self.merger, "merger")
        logger.info(f"Loaded {loaded} merger parameters from checkpoint")

        if self.deepstack_merger_list:
            for idx, merger in enumerate(self.deepstack_merger_list):
                loaded = load_module(merger, f"deepstack_merger_list.{idx}")
                logger.info(f"Loaded {loaded} deepstack merger parameters for index {idx}")

    @property
    def hidden_dim(self) -> int:
        return self._hidden_dim

    @property
    def spatial_merge_size(self) -> int:
        return self._spatial_merge_size

    @property
    def out_hidden_size(self) -> int:
        return self._out_hidden_size

    @property
    def deepstack_visual_indexes(self) -> list[int]:
        return list(self._deepstack_visual_indexes)

    @property
    def patch_size(self) -> int:
        return self._patch_size

    @property
    def num_patches(self) -> int:
        return self._num_patches

    def freeze(self) -> None:
        """Freeze all encoder parameters."""
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        self._apply_merger_freeze()
        logger.info(f"Froze Qwen3-VL vision encoder")

    def _apply_merger_freeze(self) -> None:
        if self._freeze_merger:
            for param in self.merger.parameters():
                param.requires_grad = False
            for param in self.deepstack_merger_list.parameters():
                param.requires_grad = False
            self.merger.eval()
            self.deepstack_merger_list.eval()
        else:
            for param in self.merger.parameters():
                param.requires_grad = True
            for param in self.deepstack_merger_list.parameters():
                param.requires_grad = True

    def _reorder_tokens_for_merge(self, tokens: torch.Tensor) -> torch.Tensor:
        B, num_tokens, hidden_dim = tokens.shape
        grid_size = int(math.sqrt(num_tokens))
        if grid_size * grid_size != num_tokens:
            raise ValueError(
                f"Expected square token grid, got num_tokens={num_tokens}."
            )
        merge_size = self._spatial_merge_size
        if grid_size % merge_size != 0:
            raise ValueError(
                f"Token grid size {grid_size} not divisible by merge size {merge_size}."
            )
        if hidden_dim != self._hidden_dim:
            raise ValueError(
                f"Token hidden_dim {hidden_dim} does not match encoder hidden_dim {self._hidden_dim}."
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
        tokens = tokens.view(B, -1, hidden_dim)
        return tokens

    def _apply_merger(
        self,
        tokens: torch.Tensor,
        merger: Qwen3VLVisionPatchMerger,
        use_postshuffle_norm: bool,
    ) -> torch.Tensor:
        tokens = self._reorder_tokens_for_merge(tokens)
        if not use_postshuffle_norm:
            tokens = merger.norm(tokens)
        B, num_tokens, hidden_dim = tokens.shape
        tokens = tokens.reshape(B, -1, merger.hidden_size)
        if use_postshuffle_norm:
            tokens = merger.norm(tokens)
        tokens = merger.linear_fc2(merger.act_fn(merger.linear_fc1(tokens)))
        return tokens

    def merge_tokens(
        self,
        tokens: torch.Tensor,
        layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Apply Qwen3-VL spatial merger to tokens.

        Args:
            tokens: Patch tokens of shape (B, num_patches, hidden_dim)
            layer_idx: Optional deepstack layer index to select corresponding merger

        Returns:
            Merged tokens of shape (B, num_patches/4, out_hidden_size)
        """
        if layer_idx is None:
            return self._apply_merger(tokens, self.merger, use_postshuffle_norm=False)

        if layer_idx not in self._deepstack_merger_index:
            raise ValueError(f"Layer {layer_idx} not in deepstack_visual_indexes.")
        merger_idx = self._deepstack_merger_index[layer_idx]
        merger = self.deepstack_merger_list[merger_idx]
        return self._apply_merger(tokens, merger, use_postshuffle_norm=True)

    def forward(
        self,
        x: torch.Tensor,
        return_intermediate_layers: Optional[list[int]] = None,
        apply_final_norm: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """
        Extract patch token embeddings.
        
        Args:
            x: Input images of shape (B, C, H, W)
            return_intermediate_layers: Optional list of layer indices to return
            apply_final_norm: Whether to apply the final LayerNorm
        
        Returns:
            Patch tokens of shape (B, num_patches, hidden_dim)
            If return_intermediate_layers is provided, returns a tuple of:
              - final patch tokens
              - dict of {layer_idx: patch tokens} for requested layers
        """
        B, C, H, W = x.shape
        
        # Duplicate frames to simulate temporal merge (T=2)
        # Shape: (B, C, H, W) -> (B, C, 2, H, W)
        x = x.unsqueeze(2).repeat(1, 1, 2, 1, 1)
        
        # Forward through vision transformer
        outputs = self.model(
            x,
            return_intermediate_layers=return_intermediate_layers,
            apply_final_norm=apply_final_norm,
        )
        return outputs

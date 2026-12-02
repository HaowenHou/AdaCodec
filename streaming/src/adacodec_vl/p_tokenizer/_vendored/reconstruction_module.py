"""
Reconstruction Module (重建模块)

This module implements the Reconstruction Module, which reconstructs target frame
tokens from reference frame tokens and residual tokens.

The Reconstruction Module takes:
- Input: Reference frame encoder output + Residual Tokenizer output
- Output: Reconstructed target frame tokens

Two variants are supported:
- Cross-attention based: Reference tokens attend to residual tokens
- Self-attention based: Concatenated tokens undergo self-attention
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from loguru import logger

from .flash_attention_2 import (
    flash_attention_2_multihead_attention,
    flash_attention_2_multihead_self_attention_block_mask,
)


class CrossAttentionLayer(nn.Module):
    """
    Single cross-attention layer for the Reconstruction Module.

    Query: Reference frame tokens (self-attn, then cross-attn)
    Key/Value: Residual tokens (with time embedding)

    Architecture:
    - Multi-head self-attention
    - Multi-head cross-attention
    - Layer normalization (pre-norm or post-norm)
    - Feed-forward network
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attention_dropout: float = 0.0,
        attn_implementation: str = "flash_attention_2",
        pre_norm: bool = True,
    ):
        """
        Initialize cross-attention layer.

        Args:
            hidden_dim: Hidden dimension
            num_heads: Number of attention heads
            mlp_ratio: MLP hidden dimension ratio
            dropout: Dropout rate
            attention_dropout: Attention dropout rate
            pre_norm: Whether to use pre-normalization (recommended)
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.pre_norm = pre_norm
        self.attn_implementation = attn_implementation

        # Self-attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=attention_dropout,
            batch_first=True,
        )

        # Cross-attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=attention_dropout,
            batch_first=True,
        )

        # Layer norms
        self.norm1 = nn.LayerNorm(hidden_dim)  # self-attn
        self.norm2 = nn.LayerNorm(hidden_dim)  # cross-attn
        self.norm3 = nn.LayerNorm(hidden_dim)  # mlp
        self.norm_kv = nn.LayerNorm(hidden_dim)  # For key/value

        # Feed-forward network
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
            nn.Dropout(dropout),
        )

        # Dropout for residual connections
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through cross-attention layer.

        Args:
            query: Query tokens (reference frame) of shape (B, Q, D)
            key_value: Key/Value tokens (residual) of shape (B, KV, D)
            attn_mask: Optional attention mask
            key_padding_mask: Optional key padding mask

        Returns:
            Updated query tokens of shape (B, Q, D)
        """
        if self.attn_implementation not in ("flash_attention_2", "eager"):
            raise ValueError(f"Unsupported attn_implementation: {self.attn_implementation}")

        if self.attn_implementation == "flash_attention_2" and attn_mask is not None:
            raise ValueError("flash_attention_2 path does not support attn_mask in CrossAttentionLayer.")

        if self.pre_norm:
            # Pre-norm: normalize before attention
            q_norm = self.norm1(query)
            if self.attn_implementation == "flash_attention_2":
                self_attn_out = flash_attention_2_multihead_attention(
                    self.self_attn,
                    query=q_norm,
                    key=q_norm,
                    value=q_norm,
                    key_padding_mask=None,
                )
            else:
                self_attn_out, _ = self.self_attn(
                    query=q_norm,
                    key=q_norm,
                    value=q_norm,
                )
            query = query + self.dropout(self_attn_out)

            # Cross-attention (skip if K/V tokens are empty)
            if key_value is not None and key_value.size(1) > 0:
                q_norm = self.norm2(query)
                kv_norm = self.norm_kv(key_value)
                if self.attn_implementation == "flash_attention_2":
                    attn_out = flash_attention_2_multihead_attention(
                        self.cross_attn,
                        query=q_norm,
                        key=kv_norm,
                        value=kv_norm,
                        key_padding_mask=key_padding_mask,
                    )
                else:
                    attn_out, _ = self.cross_attn(
                        query=q_norm,
                        key=kv_norm,
                        value=kv_norm,
                        attn_mask=attn_mask,
                        key_padding_mask=key_padding_mask,
                    )
                query = query + self.dropout(attn_out)

            # MLP
            query = query + self.mlp(self.norm3(query))
        else:
            # Post-norm: normalize after attention
            if self.attn_implementation == "flash_attention_2":
                self_attn_out = flash_attention_2_multihead_attention(
                    self.self_attn,
                    query=query,
                    key=query,
                    value=query,
                    key_padding_mask=None,
                )
            else:
                self_attn_out, _ = self.self_attn(
                    query=query,
                    key=query,
                    value=query,
                )
            query = self.norm1(query + self.dropout(self_attn_out))

            if key_value is not None and key_value.size(1) > 0:
                if self.attn_implementation == "flash_attention_2":
                    attn_out = flash_attention_2_multihead_attention(
                        self.cross_attn,
                        query=query,
                        key=key_value,
                        value=key_value,
                        key_padding_mask=key_padding_mask,
                    )
                else:
                    attn_out, _ = self.cross_attn(
                        query=query,
                        key=key_value,
                        value=key_value,
                        attn_mask=attn_mask,
                        key_padding_mask=key_padding_mask,
                    )
                query = self.norm2(query + self.dropout(attn_out))

            # MLP
            query = self.norm3(query + self.mlp(query))

        return query


class CrossAttentionReconstructionModule(nn.Module):
    """
    Cross-attention based Reconstruction Module (重建模块).

    This module reconstructs target frame tokens by:
    1. Self-attention on reference tokens
    2. Cross-attention with residual tokens

    Each layer applies self-attention on reference tokens, followed by
    cross-attention with residual tokens to predict target frame tokens.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        num_layers: int = 6,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attention_dropout: float = 0.0,
        attn_implementation: str = "flash_attention_2",
        pre_norm: bool = True,
    ):
        """
        Initialize cross-attention Reconstruction Module.

        Args:
            hidden_dim: Hidden dimension
            num_layers: Number of reconstruction layers
            num_heads: Number of attention heads
            mlp_ratio: MLP hidden dimension ratio
            dropout: Dropout rate
            attention_dropout: Attention dropout rate
            pre_norm: Whether to use pre-normalization
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.attn_implementation = attn_implementation

        # Stack of cross-attention layers
        self.layers = nn.ModuleList([
            CrossAttentionLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attention_dropout=attention_dropout,
                attn_implementation=attn_implementation,
                pre_norm=pre_norm,
            )
            for _ in range(num_layers)
        ])

        # Final layer norm (for pre-norm architecture)
        self.final_norm = nn.LayerNorm(hidden_dim) if pre_norm else nn.Identity()

        logger.info(
            f"CrossAttentionReconstructionModule initialized: "
            f"layers={num_layers}, heads={num_heads}, dim={hidden_dim}"
        )

    def forward(
        self,
        ref_tokens: torch.Tensor,
        residual_tokens: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through Reconstruction Module.

        Args:
            ref_tokens: Reference frame tokens of shape (B, P, D)
                where P = num_patches (p*p)
            residual_tokens: Residual tokens of shape (B, N*R, D)
                where N = number of residual frames, R = tokens per frame
            attn_mask: Optional attention mask
            key_padding_mask: Optional key padding mask

        Returns:
            Predicted target tokens of shape (B, P, D)
        """
        x = ref_tokens

        for layer in self.layers:
            x = layer(
                query=x,
                key_value=residual_tokens,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
            )

        x = self.final_norm(x)

        return x

    def extra_repr(self) -> str:
        return f"num_layers={self.num_layers}, hidden_dim={self.hidden_dim}"


class SelfAttentionLayer(nn.Module):
    """
    Single self-attention layer for the Reconstruction Module.

    Designed for concatenated [ref_tokens, residual_tokens] sequences.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attention_dropout: float = 0.0,
        attn_implementation: str = "flash_attention_2",
        pre_norm: bool = True,
        masked_attn_split_index: Optional[int] = None,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.pre_norm = pre_norm
        self.attn_implementation = attn_implementation
        self.masked_attn_split_index = masked_attn_split_index

        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=attention_dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
            nn.Dropout(dropout),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.attn_implementation not in ("flash_attention_2", "eager"):
            raise ValueError(f"Unsupported attn_implementation: {self.attn_implementation}")
        if self.attn_implementation == "flash_attention_2" and attn_mask is not None:
            if attn_mask.dtype != torch.bool:
                raise ValueError("attn_mask must be a bool tensor when provided.")
            if attn_mask.dim() != 2 or attn_mask.shape[0] != attn_mask.shape[1]:
                raise ValueError("attn_mask must have shape (S, S).")
            if self.masked_attn_split_index is None:
                raise ValueError(
                    "masked_attn_split_index is required for flash_attention_2 block-mask path."
                )

        if self.pre_norm:
            x_norm = self.norm1(x)
            if self.attn_implementation == "flash_attention_2":
                if attn_mask is None:
                    attn_out = flash_attention_2_multihead_attention(
                        self.self_attn,
                        query=x_norm,
                        key=x_norm,
                        value=x_norm,
                        key_padding_mask=key_padding_mask,
                    )
                else:
                    attn_out = flash_attention_2_multihead_self_attention_block_mask(
                        self.self_attn,
                        x=x_norm,
                        split_index=self.masked_attn_split_index,
                        block="suffix_cannot_see_prefix",
                        key_padding_mask=key_padding_mask,
                    )
            else:
                attn_out, _ = self.self_attn(
                    query=x_norm,
                    key=x_norm,
                    value=x_norm,
                    attn_mask=attn_mask,
                    key_padding_mask=key_padding_mask,
                )
            x = x + self.dropout(attn_out)
            x = x + self.mlp(self.norm2(x))
        else:
            if self.attn_implementation == "flash_attention_2":
                if attn_mask is None:
                    attn_out = flash_attention_2_multihead_attention(
                        self.self_attn,
                        query=x,
                        key=x,
                        value=x,
                        key_padding_mask=key_padding_mask,
                    )
                else:
                    attn_out = flash_attention_2_multihead_self_attention_block_mask(
                        self.self_attn,
                        x=x,
                        split_index=self.masked_attn_split_index,
                        block="suffix_cannot_see_prefix",
                        key_padding_mask=key_padding_mask,
                    )
            else:
                attn_out, _ = self.self_attn(
                    query=x,
                    key=x,
                    value=x,
                    attn_mask=attn_mask,
                    key_padding_mask=key_padding_mask,
                )
            x = self.norm1(x + self.dropout(attn_out))
            x = self.norm2(x + self.mlp(x))

        return x


class SelfAttentionReconstructionModule(nn.Module):
    """
    Self-attention based Reconstruction Module (重建模块).

    This module reconstructs target frame tokens by concatenating
    reference and residual tokens and applying self-attention.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        num_layers: int = 6,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attention_dropout: float = 0.0,
        attn_implementation: str = "flash_attention_2",
        pre_norm: bool = True,
        masked_attn_split_index: Optional[int] = None,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.attn_implementation = attn_implementation
        self.masked_attn_split_index = masked_attn_split_index

        self.layers = nn.ModuleList([
            SelfAttentionLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attention_dropout=attention_dropout,
                attn_implementation=attn_implementation,
                pre_norm=pre_norm,
                masked_attn_split_index=masked_attn_split_index,
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(hidden_dim) if pre_norm else nn.Identity()

        logger.info(
            f"SelfAttentionReconstructionModule initialized: "
            f"layers={num_layers}, heads={num_heads}, dim={hidden_dim}"
        )

    def forward(
        self,
        tokens: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        def _forward(x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(
                    x,
                    attn_mask=attn_mask,
                    key_padding_mask=key_padding_mask,
                )
            return self.final_norm(x)

        if (
            getattr(self, "gradient_checkpointing", False)
            and self.training
            and torch.is_grad_enabled()
            and tokens.requires_grad
        ):
            use_reentrant = bool(getattr(self, "gradient_checkpointing_use_reentrant", True))
            return checkpoint(_forward, tokens, use_reentrant=use_reentrant)

        return _forward(tokens)

    def extra_repr(self) -> str:
        return f"num_layers={self.num_layers}, hidden_dim={self.hidden_dim}"


# Backward compatibility aliases
CrossAttentionDecoder = CrossAttentionReconstructionModule
SelfAttentionEncoder = SelfAttentionReconstructionModule

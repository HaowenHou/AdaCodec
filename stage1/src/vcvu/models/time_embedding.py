"""Time embedding modules for temporal position encoding."""

from abc import ABC, abstractmethod
from typing import Optional, Literal
import math

import torch
import torch.nn as nn
from loguru import logger


class TimeEmbeddingBase(ABC, nn.Module):
    """Abstract base class for time embeddings."""

    def __init__(self, hidden_dim: int, max_seq_len: int = 32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        time_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply time embedding to input tokens.

        Args:
            x: Input tokens of shape (B, N, D)
            time_indices: Time position indices of shape (B, N) or (N,)

        Returns:
            Tokens with time embedding applied, shape (B, N, D)
        """
        pass


class LearnableTimeEmbedding(TimeEmbeddingBase):
    """
    Learnable time embedding.

    Uses learnable vectors for each temporal position.
    """

    def __init__(
        self,
        hidden_dim: int,
        max_seq_len: int = 32,
        init_std: float = 0.02,
    ):
        """
        Initialize learnable time embedding.

        Args:
            hidden_dim: Embedding dimension
            max_seq_len: Maximum sequence length
            init_std: Initialization standard deviation
        """
        super().__init__(hidden_dim, max_seq_len)

        self.embedding = nn.Embedding(max_seq_len, hidden_dim)
        nn.init.trunc_normal_(self.embedding.weight, std=init_std)

        logger.info(
            f"LearnableTimeEmbedding: max_len={max_seq_len}, dim={hidden_dim}"
        )

    def forward(
        self,
        x: torch.Tensor,
        time_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Apply learnable time embedding."""
        # Get time embeddings
        time_embed = self.embedding(time_indices)  # (B, N, D) or (N, D)

        # Expand if needed
        if time_embed.dim() == 2:
            time_embed = time_embed.unsqueeze(0).expand(x.shape[0], -1, -1)

        return x + time_embed


class SinusoidalTimeEmbedding(TimeEmbeddingBase):
    """
    Sinusoidal time embedding (fixed, not learnable).

    Uses sinusoidal functions similar to original Transformer positional encoding.
    """

    def __init__(
        self,
        hidden_dim: int,
        max_seq_len: int = 32,
        base: float = 10000.0,
    ):
        """
        Initialize sinusoidal time embedding.

        Args:
            hidden_dim: Embedding dimension
            max_seq_len: Maximum sequence length
            base: Base for frequency computation
        """
        super().__init__(hidden_dim, max_seq_len)

        # Pre-compute sinusoidal embeddings
        pe = self._create_sinusoidal_embedding(max_seq_len, hidden_dim, base)
        self.register_buffer("pe", pe)

        logger.info(
            f"SinusoidalTimeEmbedding: max_len={max_seq_len}, dim={hidden_dim}"
        )

    def _create_sinusoidal_embedding(
        self,
        max_len: int,
        dim: int,
        base: float,
    ) -> torch.Tensor:
        """Create sinusoidal position embedding."""
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2).float() * (-math.log(base) / dim)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        return pe

    def forward(
        self,
        x: torch.Tensor,
        time_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Apply sinusoidal time embedding."""
        # Index into pre-computed embeddings
        time_embed = self.pe[time_indices]  # (B, N, D) or (N, D)

        # Expand if needed
        if time_embed.dim() == 2:
            time_embed = time_embed.unsqueeze(0).expand(x.shape[0], -1, -1)

        return x + time_embed


class RoPETimeEmbedding(TimeEmbeddingBase):
    """
    Rotary Position Embedding (RoPE) for time.

    Applies rotation to embedding dimensions based on temporal position.
    This is multiplicative rather than additive.
    """

    def __init__(
        self,
        hidden_dim: int,
        max_seq_len: int = 32,
        base: float = 10000.0,
    ):
        """
        Initialize RoPE time embedding.

        Args:
            hidden_dim: Embedding dimension (must be even)
            max_seq_len: Maximum sequence length
            base: Base for frequency computation
        """
        super().__init__(hidden_dim, max_seq_len)

        assert hidden_dim % 2 == 0, "hidden_dim must be even for RoPE"

        # Pre-compute rotation frequencies
        inv_freq = 1.0 / (
            base ** (torch.arange(0, hidden_dim, 2).float() / hidden_dim)
        )
        self.register_buffer("inv_freq", inv_freq)

        # Pre-compute cos and sin for all positions
        t = torch.arange(max_seq_len, dtype=torch.float)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        cos = torch.cos(freqs)
        sin = torch.sin(freqs)
        self.register_buffer("cos_cached", cos)
        self.register_buffer("sin_cached", sin)

        logger.info(
            f"RoPETimeEmbedding: max_len={max_seq_len}, dim={hidden_dim}"
        )

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate half the hidden dims of the input."""
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        time_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Apply RoPE time embedding."""
        # Get cos and sin for the given positions
        cos = self.cos_cached[time_indices]  # (B, N, D//2) or (N, D//2)
        sin = self.sin_cached[time_indices]

        # Expand if needed
        if cos.dim() == 2:
            cos = cos.unsqueeze(0).expand(x.shape[0], -1, -1)
            sin = sin.unsqueeze(0).expand(x.shape[0], -1, -1)

        # Expand cos and sin to match x dimension
        cos = torch.cat([cos, cos], dim=-1)  # (B, N, D)
        sin = torch.cat([sin, sin], dim=-1)  # (B, N, D)

        # Apply rotation
        return x * cos + self._rotate_half(x) * sin


def get_time_embedding(
    embedding_type: Literal["learnable", "sinusoidal", "rope"],
    hidden_dim: int,
    max_seq_len: int = 32,
    **kwargs,
) -> TimeEmbeddingBase:
    """
    Factory function to create time embedding.

    Args:
        embedding_type: Type of embedding ("learnable", "sinusoidal", "rope")
        hidden_dim: Embedding dimension
        max_seq_len: Maximum sequence length
        **kwargs: Additional arguments for specific embedding types

    Returns:
        Time embedding module
    """
    if embedding_type == "learnable":
        return LearnableTimeEmbedding(hidden_dim, max_seq_len, **kwargs)
    elif embedding_type == "sinusoidal":
        return SinusoidalTimeEmbedding(hidden_dim, max_seq_len, **kwargs)
    elif embedding_type == "rope":
        return RoPETimeEmbedding(hidden_dim, max_seq_len, **kwargs)
    else:
        raise ValueError(f"Unknown time embedding type: {embedding_type}")


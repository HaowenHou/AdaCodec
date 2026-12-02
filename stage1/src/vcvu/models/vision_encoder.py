"""Frozen Vision Transformer encoders for reference and target frames."""

from abc import ABC, abstractmethod
from typing import Optional, Literal

import torch
import torch.nn as nn
from loguru import logger

from .qwen3vl_vision_encoder import Qwen3VLVisionEncoder


class VisionEncoderBase(ABC, nn.Module):
    """Abstract base class for vision encoders."""

    def __init__(self):
        super().__init__()
        self._hidden_dim: int = 0
        self._patch_size: int = 0
        self._num_patches: int = 0

    @property
    def hidden_dim(self) -> int:
        """Dimension of output token embeddings."""
        return self._hidden_dim

    @property
    def patch_size(self) -> int:
        """Patch size used by the encoder."""
        return self._patch_size

    @property
    def num_patches(self) -> int:
        """Number of patches (p*p) for given image size."""
        return self._num_patches

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract patch token embeddings.

        Args:
            x: Input images of shape (B, C, H, W)

        Returns:
            Patch tokens of shape (B, num_patches, hidden_dim)
        """
        pass

    @abstractmethod
    def freeze(self) -> None:
        """Freeze all encoder parameters."""
        pass


class FrozenViTEncoder(VisionEncoderBase):
    """
    Frozen Vision Transformer encoder.

    Supports loading from:
    - Hugging Face transformers (SigLIP)
    - OpenCLIP (CLIP models)
    - Qwen3-VL Vision Encoder (local implementation)

    Extracts patch tokens and optionally includes CLS token.
    """

    def __init__(
        self,
        model_name: str,
        model_type: Literal["siglip", "clip", "qwen3vl"] = "siglip",
        pretrained: Optional[str] = None,
        image_size: int = 512,
        patch_size: int = 16,
        attn_implementation: Literal["flash_attention_2", "eager"] = "flash_attention_2",
        freeze: bool = True,
        include_cls: bool = False,
        in_channels: int = 3,
        freeze_merger: bool = True,
    ):
        """
        Initialize the frozen ViT encoder.

        Args:
            model_name: Model identifier (e.g., "google/siglip-so400m-patch16-512" or path to Qwen3-VL)
            model_type: Type of model ("siglip", "clip", or "qwen3vl")
            pretrained: Pretrained weights identifier (for OpenCLIP)
            image_size: Input image size
            patch_size: Patch size
            attn_implementation: Attention implementation ("flash_attention_2" or "eager", qwen3vl only)
            freeze: Whether to freeze encoder weights
            include_cls: Whether to include CLS token in output
            in_channels: Number of input channels (3 for RGB, 5 for RGB+MV)
            freeze_merger: Whether to freeze Qwen3-VL merger modules
        """
        super().__init__()

        if attn_implementation not in ("flash_attention_2", "eager"):
            raise ValueError(f"Unsupported attn_implementation: {attn_implementation}")

        self.model_name = model_name
        self.model_type = model_type
        self.image_size = image_size
        self._patch_size = patch_size
        self.include_cls = include_cls
        self.in_channels = in_channels
        self.attn_implementation = attn_implementation

        # Calculate number of patches
        self._num_patches = (image_size // patch_size) ** 2

        # Load the model
        if model_type == "siglip":
            self._load_siglip(model_name)
        elif model_type == "clip":
            self._load_clip(model_name, pretrained)
        elif model_type == "qwen3vl":
            self._load_qwen3vl(
                model_name,
                freeze,
                in_channels,
                freeze_merger,
                attn_implementation=attn_implementation,
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # Freeze if requested (for siglip and clip)
        if freeze and model_type in ["siglip", "clip"]:
            self.freeze()

        logger.info(
            f"Loaded {model_type} encoder: {model_name}, "
            f"hidden_dim={self._hidden_dim}, num_patches={self._num_patches}"
        )

    def _load_siglip(self, model_name: str) -> None:
        """Load SigLIP model from transformers."""
        try:
            from transformers import SiglipVisionModel
        except ImportError:
            raise ImportError(
                "Please install transformers: pip install transformers"
            )

        self.model = SiglipVisionModel.from_pretrained(model_name)
        self._hidden_dim = self.model.config.hidden_size

    def _load_clip(self, model_name: str, pretrained: Optional[str]) -> None:
        """Load CLIP model from open_clip."""
        try:
            import open_clip
        except ImportError:
            raise ImportError("Please install open_clip: pip install open-clip-torch")

        model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = model.visual

        # Get hidden dimension from model
        if hasattr(self.model, "output_dim"):
            self._hidden_dim = self.model.output_dim
        elif hasattr(self.model, "transformer"):
            self._hidden_dim = self.model.transformer.width
        else:
            raise ValueError("Cannot determine hidden dimension for CLIP model")

    def _load_qwen3vl(
        self,
        model_path: str,
        freeze: bool,
        in_channels: int,
        freeze_merger: bool,
        *,
        attn_implementation: Literal["flash_attention_2", "eager"],
    ) -> None:
        """Load Qwen3-VL vision encoder from local implementation."""
        self.model = Qwen3VLVisionEncoder(
            model_path=model_path,
            image_size=self.image_size,
            patch_size=self._patch_size,
            attn_implementation=attn_implementation,
            freeze=freeze,
            in_channels=in_channels,
            freeze_merger=freeze_merger,
        )
        self._hidden_dim = self.model.hidden_dim

    def freeze(self) -> None:
        """Freeze all encoder parameters."""
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        logger.info(f"Froze {self.model_name} encoder")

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
            return_intermediate_layers: Optional list of layer indices to return (Qwen3-VL only)
            apply_final_norm: Whether to apply the final LayerNorm (Qwen3-VL only)

        Returns:
            Patch tokens of shape (B, num_patches, hidden_dim)
            or (B, num_patches + 1, hidden_dim) if include_cls=True
        """
        if self.model_type == "siglip":
            if return_intermediate_layers is not None or not apply_final_norm:
                raise ValueError("Intermediate layers or final norm control is only supported for qwen3vl.")
            return self._forward_siglip(x)
        elif self.model_type == "clip":
            if return_intermediate_layers is not None or not apply_final_norm:
                raise ValueError("Intermediate layers or final norm control is only supported for qwen3vl.")
            return self._forward_clip(x)
        else:
            return self._forward_qwen3vl(
                x,
                return_intermediate_layers=return_intermediate_layers,
                apply_final_norm=apply_final_norm,
            )

    def _forward_siglip(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for SigLIP model."""
        outputs = self.model(x, output_hidden_states=True)

        # Get last hidden state (includes all patch tokens)
        # Shape: (B, num_patches, hidden_dim) - SigLIP doesn't use CLS
        hidden_states = outputs.last_hidden_state

        return hidden_states

    def _forward_clip(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for CLIP model."""
        # CLIP visual encoder returns patch tokens + CLS
        # We need to extract patch tokens only (or include CLS if requested)

        # Get patch embeddings before final projection
        x = self.model.conv1(x)  # shape: (B, width, grid, grid)
        x = x.reshape(x.shape[0], x.shape[1], -1)  # (B, width, grid**2)
        x = x.permute(0, 2, 1)  # (B, grid**2, width)

        # Add class embedding
        cls_embed = self.model.class_embedding.expand(x.shape[0], 1, -1)
        x = torch.cat([cls_embed, x], dim=1)  # (B, grid**2 + 1, width)

        # Add positional embedding
        x = x + self.model.positional_embedding

        # Transformer
        x = self.model.ln_pre(x)
        x = x.permute(1, 0, 2)  # (seq_len, B, width)
        x = self.model.transformer(x)
        x = x.permute(1, 0, 2)  # (B, seq_len, width)
        x = self.model.ln_post(x)

        if self.include_cls:
            return x  # (B, num_patches + 1, hidden_dim)
        else:
            return x[:, 1:, :]  # (B, num_patches, hidden_dim)

    def _forward_qwen3vl(
        self,
        x: torch.Tensor,
        return_intermediate_layers: Optional[list[int]] = None,
        apply_final_norm: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Forward pass for Qwen3-VL model."""
        # Qwen3-VL doesn't use CLS token, returns patch tokens directly
        # Shape: (B, C, H, W) -> (B, num_patches, hidden_dim)
        return self.model(
            x,
            return_intermediate_layers=return_intermediate_layers,
            apply_final_norm=apply_final_norm,
        )

    def extra_repr(self) -> str:
        return (
            f"model_name={self.model_name}, "
            f"hidden_dim={self._hidden_dim}, "
            f"num_patches={self._num_patches}"
        )

"""
Residual Tokenizer (残差分词器)

This module implements the Residual Tokenizer, which converts residual frame patches
into compressed token representations.

Architecture:
- Residual Dense Backbone (残差密集骨干): A ViT-like architecture for processing patches
- Compressor (压缩头): Two variants for token compression:
  - Query-based Compressor: Learnable queries attend to patch tokens via decoder layers
  - Append-based Compressor: Learnable tokens appended before ViT with masked attention
"""

from typing import Optional, Literal

import torch
import torch.nn as nn
from loguru import logger

from .reconstruction_module import CrossAttentionReconstructionModule
from .flash_attention_2 import (
    flash_attention_2_multihead_attention,
    flash_attention_2_multihead_self_attention_block_mask,
)
from .qwen3vl_vision_encoder import MaskedAttentionImplementation


class FlashAttention2TransformerEncoderLayer(nn.TransformerEncoderLayer):
    def __init__(
        self,
        *args,
        masked_attn_split_index: Optional[int] = None,
        masked_attn_block: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.masked_attn_split_index = masked_attn_split_index
        self.masked_attn_block = masked_attn_block

    def _sa_block(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        is_causal: bool = False,
    ) -> torch.Tensor:
        if is_causal:
            raise ValueError("is_causal is not supported for this project.")

        if attn_mask is None:
            attn_out = flash_attention_2_multihead_attention(
                self.self_attn,
                query=x,
                key=x,
                value=x,
                key_padding_mask=key_padding_mask,
            )
        else:
            if self.masked_attn_split_index is None or self.masked_attn_block is None:
                raise ValueError(
                    "masked_attn_split_index/masked_attn_block are required when attn_mask is provided."
                )
            attn_out = flash_attention_2_multihead_self_attention_block_mask(
                self.self_attn,
                x=x,
                split_index=self.masked_attn_split_index,
                block=self.masked_attn_block,
                key_padding_mask=key_padding_mask,
            )

        return self.dropout1(attn_out)


class ResidualTokenizer(nn.Module):
    """
    Residual Tokenizer with query-based or append-based token compression.

    The Residual Tokenizer (残差分词器) consists of:
    - Residual Dense Backbone (残差密集骨干): ViT-like patch encoder
    - Compressor (压缩头): Token compression mechanism

    This model supports two compressor strategies:
    - query (Query-based Compressor): Patch tokens go through backbone;
      learnable queries attend over them via decoder layers.
    - append (Append-based Compressor): Learnable tokens are appended before
      backbone; masked attention prevents patch tokens from seeing appended tokens,
      while appended tokens can see all tokens.

    Architecture:
    - Patch encoder: patch_embed + positional embedding + transformer encoder
    - Compressor: learnable query tokens attend to patch tokens (K,V)
    - Output: only the compressed token outputs
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        num_layers: int = 12,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        num_latent_tokens: int = 64,
        num_patch_tokens: int = 1024,
        patch_size: int = 16,
        image_size: int = 512,
        in_channels: int = 3,
        attn_implementation: str = "flash_attention_2",
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        latent_pos_embed: bool = True,
        compressor_num_layers: int = 2,
        compressor_num_heads: int = 16,
        compressor_mlp_ratio: float = 4.0,
        compressor_dropout: float = 0.1,
        compressor_attention_dropout: float = 0.0,
        compressor_pre_norm: bool = True,
        compressor_type: Literal["query", "append"] = "query",
        init_std: float = 0.02,
    ):
        """
        Initialize the Residual Tokenizer.

        Args:
            hidden_dim: Transformer hidden dimension
            num_layers: Number of transformer layers (Residual Dense Backbone)
            num_heads: Number of attention heads (Residual Dense Backbone)
            mlp_ratio: MLP hidden dimension ratio (Residual Dense Backbone)
            num_latent_tokens: Number of learnable query tokens (r)
            num_patch_tokens: Number of patch tokens (p*p)
            patch_size: Size of image patches
            image_size: Input image size
            in_channels: Number of input channels (3 for RGB, 5 with MV)
            dropout: Dropout rate (Residual Dense Backbone)
            attention_dropout: Attention dropout rate (Residual Dense Backbone)
            latent_pos_embed: Whether to use positional embedding for query tokens
            compressor_num_layers: Number of compressor layers (Query-based Compressor)
            compressor_num_heads: Number of attention heads (compressor)
            compressor_mlp_ratio: MLP ratio for compressor
            compressor_dropout: Dropout rate for compressor
            compressor_attention_dropout: Attention dropout for compressor
            compressor_pre_norm: Use pre-norm in compressor
            compressor_type: Compressor type ("query" or "append")
            init_std: Standard deviation for weight initialization
        """
        super().__init__()

        if attn_implementation not in ("flash_attention_2", "eager"):
            raise ValueError(f"Unsupported attn_implementation: {attn_implementation}")

        if compressor_type not in ("query", "append"):
            raise ValueError(f"Unknown compressor_type: {compressor_type}")

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_latent_tokens = num_latent_tokens
        self.num_patch_tokens = num_patch_tokens
        self.patch_size = patch_size
        self.image_size = image_size
        self.in_channels = in_channels
        self.latent_pos_embed = latent_pos_embed
        self.compressor_type = compressor_type
        self.attn_implementation = attn_implementation

        # Patch embedding layer
        self.patch_embed = nn.Conv2d(
            in_channels,
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

        # Positional embedding for patch tokens only
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patch_tokens, hidden_dim))

        # Learnable query tokens
        self.query_tokens = nn.Parameter(
            torch.zeros(1, num_latent_tokens, hidden_dim)
        )

        # Optional positional embedding for queries (query mode only)
        if latent_pos_embed and compressor_type == "query":
            self.query_pos_embed_param = nn.Parameter(
                torch.zeros(1, num_latent_tokens, hidden_dim)
            )
        else:
            self.query_pos_embed_param = None
            if latent_pos_embed and compressor_type == "append":
                logger.info("latent_pos_embed is ignored for Append-based Compressor")

        # Residual Dense Backbone: Transformer encoder for patch tokens
        if attn_implementation == "flash_attention_2":
            masked_attn_split_index = None
            masked_attn_block = None
            if compressor_type == "append":
                masked_attn_split_index = num_patch_tokens
                masked_attn_block = "prefix_cannot_see_suffix"

            encoder_layer = FlashAttention2TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=int(hidden_dim * mlp_ratio),
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
                masked_attn_split_index=masked_attn_split_index,
                masked_attn_block=masked_attn_block,
            )
        else:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=int(hidden_dim * mlp_ratio),
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,  # Pre-norm
            )
        self.backbone = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Compressor: Query-based or Append-based
        if compressor_type == "query":
            # Query-based Compressor: Cross-attention decoder
            self.query_compressor = CrossAttentionReconstructionModule(
                hidden_dim=hidden_dim,
                num_layers=compressor_num_layers,
                num_heads=compressor_num_heads,
                mlp_ratio=compressor_mlp_ratio,
                dropout=compressor_dropout,
                attention_dropout=compressor_attention_dropout,
                attn_implementation=attn_implementation,
                pre_norm=compressor_pre_norm,
            )
            self.append_attn_mask = None
        else:
            # Append-based Compressor: Masked attention
            self.query_compressor = None
            total_tokens = num_patch_tokens + num_latent_tokens
            attn_mask = torch.zeros(total_tokens, total_tokens, dtype=torch.bool)
            attn_mask[:num_patch_tokens, num_patch_tokens:] = True
            self.register_buffer("append_attn_mask", attn_mask, persistent=False)

        # Output layer norm for patch tokens
        self.norm = nn.LayerNorm(hidden_dim)

        # Initialize weights
        self._init_weights(init_std)

        logger.info(
            "ResidualTokenizer initialized: "
            f"latent_tokens={num_latent_tokens}, "
            f"patch_tokens={num_patch_tokens}, "
            f"hidden_dim={hidden_dim}, "
            f"backbone_layers={num_layers}, "
            f"compressor_layers={compressor_num_layers}, "
            f"compressor_type={compressor_type}"
        )

    def _init_weights(self, std: float = 0.02) -> None:
        """Initialize weights with truncated normal distribution."""
        nn.init.trunc_normal_(self.query_tokens, std=std)
        nn.init.trunc_normal_(self.pos_embed, std=std)
        if self.query_pos_embed_param is not None:
            nn.init.trunc_normal_(self.query_pos_embed_param, std=std)

        # Initialize patch embedding
        nn.init.trunc_normal_(self.patch_embed.weight, std=std)
        if self.patch_embed.bias is not None:
            nn.init.zeros_(self.patch_embed.bias)

    def forward(
        self,
        x: torch.Tensor,
        mv: Optional[torch.Tensor] = None,
        return_intermediate_layers: Optional[list[int]] = None,
        apply_intermediate_norm: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        return self._forward_impl(
            x,
            mv=mv,
            return_intermediate_layers=return_intermediate_layers,
            apply_intermediate_norm=apply_intermediate_norm,
        )

    def _forward_impl(
        self,
        x: torch.Tensor,
        *,
        mv: Optional[torch.Tensor],
        return_intermediate_layers: Optional[list[int]],
        apply_intermediate_norm: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """
        Forward pass through Residual Tokenizer.

        Args:
            x: Residual frame of shape (B, C, H, W)
            mv: Optional motion vectors of shape (B, 2, H, W)
            return_intermediate_layers: Optional list of layer indices to return (append only)
            apply_intermediate_norm: Whether to apply final LayerNorm to intermediate outputs

        Returns:
            Compressed tokens of shape (B, num_latent_tokens, hidden_dim)
            If return_intermediate_layers is provided, returns a tuple of:
              - final compressed tokens
              - dict of {layer_idx: compressed tokens} for requested layers
        """
        B = x.shape[0]
        if B == 0:
            dummy_x = x.new_zeros((1, x.shape[1], x.shape[2], x.shape[3]))
            dummy_mv = mv.new_zeros((1, mv.shape[1], mv.shape[2], mv.shape[3])) if mv is not None else None
            if return_intermediate_layers is not None:
                dummy_tokens, dummy_intermediate_outputs = self._forward_impl(
                    dummy_x,
                    mv=dummy_mv,
                    return_intermediate_layers=return_intermediate_layers,
                    apply_intermediate_norm=apply_intermediate_norm,
                )
                empty_tokens = dummy_tokens[:0]
                empty_intermediate_outputs = {k: v[:0] for k, v in dummy_intermediate_outputs.items()}
                return empty_tokens, empty_intermediate_outputs

            dummy_tokens = self._forward_impl(
                dummy_x,
                mv=dummy_mv,
                return_intermediate_layers=None,
                apply_intermediate_norm=apply_intermediate_norm,
            )
            return dummy_tokens[:0]

        if return_intermediate_layers is not None and self.compressor_type != "append":
            raise ValueError("Intermediate layer outputs are only supported for Append-based Compressor.")
        layer_set = None
        if return_intermediate_layers:
            layer_set = set(return_intermediate_layers)
            invalid = [idx for idx in layer_set if idx < 0 or idx >= self.num_layers]
            if invalid:
                raise ValueError(f"Intermediate layer indices out of range: {invalid}")

        # Concatenate motion vectors if provided
        if mv is not None:
            x = torch.cat([x, mv], dim=1)

        # Patch embedding: (B, C, H, W) -> (B, hidden_dim, H/p, W/p)
        x = self.patch_embed(x)

        # Flatten patches: (B, hidden_dim, H/p, W/p) -> (B, num_patches, hidden_dim)
        x = x.flatten(2).transpose(1, 2)

        # Add positional embedding (patch tokens only)
        x = x + self.pos_embed

        # Expand latent tokens for batch
        latent_tokens = self.query_tokens.expand(B, -1, -1)

        if self.compressor_type == "append":
            # Append-based Compressor: append learnable tokens before backbone
            tokens = torch.cat([x, latent_tokens], dim=1)
            append_attn_mask = self.append_attn_mask
            if append_attn_mask is not None and append_attn_mask.device != tokens.device:
                append_attn_mask = append_attn_mask.to(device=tokens.device)

            intermediate_outputs = None
            if layer_set is not None:
                intermediate_outputs = {}
                for layer_idx, layer in enumerate(self.backbone.layers):
                    tokens = layer(tokens, src_mask=append_attn_mask)
                    if layer_idx in layer_set:
                        layer_tokens = self.norm(tokens) if apply_intermediate_norm else tokens
                        intermediate_outputs[layer_idx] = layer_tokens[
                            :, self.num_patch_tokens :, :
                        ]
            else:
                tokens = self.backbone(tokens, mask=append_attn_mask)

            tokens = self.norm(tokens)
            final_tokens = tokens[:, self.num_patch_tokens :, :]
            if intermediate_outputs is not None:
                return final_tokens, intermediate_outputs
            return final_tokens

        # Query-based Compressor: patch backbone then query attention
        x = self.backbone(x)

        # Apply layer norm
        x = self.norm(x)

        # Add query positional embedding if enabled
        if self.query_pos_embed_param is not None:
            latent_tokens = latent_tokens + self.query_pos_embed_param

        # Query compressor attends to patch tokens (K,V)
        latent_tokens = self.query_compressor(latent_tokens, x)
        return latent_tokens

    def extra_repr(self) -> str:
        return (
            f"num_latent_tokens={self.num_latent_tokens}, "
            f"num_patch_tokens={self.num_patch_tokens}, "
            f"hidden_dim={self.hidden_dim}, "
            f"compressor_type={self.compressor_type}"
        )


class ResidualTokenizerFromPretrained(ResidualTokenizer):
    """
    Residual Tokenizer initialized from a pretrained vision encoder backbone.

    Copies the transformer weights from a pretrained model and adds
    learnable query tokens with a compressor.
    """

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        model_type: Literal["siglip", "clip", "qwen3vl"] = "siglip",
        num_latent_tokens: int = 64,
        **kwargs,
    ) -> "ResidualTokenizerFromPretrained":
        """
        Create ResidualTokenizer from pretrained backbone.

        Args:
            model_name: Pretrained model identifier
            model_type: Type of model ("siglip", "clip", or "qwen3vl")
            num_latent_tokens: Number of query tokens
            **kwargs: Additional arguments for ResidualTokenizer

        Returns:
            ResidualTokenizer initialized with pretrained weights
        """
        if model_type == "siglip":
            return cls._from_siglip(model_name, num_latent_tokens, **kwargs)
        elif model_type == "clip":
            return cls._from_clip(model_name, num_latent_tokens, **kwargs)
        elif model_type == "qwen3vl":
            return cls._from_qwen3vl(model_name, num_latent_tokens, **kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    @classmethod
    def _from_siglip(
        cls,
        model_name: str,
        num_latent_tokens: int,
        **kwargs,
    ) -> "ResidualTokenizerFromPretrained":
        """Initialize from SigLIP model."""
        try:
            from transformers import SiglipVisionModel
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")

        # Load pretrained model
        pretrained = SiglipVisionModel.from_pretrained(model_name)
        config = pretrained.config

        override_image_size = kwargs.pop("image_size", None)
        if override_image_size is not None and override_image_size != config.image_size:
            logger.warning(
                "Ignoring image_size override for SigLIP: "
                f"{override_image_size} != {config.image_size}"
            )
        override_patch_size = kwargs.pop("patch_size", None)
        if override_patch_size is not None and override_patch_size != config.patch_size:
            logger.warning(
                "Ignoring patch_size override for SigLIP: "
                f"{override_patch_size} != {config.patch_size}"
            )

        # Get in_channels from kwargs, default to 3
        in_channels = kwargs.pop("in_channels", 3)

        # Create ResidualTokenizer with matching architecture
        model = cls(
            hidden_dim=config.hidden_size,
            num_layers=config.num_hidden_layers,
            num_heads=config.num_attention_heads,
            mlp_ratio=config.intermediate_size / config.hidden_size,
            num_latent_tokens=num_latent_tokens,
            num_patch_tokens=(config.image_size // config.patch_size) ** 2,
            patch_size=config.patch_size,
            image_size=config.image_size,
            in_channels=in_channels,
            **kwargs,
        )

        # Copy patch embedding weights
        # SigLIP: vision_model.embeddings.patch_embedding
        siglip_patch_embed = pretrained.vision_model.embeddings.patch_embedding
        if in_channels == 3:
            # Directly copy for 3-channel input
            model.patch_embed.weight.data.copy_(siglip_patch_embed.weight.data)
            if siglip_patch_embed.bias is not None and model.patch_embed.bias is not None:
                model.patch_embed.bias.data.copy_(siglip_patch_embed.bias.data)
        else:
            # For 5-channel input (RGB + MV), copy RGB channels and zero-init MV channels
            logger.info(f"Adapting patch embedding from 3 to {in_channels} channels")
            model.patch_embed.weight.data[:, :3, :, :].copy_(siglip_patch_embed.weight.data)
            model.patch_embed.weight.data[:, 3:, :, :].zero_()
            if siglip_patch_embed.bias is not None and model.patch_embed.bias is not None:
                model.patch_embed.bias.data.copy_(siglip_patch_embed.bias.data)

        # Copy positional embeddings for patch tokens
        # SigLIP: vision_model.embeddings.position_embedding
        siglip_pos_embed = pretrained.vision_model.embeddings.position_embedding.weight.data
        model.pos_embed.data.copy_(siglip_pos_embed.unsqueeze(0))
        logger.info(f"Copied positional embeddings for {siglip_pos_embed.shape[0]} patch tokens")

        # Copy transformer layers
        # SigLIP: vision_model.encoder.layers
        for i, layer in enumerate(pretrained.vision_model.encoder.layers):
            target_layer = model.backbone.layers[i]

            # Copy attention weights
            # SigLIP uses: self_attn.q_proj, k_proj, v_proj, out_proj
            # PyTorch TransformerEncoderLayer uses: self_attn.in_proj_weight/bias, out_proj

            # Combine Q, K, V into in_proj_weight
            q_weight = layer.self_attn.q_proj.weight.data
            k_weight = layer.self_attn.k_proj.weight.data
            v_weight = layer.self_attn.v_proj.weight.data
            target_layer.self_attn.in_proj_weight.data.copy_(
                torch.cat([q_weight, k_weight, v_weight], dim=0)
            )

            # Combine Q, K, V biases
            if layer.self_attn.q_proj.bias is not None:
                q_bias = layer.self_attn.q_proj.bias.data
                k_bias = layer.self_attn.k_proj.bias.data
                v_bias = layer.self_attn.v_proj.bias.data
                target_layer.self_attn.in_proj_bias.data.copy_(
                    torch.cat([q_bias, k_bias, v_bias], dim=0)
                )

            # Copy output projection
            target_layer.self_attn.out_proj.weight.data.copy_(
                layer.self_attn.out_proj.weight.data
            )
            if layer.self_attn.out_proj.bias is not None:
                target_layer.self_attn.out_proj.bias.data.copy_(
                    layer.self_attn.out_proj.bias.data
                )

            # Copy layer norms
            target_layer.norm1.weight.data.copy_(layer.layer_norm1.weight.data)
            target_layer.norm1.bias.data.copy_(layer.layer_norm1.bias.data)
            target_layer.norm2.weight.data.copy_(layer.layer_norm2.weight.data)
            target_layer.norm2.bias.data.copy_(layer.layer_norm2.bias.data)

            # Copy MLP weights
            target_layer.linear1.weight.data.copy_(layer.mlp.fc1.weight.data)
            target_layer.linear1.bias.data.copy_(layer.mlp.fc1.bias.data)
            target_layer.linear2.weight.data.copy_(layer.mlp.fc2.weight.data)
            target_layer.linear2.bias.data.copy_(layer.mlp.fc2.bias.data)

        # Copy final layer norm
        model.norm.weight.data.copy_(pretrained.vision_model.post_layernorm.weight.data)
        model.norm.bias.data.copy_(pretrained.vision_model.post_layernorm.bias.data)

        logger.info(f"Successfully initialized ResidualTokenizer from pretrained {model_name}")
        logger.info(f"  - Copied {config.num_hidden_layers} backbone layers")
        logger.info(f"  - Copied patch embedding and positional embeddings")
        logger.info(f"  - Query tokens ({num_latent_tokens}) initialized randomly")

        return model

    @classmethod
    def _from_clip(
        cls,
        model_name: str,
        num_latent_tokens: int,
        **kwargs,
    ) -> "ResidualTokenizerFromPretrained":
        """Initialize from CLIP model."""
        try:
            import open_clip
        except ImportError:
            raise ImportError("Please install open_clip: pip install open-clip-torch")

        # Load pretrained model to get config
        model, _, _ = open_clip.create_model_and_transforms(model_name)
        visual = model.visual

        # Extract configuration
        hidden_dim = visual.transformer.width
        num_layers = len(visual.transformer.resblocks)
        num_heads = visual.transformer.heads

        # Create ResidualTokenizer with matching architecture
        residual_tokenizer = cls(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            num_latent_tokens=num_latent_tokens,
            **kwargs,
        )

        logger.info(f"Initialized ResidualTokenizer from {model_name}")

        return residual_tokenizer

    @classmethod
    def _from_qwen3vl(
        cls,
        model_path: str,
        num_latent_tokens: int,
        **kwargs,
    ) -> "ResidualTokenizerFromPretrained":
        """
        Initialize from Qwen3-VL vision encoder.

        Qwen3-VL requires an architecture-matched residual dense backbone:
        Conv3d patch embedding + learned pos embed interpolation + RoPE + Qwen3-VL blocks.
        """
        return Qwen3VLResidualTokenizer.from_pretrained(
            model_path=model_path,
            num_latent_tokens=num_latent_tokens,
            **kwargs,
        )


class Qwen3VLResidualTokenizer(nn.Module):
    """
    Qwen3-VL Residual Tokenizer.

    - Residual Dense Backbone uses the local Qwen3-VL vision transformer implementation.
    - Default attention implementation: `flash_attention_2` (also supports `eager`).
    - Default append masked attention backend: `eager` (`torch.nn.functional.scaled_dot_product_attention`).
    """

    def __init__(
        self,
        *,
        model_path: str | None = None,
        vision_config: dict | None = None,
        num_latent_tokens: int,
        image_size: int = 512,
        in_channels: int = 3,
        attn_implementation: str = "flash_attention_2",
        masked_attn_implementation: MaskedAttentionImplementation = "eager",
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        latent_pos_embed: bool = True,
        compressor_num_layers: int = 2,
        compressor_num_heads: int = 16,
        compressor_mlp_ratio: float = 4.0,
        compressor_dropout: float = 0.1,
        compressor_attention_dropout: float = 0.0,
        compressor_pre_norm: bool = True,
        compressor_type: Literal["query", "append"] = "query",
        init_std: float = 0.02,
        load_pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()

        if attn_implementation not in ("flash_attention_2", "eager"):
            raise ValueError(f"Unsupported attn_implementation: {attn_implementation}")
        if masked_attn_implementation not in (
            "auto",
            "flash_attention_2",
            "eager",
            "flex_attention",
        ):
            raise ValueError(
                f"Unsupported masked_attn_implementation: {masked_attn_implementation}"
            )
        if compressor_type not in ("query", "append"):
            raise ValueError(f"Unknown compressor_type: {compressor_type}")

        if attention_dropout != 0.0:
            logger.warning("Qwen3-VL vision backbone does not use attention_dropout; ignoring.")

        # AdaCodec: accept a vision_config dict directly (config-driven construction, no
        # model dir needed — used by PTokenizer.from_config under vLLM). Fall back to reading
        # model_path/config.json for the original dir-based path.
        if vision_config is None:
            import json
            import os

            config_path = os.path.join(model_path, "config.json")
            with open(config_path, "r") as f:
                config = json.load(f)
            vision_config = config["vision_config"]

        from .qwen3vl_vision_encoder import Qwen3VLVisionTransformer

        self.model_path = model_path
        self.hidden_dim = int(vision_config["hidden_size"])
        self.num_layers = int(vision_config["depth"])
        self.num_heads = int(vision_config["num_heads"])
        self.mlp_ratio = float(vision_config["intermediate_size"]) / float(
            vision_config["hidden_size"]
        )
        self.num_latent_tokens = int(num_latent_tokens)
        self.patch_size = int(vision_config["patch_size"])
        self.image_size = int(image_size)
        self.in_channels = int(in_channels)
        self.num_patch_tokens = (self.image_size // self.patch_size) ** 2
        self.latent_pos_embed = bool(latent_pos_embed)
        self.compressor_type = compressor_type
        self.attn_implementation = attn_implementation
        self.masked_attn_implementation = masked_attn_implementation

        temporal_patch_size = int(vision_config.get("temporal_patch_size", 2))
        num_position_embeddings = int(vision_config["num_position_embeddings"])
        hidden_act = vision_config.get("hidden_act", "gelu_pytorch_tanh")

        self.backbone = Qwen3VLVisionTransformer(
            image_size=self.image_size,
            patch_size=self.patch_size,
            temporal_patch_size=temporal_patch_size,
            in_channels=self.in_channels,
            hidden_size=self.hidden_dim,
            intermediate_size=int(vision_config["intermediate_size"]),
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            num_position_embeddings=num_position_embeddings,
            dropout=dropout,
            hidden_act=hidden_act,
            attn_implementation=attn_implementation,
            masked_attn_implementation=masked_attn_implementation,
        )

        self.query_tokens = nn.Parameter(
            torch.zeros(1, self.num_latent_tokens, self.hidden_dim)
        )

        if self.latent_pos_embed and self.compressor_type == "query":
            self.query_pos_embed_param = nn.Parameter(
                torch.zeros(1, self.num_latent_tokens, self.hidden_dim)
            )
        else:
            self.query_pos_embed_param = None
            if self.latent_pos_embed and self.compressor_type == "append":
                logger.info("latent_pos_embed is ignored for Append-based Compressor (qwen3vl).")

        if self.compressor_type == "query":
            self.query_compressor = CrossAttentionReconstructionModule(
                hidden_dim=self.hidden_dim,
                num_layers=compressor_num_layers,
                num_heads=compressor_num_heads,
                mlp_ratio=compressor_mlp_ratio,
                dropout=compressor_dropout,
                attention_dropout=compressor_attention_dropout,
                attn_implementation=attn_implementation,
                pre_norm=compressor_pre_norm,
            )
        else:
            self.query_compressor = None

        self._init_weights(init_std)
        # AdaCodec: skip loading base Qwen3-VL model.visual.* weights when the caller
        # will load the full residual-tokenizer state dict itself (strict), which fully
        # overwrites the backbone anyway. Avoids reading an 18GB checkpoint at init.
        if load_pretrained_backbone:
            self._load_pretrained_backbone_weights(model_path)
        for param in self.backbone.norm.parameters():
            param.requires_grad = False

        logger.info(
            "Qwen3VLResidualTokenizer initialized: "
            f"latent_tokens={self.num_latent_tokens}, "
            f"patch_tokens={self.num_patch_tokens}, "
            f"hidden_dim={self.hidden_dim}, "
            f"backbone_layers={self.num_layers}, "
            f"compressor_type={self.compressor_type}, "
            f"masked_attn_implementation={self.masked_attn_implementation}"
        )

    @classmethod
    def from_pretrained(
        cls,
        *,
        model_path: str,
        num_latent_tokens: int,
        **kwargs,
    ) -> "Qwen3VLResidualTokenizer":
        image_size = kwargs.pop("image_size", 512)
        in_channels = kwargs.pop("in_channels", 3)
        return cls(
            model_path=model_path,
            num_latent_tokens=num_latent_tokens,
            image_size=image_size,
            in_channels=in_channels,
            **kwargs,
        )

    def _init_weights(self, std: float = 0.02) -> None:
        nn.init.trunc_normal_(self.query_tokens, std=std)
        if self.query_pos_embed_param is not None:
            nn.init.trunc_normal_(self.query_pos_embed_param, std=std)

    def _load_pretrained_backbone_weights(self, model_path: str) -> None:
        from safetensors.torch import load_file
        import json
        import os

        index_path = os.path.join(model_path, "model.safetensors.index.json")
        with open(index_path, "r") as f:
            index = json.load(f)

        weight_map = index["weight_map"]

        vision_weights: dict[str, str] = {}
        shard_files = set()
        for param_name, shard_file in weight_map.items():
            if param_name.startswith("model.visual."):
                local_name = param_name.replace("model.visual.", "")
                vision_weights[local_name] = shard_file
                shard_files.add(shard_file)

        loaded_weights: dict[str, torch.Tensor] = {}
        for shard_file in shard_files:
            shard_path = os.path.join(model_path, shard_file)
            shard_weights = load_file(shard_path)
            for param_name in vision_weights:
                full_name = f"model.visual.{param_name}"
                if full_name in shard_weights:
                    loaded_weights[param_name] = shard_weights[full_name]

        model_state_dict = self.backbone.state_dict()
        matched_weights: dict[str, torch.Tensor] = {}

        for name, param in model_state_dict.items():
            checkpoint_name = name
            if name == "norm.weight":
                checkpoint_name = "merger.norm.weight"
            elif name == "norm.bias":
                checkpoint_name = "merger.norm.bias"

            if checkpoint_name not in loaded_weights:
                continue

            tensor = loaded_weights[checkpoint_name]
            if param.shape == tensor.shape:
                matched_weights[name] = tensor
                continue

            if name == "patch_embed.proj.weight" and tensor.dim() == 5 and param.dim() == 5:
                if (
                    param.shape[0] == tensor.shape[0]
                    and param.shape[2:] == tensor.shape[2:]
                    and param.shape[1] >= tensor.shape[1]
                ):
                    adapted = param.new_zeros(param.shape)
                    adapted[:, : tensor.shape[1], :, :, :].copy_(tensor)
                    matched_weights[name] = adapted
                    logger.info(
                        f"Adapted patch_embed.proj.weight from {tensor.shape[1]} -> {param.shape[1]} channels."
                    )
                    continue

            logger.warning(
                f"Shape mismatch for {name} (from {checkpoint_name}): "
                f"model={param.shape}, checkpoint={tensor.shape}"
            )

        self.backbone.load_state_dict(matched_weights, strict=False)
        logger.info(f"Loaded {len(matched_weights)} backbone parameters from Qwen3-VL checkpoint.")

    def _encode_backbone_tokens(
        self,
        patch_embeddings: torch.Tensor,
        *,
        grid_h: int,
        grid_w: int,
        append_tokens: Optional[torch.Tensor],
        return_intermediate_layers: Optional[list[int]],
        apply_intermediate_norm: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        pos_embeds = self.backbone.interpolate_pos_embed(grid_h, grid_w)
        patch_tokens = patch_embeddings + pos_embeds.unsqueeze(0)

        if append_tokens is None:
            return self.backbone.forward_tokens(
                patch_tokens,
                grid_h=grid_h,
                grid_w=grid_w,
                num_patch_tokens=grid_h * grid_w,
                return_intermediate_layers=return_intermediate_layers,
                apply_final_norm=False,
            )

        tokens = torch.cat([patch_tokens, append_tokens], dim=1)
        outputs = self.backbone.forward_tokens(
            tokens,
            grid_h=grid_h,
            grid_w=grid_w,
            num_patch_tokens=grid_h * grid_w,
            return_intermediate_layers=return_intermediate_layers,
            apply_final_norm=False,
            masked_attn_split_index=grid_h * grid_w,
            masked_attn_block="prefix_cannot_see_suffix",
        )
        if return_intermediate_layers:
            tokens_out, intermediates = outputs
            if apply_intermediate_norm:
                intermediates = {
                    k: self.backbone.norm(v.reshape(-1, self.hidden_dim)).reshape(v.shape)
                    for k, v in intermediates.items()
                }
            return tokens_out, intermediates
        return outputs

    def forward(
        self,
        x: torch.Tensor,
        mv: Optional[torch.Tensor] = None,
        return_intermediate_layers: Optional[list[int]] = None,
        apply_intermediate_norm: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        return self._forward_impl(
            x,
            mv=mv,
            return_intermediate_layers=return_intermediate_layers,
            apply_intermediate_norm=apply_intermediate_norm,
        )

    def _forward_impl(
        self,
        x: torch.Tensor,
        *,
        mv: Optional[torch.Tensor],
        return_intermediate_layers: Optional[list[int]],
        apply_intermediate_norm: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        if x.shape[0] == 0:
            dummy_x = x.new_zeros((1, x.shape[1], x.shape[2], x.shape[3]))
            dummy_mv = mv.new_zeros((1, mv.shape[1], mv.shape[2], mv.shape[3])) if mv is not None else None
            if return_intermediate_layers is not None:
                dummy_tokens, dummy_intermediate_outputs = self._forward_impl(
                    dummy_x,
                    mv=dummy_mv,
                    return_intermediate_layers=return_intermediate_layers,
                    apply_intermediate_norm=apply_intermediate_norm,
                )
                empty_tokens = dummy_tokens[:0]
                empty_intermediate_outputs = {k: v[:0] for k, v in dummy_intermediate_outputs.items()}
                return empty_tokens, empty_intermediate_outputs

            dummy_tokens = self._forward_impl(
                dummy_x,
                mv=dummy_mv,
                return_intermediate_layers=None,
                apply_intermediate_norm=apply_intermediate_norm,
            )
            return dummy_tokens[:0]

        if return_intermediate_layers is not None and self.compressor_type != "append":
            raise ValueError("Intermediate layer outputs are only supported for Append-based Compressor.")

        if mv is not None:
            x = torch.cat([x, mv], dim=1)

        B, C, H, W = x.shape
        grid_h = H // self.patch_size
        grid_w = W // self.patch_size
        if grid_h * grid_w != self.num_patch_tokens:
            raise ValueError(
                f"Expected {self.num_patch_tokens} patch tokens, got {grid_h*grid_w}."
            )

        temporal = self.backbone.temporal_patch_size
        x_5d = x.unsqueeze(2).repeat(1, 1, temporal, 1, 1)
        patch_embeddings = self.backbone.patch_embed(x_5d)

        latent_tokens = self.query_tokens.expand(B, -1, -1)
        if latent_tokens.device != patch_embeddings.device:
            latent_tokens = latent_tokens.to(device=patch_embeddings.device)
        append_tokens = latent_tokens if self.compressor_type == "append" else None

        outputs = self._encode_backbone_tokens(
            patch_embeddings,
            grid_h=grid_h,
            grid_w=grid_w,
            append_tokens=append_tokens,
            return_intermediate_layers=return_intermediate_layers,
            apply_intermediate_norm=apply_intermediate_norm,
        )

        if self.compressor_type == "append":
            split_index = self.num_patch_tokens
            if return_intermediate_layers:
                tokens_out, intermediates = outputs
                final_tokens = tokens_out[:, split_index:, :]
                intermediate_outputs = {
                    layer_idx: tokens[:, split_index:, :]
                    for layer_idx, tokens in intermediates.items()
                }
                return final_tokens, intermediate_outputs
            tokens_out = outputs
            return tokens_out[:, split_index:, :]

        patch_tokens = outputs
        if self.query_pos_embed_param is not None:
            latent_tokens = latent_tokens + self.query_pos_embed_param
        if self.query_compressor is None:
            raise ValueError("query_compressor is not initialized.")
        return self.query_compressor(latent_tokens, patch_tokens)

    def forward_dense_backbone_patch_embeddings(
        self,
        patch_embeddings: torch.Tensor,
        *,
        grid_h: int,
        grid_w: int,
        include_append_tokens: bool = True,
    ) -> torch.Tensor:
        """
        Forward the Qwen3-VL Residual Dense Backbone from patch embeddings and return patch tokens.

        This is for equivalence testing. Patch order is row-major and RoPE is computed in row-major order.
        """
        if patch_embeddings.dim() != 3:
            raise ValueError("patch_embeddings must have shape (B, num_patches, hidden_dim).")
        B, num_patches, hidden_dim = patch_embeddings.shape
        if hidden_dim != self.hidden_dim:
            raise ValueError(f"hidden_dim mismatch: {hidden_dim} vs {self.hidden_dim}")
        if num_patches != grid_h * grid_w:
            raise ValueError(
                f"num_patches mismatch: {num_patches} vs grid_h*grid_w={grid_h*grid_w}"
            )

        append_tokens = None
        if include_append_tokens and self.compressor_type == "append":
            append_tokens = self.query_tokens.expand(B, -1, -1)
            if append_tokens.device != patch_embeddings.device:
                append_tokens = append_tokens.to(device=patch_embeddings.device)

        outputs = self._encode_backbone_tokens(
            patch_embeddings,
            grid_h=grid_h,
            grid_w=grid_w,
            append_tokens=append_tokens,
            return_intermediate_layers=None,
            apply_intermediate_norm=False,
        )
        if include_append_tokens and self.compressor_type == "append":
            tokens_out = outputs
            return tokens_out[:, : self.num_patch_tokens, :]
        return outputs

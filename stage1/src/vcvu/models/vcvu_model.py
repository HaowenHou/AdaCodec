"""
VCVU Model (视频压缩视觉理解模型)

This module combines all components for video compression visual understanding:
- Reference Frame Encoder (参考帧编码器): Frozen ViT for encoding reference frames
- Target Frame Encoder (目标帧编码器): Frozen ViT for encoding target frames
- Residual Tokenizer (残差分词器): Compresses residual frames into tokens
- Reconstruction Module (重建模块): Reconstructs target tokens from ref + residual

Alignment Types (对齐方式):
- Pre-merge Alignment: Align before merger module
- Merger Alignment: Align after merger module
- DeepStack Alignment: Align at multiple intermediate layers
"""

from typing import Optional, Literal, Dict, Any, List, Tuple

import torch
import torch.nn as nn
from omegaconf import DictConfig
from loguru import logger

from .vision_encoder import FrozenViTEncoder
from .residual_tokenizer import ResidualTokenizer, ResidualTokenizerFromPretrained
from .reconstruction_module import CrossAttentionReconstructionModule, SelfAttentionReconstructionModule
from .time_embedding import get_time_embedding, TimeEmbeddingBase
from .mv_adapter import MVAdapterBase, SAMStyleAdapter
from .qwen3vl_merger import Qwen3VLVisionTokenMerger


class VCVUModel(nn.Module):
    """
    VCVU Model (视频压缩视觉理解模型).

    Architecture:
    1. Reference Frame Encoder (参考帧编码器): Frozen ViT encodes reference frame -> ref_tokens (B, P, D)
    2. Target Frame Encoder (目标帧编码器): Frozen ViT encodes target frame -> target_tokens (B, P, D) [for loss only]
    3. Residual Tokenizer (残差分词器): Encodes residual frames -> res_tokens (B, N*R, D)
    4. Time embedding is applied to res_tokens
    5. Reconstruction Module (重建模块): Reconstructs target tokens from ref + residual -> pred_tokens
    6. Loss: compare pred_tokens with target_tokens
    """

    def __init__(
        self,
        # Encoder config
        encoder_name: str = "google/siglip-so400m-patch16-512",
        encoder_type: Literal["siglip", "clip", "qwen3vl"] = "siglip",
        encoder_pretrained: Optional[str] = None,
        image_size: int = 512,
        patch_size: int = 16,
        attn_implementation: Literal["flash_attention_2", "eager"] = "flash_attention_2",
        masked_attn_implementation: Literal[
            "auto", "flash_attention_2", "eager", "flex_attention"
        ] = "eager",
        freeze_ref_encoder: bool = True,
        freeze_target_encoder: bool = True,
        # Residual Tokenizer config
        num_latent_tokens: int = 64,
        tokenizer_num_layers: int = 12,
        tokenizer_num_heads: int = 16,
        tokenizer_mlp_ratio: float = 4.0,
        tokenizer_in_channels: int = 3,
        tokenizer_dropout: float = 0.0,
        latent_pos_embed: bool = True,
        compressor_num_layers: int = 2,
        compressor_num_heads: int = 16,
        compressor_mlp_ratio: float = 4.0,
        compressor_dropout: float = 0.1,
        compressor_pre_norm: bool = True,
        compressor_type: Literal["query", "append"] = "query",
        tokenizer_init_from_pretrained: bool = False,
        tokenizer_pretrained_name: Optional[str] = None,
        # Time embedding config
        time_embedding_type: Literal["learnable", "sinusoidal", "rope"] = "learnable",
        max_residual_frames: int = 32,
        # Reconstruction Module config
        reconstruction_type: Literal["cross_attention", "encoder"] = "cross_attention",
        reconstruction_num_layers: int = 6,
        reconstruction_num_heads: int = 16,
        reconstruction_mlp_ratio: float = 4.0,
        reconstruction_dropout: float = 0.1,
        reconstruction_pre_norm: bool = True,
        reconstruction_use_empty_kv: bool = False,
        reconstruction_use_positional_kv_only: bool = False,
        reconstruction_query_source: Literal["ref_tokens", "learnable"] = "ref_tokens",
        reconstruction_masked_learnable: bool = False,
        # MV adapter config
        use_mv_adapter: bool = False,
        mv_adapter_type: Literal["five_channel", "sam_style"] = "sam_style",
        mv_normalize: Literal["minmax", "grid_scale"] = "grid_scale",
        # Time embedding extras
        time_embedding_use_length: bool = False,
        # DeepStack alignment (Qwen3-VL only)
        deepstack_enabled: bool = False,
        deepstack_layers: Optional[List[int]] = None,
        deepstack_reconstruction_layers: Optional[List[int]] = None,
        deepstack_apply_final_ln: bool = True,
        deepstack_apply_intermediate_ln: bool = False,
        deepstack_ln_trainable: bool = False,
        deepstack_ln_init: Literal["default", "pretrained_merger"] = "pretrained_merger",
        deepstack_final_ln_trainable: bool = False,
        deepstack_final_ln_init: Literal["default", "pretrained_merger"] = "default",
        merger_align_enabled: bool = False,
        merger_align_freeze_merger: bool = True,
        merger_align_train_residual_merger: bool = False,
    ):
        """
        Initialize the VCVU Model.

        Args:
            encoder_name: Pretrained encoder model name
            encoder_type: Type of encoder ("siglip", "clip", or "qwen3vl")
            encoder_pretrained: Pretrained weights for OpenCLIP
            image_size: Input image size
            patch_size: Patch size
            attn_implementation: Attention implementation ("flash_attention_2" or "eager")
            masked_attn_implementation: Backend for Qwen3-VL append masked attention.
                Default is `eager` (PyTorch SDPA).
            freeze_ref_encoder: Whether to freeze reference encoder
            freeze_target_encoder: Whether to freeze target encoder
            num_latent_tokens: Number of tokens per residual frame
            tokenizer_num_layers: Number of layers in Residual Tokenizer backbone
            tokenizer_num_heads: Number of attention heads in Residual Tokenizer backbone
            tokenizer_mlp_ratio: MLP ratio in Residual Tokenizer backbone
            tokenizer_in_channels: Input channels for residual (3 or 5 with MV)
            tokenizer_dropout: Dropout in Residual Tokenizer
            latent_pos_embed: Use positional embedding for query tokens
            compressor_num_layers: Number of compressor layers in Residual Tokenizer
            compressor_num_heads: Number of compressor attention heads
            compressor_mlp_ratio: Compressor MLP ratio
            compressor_dropout: Dropout in compressor
            compressor_pre_norm: Use pre-norm in compressor
            compressor_type: Compressor type ("query" or "append")
            tokenizer_init_from_pretrained: Initialize Residual Tokenizer from pretrained model
            tokenizer_pretrained_name: Path/name of pretrained model (defaults to encoder_name)
            time_embedding_type: Type of time embedding
            max_residual_frames: Maximum number of residual frames
            reconstruction_type: Reconstruction Module type ("cross_attention" or "encoder")
            reconstruction_num_layers: Number of Reconstruction Module layers
            reconstruction_num_heads: Number of Reconstruction Module attention heads
            reconstruction_mlp_ratio: Reconstruction Module MLP ratio
            reconstruction_dropout: Reconstruction Module dropout
            reconstruction_pre_norm: Use pre-norm in Reconstruction Module
            reconstruction_use_empty_kv: If true, skip K/V and reconstruct using only ref tokens
            reconstruction_use_positional_kv_only: If true, use only time/length embeddings as K/V
            reconstruction_query_source: Query source for cross-attention ("ref_tokens" or "learnable")
            reconstruction_masked_learnable: Whether to use masked learnable tokens in encoder mode
            use_mv_adapter: Whether to use MV adapter
            mv_adapter_type: Type of MV adapter
            mv_normalize: MV normalization method
            time_embedding_use_length: If true, add residual count embedding to K/V
            deepstack_enabled: Enable DeepStack-style multi-layer alignment (Qwen3-VL only)
            deepstack_layers: Layer indices for DeepStack features
            deepstack_reconstruction_layers: Reconstruction layer counts per DeepStack layer
            deepstack_apply_final_ln: Apply final LayerNorm in Qwen3-VL encoder outputs
            deepstack_apply_intermediate_ln: Apply LayerNorm to intermediate outputs
            deepstack_ln_trainable: Whether DeepStack LNs are trainable
            deepstack_ln_init: LN init source ("default" or "pretrained_merger")
            deepstack_final_ln_trainable: Whether final vision LN is trainable
            deepstack_final_ln_init: Final vision LN init source ("default" or "pretrained_merger")
            merger_align_enabled: Whether to align tokens after Qwen3-VL merger (Merger Alignment)
            merger_align_freeze_merger: Whether to freeze Qwen3-VL merger modules
            merger_align_train_residual_merger: Whether to train the separate residual/prediction merger
        """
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

        self.image_size = image_size
        self.patch_size = patch_size
        self.num_latent_tokens = num_latent_tokens
        self.num_patches = (image_size // patch_size) ** 2
        self.encoder_type = encoder_type
        self.encoder_name = encoder_name
        self.attn_implementation = attn_implementation
        self.masked_attn_implementation = masked_attn_implementation
        self.use_mv_adapter = use_mv_adapter
        self.reconstruction_type = reconstruction_type
        self.reconstruction_use_empty_kv = reconstruction_use_empty_kv
        self.reconstruction_use_positional_kv_only = reconstruction_use_positional_kv_only
        self.reconstruction_query_source = reconstruction_query_source
        self.reconstruction_masked_learnable = reconstruction_masked_learnable
        self.time_embedding_use_length = time_embedding_use_length
        self.deepstack_enabled = deepstack_enabled
        self.deepstack_layers = list(deepstack_layers) if deepstack_layers else []
        self.deepstack_reconstruction_layers = (
            list(deepstack_reconstruction_layers) if deepstack_reconstruction_layers else []
        )
        self.deepstack_apply_final_ln = deepstack_apply_final_ln
        self.deepstack_apply_intermediate_ln = deepstack_apply_intermediate_ln
        self.deepstack_ln_trainable = deepstack_ln_trainable
        self.deepstack_ln_init = deepstack_ln_init
        self.deepstack_final_ln_trainable = deepstack_final_ln_trainable
        self.deepstack_final_ln_init = deepstack_final_ln_init
        self.merger_align_enabled = merger_align_enabled
        self.merger_align_freeze_merger = merger_align_freeze_merger
        self.merger_align_train_residual_merger = merger_align_train_residual_merger

        if self.merger_align_enabled and encoder_type != "qwen3vl":
            raise ValueError("Merger Alignment is only supported for qwen3vl encoder.")
        if self.merger_align_enabled and self.deepstack_apply_intermediate_ln:
            logger.info(
                "Merger Alignment enabled; disabling deepstack intermediate LN to avoid duplicate norms."
            )
            self.deepstack_apply_intermediate_ln = False

        if self.reconstruction_use_empty_kv and self.reconstruction_use_positional_kv_only:
            raise ValueError("reconstruction_use_empty_kv and reconstruction_use_positional_kv_only cannot both be true.")
        if self.reconstruction_use_positional_kv_only and time_embedding_type == "rope":
            raise ValueError("reconstruction_use_positional_kv_only does not support RoPE time embedding.")
        if reconstruction_query_source not in ("ref_tokens", "learnable"):
            raise ValueError(
                f"Unsupported reconstruction_query_source: {reconstruction_query_source}"
            )
        if self.reconstruction_masked_learnable and not (
            reconstruction_type == "encoder" and reconstruction_query_source == "learnable"
        ):
            raise ValueError(
                "reconstruction_module.masked_learnable requires reconstruction_type=encoder "
                "and reconstruction_query_source=learnable."
            )
        if reconstruction_query_source == "learnable":
            if reconstruction_type == "cross_attention":
                if self.reconstruction_use_empty_kv or self.reconstruction_use_positional_kv_only:
                    raise ValueError(
                        "reconstruction_query_source=learnable does not support use_empty_kv "
                        "or use_positional_kv_only."
                    )
            elif reconstruction_type == "encoder":
                if not self.reconstruction_masked_learnable:
                    raise ValueError(
                        "reconstruction_query_source=learnable with reconstruction_type=encoder "
                        "requires reconstruction_module.masked_learnable=true."
                    )
            else:
                raise ValueError(
                    f"Unsupported reconstruction_type: {reconstruction_type}"
                )
        if self.deepstack_enabled:
            if self.deepstack_ln_init not in ("default", "pretrained_merger"):
                raise ValueError("deepstack_ln_init must be 'default' or 'pretrained_merger'.")
            if self.deepstack_final_ln_init not in ("default", "pretrained_merger"):
                raise ValueError(
                    "deepstack_final_ln_init must be 'default' or 'pretrained_merger'."
                )
            if encoder_type != "qwen3vl":
                raise ValueError("DeepStack Alignment is only supported for qwen3vl encoder.")
            if compressor_type != "append":
                raise ValueError("DeepStack Alignment requires compressor_type=append.")
            if self.reconstruction_use_empty_kv or self.reconstruction_use_positional_kv_only:
                raise ValueError("DeepStack Alignment requires residual features (no empty/positional-only KV).")
            if not self.deepstack_layers:
                self.deepstack_layers = [8, 16, 24]
            if not self.deepstack_reconstruction_layers:
                self.deepstack_reconstruction_layers = [reconstruction_num_layers] * len(
                    self.deepstack_layers
                )
            elif len(self.deepstack_reconstruction_layers) != len(self.deepstack_layers):
                raise ValueError(
                    "deepstack.reconstruction_layers must match deepstack.layers length."
                )

        # 1. Reference Frame Encoder (参考帧编码器) - frozen
        # For qwen3vl, we always use 3 channels for reference/target frames
        # Only residual frames may use 5 channels (RGB + MV)
        encoder_in_channels = 3 if encoder_type == "qwen3vl" else tokenizer_in_channels
        self.ref_encoder = FrozenViTEncoder(
            model_name=encoder_name,
            model_type=encoder_type,
            pretrained=encoder_pretrained,
            image_size=image_size,
            patch_size=patch_size,
            attn_implementation=attn_implementation,
            freeze=freeze_ref_encoder,
            in_channels=encoder_in_channels,
            freeze_merger=self.merger_align_freeze_merger,
        )
        hidden_dim = self.ref_encoder.hidden_dim
        self.hidden_dim = hidden_dim

        # 2. Target Frame Encoder (目标帧编码器) - frozen, shares architecture with ref
        # For efficiency, we use the same encoder for both ref and target
        self.target_encoder = self.ref_encoder  # Share weights

        self.res_merger: Optional[Qwen3VLVisionTokenMerger] = None
        if self.encoder_type == "qwen3vl" and self.merger_align_enabled:
            self.res_merger = Qwen3VLVisionTokenMerger.from_qwen3vl_vision_encoder(
                self.ref_encoder.model
            )
            self._set_residual_merger_trainable(self.merger_align_train_residual_merger)

        if (
            self.encoder_type == "qwen3vl"
            and self.merger_align_enabled
            and not self.merger_align_freeze_merger
            and not self.deepstack_enabled
        ):
            merger = self._get_qwen3vl_merger()
            if merger is not None and hasattr(merger, "deepstack_merger_list"):
                for param in merger.deepstack_merger_list.parameters():
                    param.requires_grad = False
                merger.deepstack_merger_list.eval()
                logger.info(
                    "DeepStack mergers are frozen because DeepStack alignment is disabled."
                )

        # 3. Residual Tokenizer (残差分词器)
        residual_tokenizer_extra_kwargs = {}
        if encoder_type == "qwen3vl":
            residual_tokenizer_extra_kwargs["masked_attn_implementation"] = (
                masked_attn_implementation
            )
        if tokenizer_init_from_pretrained:
            # Initialize from pretrained model (e.g., same SigLIP as ref encoder)
            pretrained_name = tokenizer_pretrained_name or encoder_name
            logger.info(f"Initializing Residual Tokenizer from pretrained model: {pretrained_name}")
            self.residual_tokenizer = ResidualTokenizerFromPretrained.from_pretrained(
                model_name=pretrained_name,
                model_type=encoder_type,
                num_latent_tokens=num_latent_tokens,
                in_channels=tokenizer_in_channels,
                image_size=image_size,
                attn_implementation=attn_implementation,
                dropout=tokenizer_dropout,
                latent_pos_embed=latent_pos_embed,
                compressor_num_layers=compressor_num_layers,
                compressor_num_heads=compressor_num_heads,
                compressor_mlp_ratio=compressor_mlp_ratio,
                compressor_dropout=compressor_dropout,
                compressor_pre_norm=compressor_pre_norm,
                compressor_type=compressor_type,
                **residual_tokenizer_extra_kwargs,
            )
        else:
            # Initialize from scratch
            self.residual_tokenizer = ResidualTokenizer(
                hidden_dim=hidden_dim,
                num_layers=tokenizer_num_layers,
                num_heads=tokenizer_num_heads,
                mlp_ratio=tokenizer_mlp_ratio,
                num_latent_tokens=num_latent_tokens,
                num_patch_tokens=self.num_patches,
                patch_size=patch_size,
                image_size=image_size,
                in_channels=tokenizer_in_channels,
                attn_implementation=attn_implementation,
                dropout=tokenizer_dropout,
                latent_pos_embed=latent_pos_embed,
                compressor_num_layers=compressor_num_layers,
                compressor_num_heads=compressor_num_heads,
                compressor_mlp_ratio=compressor_mlp_ratio,
                compressor_dropout=compressor_dropout,
                compressor_pre_norm=compressor_pre_norm,
                compressor_type=compressor_type,
                **residual_tokenizer_extra_kwargs,
            )

        # 4. Time embedding
        self.time_embedding = get_time_embedding(
            embedding_type=time_embedding_type,
            hidden_dim=hidden_dim,
            max_seq_len=max_residual_frames,
        )
        self.length_embedding: Optional[nn.Embedding] = None
        if self.time_embedding_use_length:
            self.length_embedding = nn.Embedding(max_residual_frames + 1, hidden_dim)
            nn.init.trunc_normal_(self.length_embedding.weight, std=0.02)

        # 5. Reconstruction Module (重建模块)
        if reconstruction_type == "cross_attention":
            self.reconstruction_module = CrossAttentionReconstructionModule(
                hidden_dim=hidden_dim,
                num_layers=reconstruction_num_layers,
                num_heads=reconstruction_num_heads,
                mlp_ratio=reconstruction_mlp_ratio,
                dropout=reconstruction_dropout,
                attn_implementation=attn_implementation,
                pre_norm=reconstruction_pre_norm,
            )
        elif reconstruction_type == "encoder":
            self.reconstruction_module = SelfAttentionReconstructionModule(
                hidden_dim=hidden_dim,
                num_layers=reconstruction_num_layers,
                num_heads=reconstruction_num_heads,
                mlp_ratio=reconstruction_mlp_ratio,
                dropout=reconstruction_dropout,
                attn_implementation=attn_implementation,
                pre_norm=reconstruction_pre_norm,
                masked_attn_split_index=self.num_patches if reconstruction_masked_learnable else None,
            )
        else:
            raise ValueError(f"Unsupported reconstruction_type: {reconstruction_type}")

        # Optional learnable queries for reconstruction
        self.reconstruction_query_tokens: Optional[nn.Parameter] = None
        if self.reconstruction_query_source == "learnable":
            self.reconstruction_query_tokens = nn.Parameter(
                torch.empty(1, self.num_patches, hidden_dim)
            )
            nn.init.trunc_normal_(self.reconstruction_query_tokens, std=0.02)
        self.deepstack_query_tokens: Optional[nn.ParameterDict] = None
        if self.deepstack_enabled and self.reconstruction_query_source == "learnable":
            self.deepstack_query_tokens = nn.ParameterDict()
            for layer_idx in self.deepstack_layers:
                token = nn.Parameter(torch.empty(1, self.num_patches, hidden_dim))
                nn.init.trunc_normal_(token, std=0.02)
                self.deepstack_query_tokens[str(layer_idx)] = token

        # 6. Optional DeepStack Reconstruction Modules and intermediate norms (Qwen3-VL only)
        self.deepstack_reconstruction_modules: Optional[nn.ModuleDict] = None
        self.deepstack_intermediate_norms: Optional[nn.ModuleDict] = None
        if self.deepstack_enabled:
            self.deepstack_reconstruction_modules = nn.ModuleDict()
            for layer_idx, num_layers in zip(
                self.deepstack_layers, self.deepstack_reconstruction_layers
            ):
                key = str(layer_idx)
                if reconstruction_type == "cross_attention":
                    self.deepstack_reconstruction_modules[key] = CrossAttentionReconstructionModule(
                        hidden_dim=hidden_dim,
                        num_layers=num_layers,
                        num_heads=reconstruction_num_heads,
                        mlp_ratio=reconstruction_mlp_ratio,
                        dropout=reconstruction_dropout,
                        attn_implementation=attn_implementation,
                        pre_norm=reconstruction_pre_norm,
                    )
                else:
                    self.deepstack_reconstruction_modules[key] = SelfAttentionReconstructionModule(
                        hidden_dim=hidden_dim,
                        num_layers=num_layers,
                        num_heads=reconstruction_num_heads,
                        mlp_ratio=reconstruction_mlp_ratio,
                        dropout=reconstruction_dropout,
                        attn_implementation=attn_implementation,
                        pre_norm=reconstruction_pre_norm,
                        masked_attn_split_index=self.num_patches if reconstruction_masked_learnable else None,
                    )

            if self.deepstack_apply_intermediate_ln:
                self.deepstack_intermediate_norms = nn.ModuleDict(
                    {str(layer_idx): nn.LayerNorm(hidden_dim, eps=1e-6) for layer_idx in self.deepstack_layers}
                )
                if self.deepstack_ln_init == "pretrained_merger":
                    self._init_deepstack_norms_from_pretrained()
                elif self.deepstack_ln_init == "default":
                    for ln in self.deepstack_intermediate_norms.values():
                        nn.init.ones_(ln.weight)
                        nn.init.zeros_(ln.bias)
            if self.deepstack_intermediate_norms is not None and not self.deepstack_ln_trainable:
                for param in self.deepstack_intermediate_norms.parameters():
                    param.requires_grad = False

        # 7. Optional MV adapter (for SAM-style, applied to residual tokens)
        self.mv_adapter: Optional[MVAdapterBase] = None
        if use_mv_adapter and mv_adapter_type == "sam_style":
            self.mv_adapter = SAMStyleAdapter(
                hidden_dim=hidden_dim,
                patch_size=patch_size,
                mv_normalize=mv_normalize,
            )

        # Optional final LN control for Qwen3-VL
        if self.deepstack_enabled and self.deepstack_apply_final_ln and not self.merger_align_enabled:
            self._configure_qwen3vl_final_norm()

        # Store config for logging

        logger.info(
            f"VCVUModel initialized:\n"
            f"  - Encoder: {encoder_name} ({encoder_type})\n"
            f"  - Hidden dim: {hidden_dim}\n"
            f"  - Patches: {self.num_patches} ({image_size//patch_size}x{image_size//patch_size})\n"
            f"  - Latent tokens: {num_latent_tokens}\n"
            f"  - Compressor layers: {compressor_num_layers}\n"
            f"  - Compressor type: {compressor_type}\n"
            f"  - Masked attention backend: {self.masked_attn_implementation if encoder_type == 'qwen3vl' else 'n/a'}\n"
            f"  - Reconstruction type: {reconstruction_type}\n"
            f"  - Reconstruction layers: {reconstruction_num_layers}\n"
            f"  - Reconstruction empty KV: {reconstruction_use_empty_kv}\n"
            f"  - Reconstruction positional KV only: {reconstruction_use_positional_kv_only}\n"
            f"  - Reconstruction query source: {reconstruction_query_source}\n"
            f"  - Reconstruction masked learnable: {reconstruction_masked_learnable}\n"
            f"  - Time length embedding: {time_embedding_use_length}\n"
            f"  - DeepStack Alignment enabled: {self.deepstack_enabled}\n"
            f"  - DeepStack layers: {self.deepstack_layers if self.deepstack_enabled else 'n/a'}\n"
            f"  - DeepStack recon layers: {self.deepstack_reconstruction_layers if self.deepstack_enabled else 'n/a'}\n"
            f"  - DeepStack final LN: {self.deepstack_apply_final_ln if self.deepstack_enabled else 'n/a'}\n"
            f"  - DeepStack intermediate LN: {self.deepstack_apply_intermediate_ln if self.deepstack_enabled else 'n/a'}\n"
            f"  - DeepStack intermediate LN trainable: {self.deepstack_ln_trainable if self.deepstack_enabled else 'n/a'}\n"
            f"  - DeepStack intermediate LN init: {self.deepstack_ln_init if self.deepstack_enabled else 'n/a'}\n"
            f"  - DeepStack final LN trainable: {self.deepstack_final_ln_trainable if self.deepstack_enabled else 'n/a'}\n"
            f"  - DeepStack final LN init: {self.deepstack_final_ln_init if self.deepstack_enabled else 'n/a'}\n"
            f"  - Merger Alignment: {self.merger_align_enabled}\n"
            f"  - Teacher merger frozen: {self.merger_align_freeze_merger}\n"
            f"  - Residual merger trainable: {self.merger_align_train_residual_merger}"
        )

    def train(self, mode: bool = True) -> "VCVUModel":
        """Keep frozen encoders in eval mode even during training."""
        super().train(mode)
        if mode:
            # Encoders are frozen; ensure they stay in eval() to avoid dropout/BN updates.
            self.ref_encoder.eval()
            if self.target_encoder is not self.ref_encoder:
                self.target_encoder.eval()
            logger.info(
                "Encoder modes: ref_encoder=eval, target_encoder="
                f"{'eval' if self.target_encoder is not None else 'n/a'}"
            )
        return self

    @classmethod
    def from_config(cls, cfg: DictConfig) -> "VCVUModel":
        """
        Create VCVUModel from Hydra config.

        Args:
            cfg: Hydra configuration object

        Returns:
            Initialized VCVUModel
        """
        masked_attn_implementation = cfg.model.get("masked_attn_implementation", "eager")
        if masked_attn_implementation == "auto":
            logger.info(
                "cfg.model.masked_attn_implementation=auto is kept only for backward compatibility; "
                "defaulting to eager (PyTorch SDPA)."
            )
            masked_attn_implementation = "eager"

        return cls(
            # Encoder config
            encoder_name=cfg.model.encoder.name,
            encoder_type=cfg.model.encoder.type,
            encoder_pretrained=cfg.model.encoder.get("pretrained", None),
            image_size=cfg.model.encoder.image_size,
            patch_size=cfg.model.encoder.patch_size,
            attn_implementation=cfg.model.get("attn_implementation", "flash_attention_2"),
            masked_attn_implementation=masked_attn_implementation,
            freeze_ref_encoder=cfg.model.encoder.freeze_ref_encoder,
            freeze_target_encoder=cfg.model.encoder.freeze_target_encoder,
            # Residual Tokenizer config
            num_latent_tokens=cfg.model.residual_tokenizer.num_latent_tokens,
            tokenizer_num_layers=cfg.model.residual_tokenizer.get("num_layers", 12),
            tokenizer_num_heads=cfg.model.residual_tokenizer.get("num_heads", 16),
            tokenizer_mlp_ratio=cfg.model.residual_tokenizer.get("mlp_ratio", 4.0),
            tokenizer_in_channels=cfg.model.residual_tokenizer.get("in_channels", 3),
            tokenizer_dropout=cfg.model.residual_tokenizer.get("dropout", 0.0),
            latent_pos_embed=cfg.model.residual_tokenizer.latent_pos_embed,
            compressor_num_layers=cfg.model.residual_tokenizer.get("compressor_num_layers", 2),
            compressor_num_heads=cfg.model.residual_tokenizer.get("compressor_num_heads", 16),
            compressor_mlp_ratio=cfg.model.residual_tokenizer.get("compressor_mlp_ratio", 4.0),
            compressor_dropout=cfg.model.residual_tokenizer.get("compressor_dropout", 0.1),
            compressor_pre_norm=cfg.model.residual_tokenizer.get("compressor_pre_norm", True),
            compressor_type=cfg.model.residual_tokenizer.get("compressor_type", "query"),
            tokenizer_init_from_pretrained=cfg.model.residual_tokenizer.get("init_from_pretrained", False),
            tokenizer_pretrained_name=cfg.model.residual_tokenizer.get("pretrained_name", None),
            # Time embedding config
            time_embedding_type=cfg.model.time_embedding.type,
            max_residual_frames=cfg.model.time_embedding.max_seq_len,
            # Reconstruction Module config
            reconstruction_type=cfg.model.reconstruction_module.get("type", "cross_attention"),
            reconstruction_num_layers=cfg.model.reconstruction_module.num_layers,
            reconstruction_num_heads=cfg.model.reconstruction_module.num_heads,
            reconstruction_mlp_ratio=cfg.model.reconstruction_module.get("mlp_ratio", 4.0),
            reconstruction_dropout=cfg.model.reconstruction_module.dropout,
            reconstruction_pre_norm=cfg.model.reconstruction_module.pre_norm,
            reconstruction_use_empty_kv=cfg.model.reconstruction_module.get("use_empty_kv", False),
            reconstruction_use_positional_kv_only=cfg.model.reconstruction_module.get("use_positional_kv_only", False),
            reconstruction_query_source=cfg.model.reconstruction_module.get("query_source", "ref_tokens"),
            reconstruction_masked_learnable=cfg.model.reconstruction_module.get("masked_learnable", False),
            # MV adapter config
            use_mv_adapter=cfg.model.mv_adapter.get("enabled", False),
            mv_adapter_type=cfg.model.mv_adapter.type,
            mv_normalize=cfg.model.mv_adapter.mv_normalize,
            # Time embedding extras
            time_embedding_use_length=cfg.model.time_embedding.get("use_length_embedding", False),
            deepstack_enabled=cfg.model.get("deepstack", {}).get("enabled", False),
            deepstack_layers=cfg.model.get("deepstack", {}).get("layers", None),
            deepstack_reconstruction_layers=cfg.model.get("deepstack", {}).get(
                "reconstruction_layers", None
            ),
            deepstack_apply_final_ln=cfg.model.get("deepstack", {}).get("apply_final_ln", True),
            deepstack_apply_intermediate_ln=cfg.model.get("deepstack", {}).get("apply_intermediate_ln", False),
            deepstack_ln_trainable=cfg.model.get("deepstack", {}).get("ln_trainable", False),
            deepstack_ln_init=cfg.model.get("deepstack", {}).get("ln_init", "pretrained_merger"),
            deepstack_final_ln_trainable=cfg.model.get("deepstack", {}).get("final_ln_trainable", False),
            deepstack_final_ln_init=cfg.model.get("deepstack", {}).get("final_ln_init", "default"),
            merger_align_enabled=cfg.model.get("merger_align", {}).get("enabled", False),
            merger_align_freeze_merger=cfg.model.get("merger_align", {}).get("freeze_merger", True),
            merger_align_train_residual_merger=cfg.model.get("merger_align", {}).get(
                "train_residual_merger", False
            ),
        )

    def _get_qwen3vl_final_norm(self) -> Optional[nn.LayerNorm]:
        if self.encoder_type != "qwen3vl":
            return None
        if not hasattr(self.ref_encoder, "model") or self.ref_encoder.model is None:
            return None
        vision_encoder = self.ref_encoder.model
        if not hasattr(vision_encoder, "model") or vision_encoder.model is None:
            return None
        return getattr(vision_encoder.model, "norm", None)

    def _get_qwen3vl_merger(self):
        if self.encoder_type != "qwen3vl":
            return None
        if not hasattr(self.ref_encoder, "model") or self.ref_encoder.model is None:
            return None
        merger = self.ref_encoder.model
        if not hasattr(merger, "merge_tokens"):
            return None
        return merger

    def _set_residual_merger_trainable(self, trainable: bool) -> None:
        if self.res_merger is None:
            return
        for param in self.res_merger.merger.parameters():
            param.requires_grad = trainable
        deepstack_trainable = trainable and self.deepstack_enabled
        for param in self.res_merger.deepstack_merger_list.parameters():
            param.requires_grad = deepstack_trainable
        if not trainable:
            self.res_merger.merger.eval()
        if not deepstack_trainable:
            self.res_merger.deepstack_merger_list.eval()
        logger.info(
            "Configured residual Qwen3-VL mergers: "
            f"main_trainable={trainable}, deepstack_trainable={deepstack_trainable}"
        )

    def _merge_tokens(
        self,
        tokens: torch.Tensor,
        layer_idx: Optional[int] = None,
        no_grad: bool = False,
        use_residual_merger: bool = False,
    ) -> torch.Tensor:
        merger = self.res_merger if use_residual_merger else self._get_qwen3vl_merger()
        if merger is None:
            raise ValueError("Qwen3-VL merger not available.")
        if no_grad:
            with torch.no_grad():
                return merger.merge_tokens(tokens, layer_idx=layer_idx)
        return merger.merge_tokens(tokens, layer_idx=layer_idx)

    def _configure_qwen3vl_final_norm(self) -> None:
        final_norm = self._get_qwen3vl_final_norm()
        if final_norm is None:
            logger.warning("Qwen3-VL final LayerNorm not found; skipping final LN config.")
            return

        if self.deepstack_final_ln_init == "default":
            nn.init.ones_(final_norm.weight)
            nn.init.zeros_(final_norm.bias)
            logger.info("Initialized Qwen3-VL final LayerNorm with default init.")

        if self.deepstack_final_ln_trainable:
            for param in final_norm.parameters():
                param.requires_grad = True
            logger.info("Qwen3-VL final LayerNorm set to trainable.")

    def _reduce_deepstack_norm(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        hidden_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if weight.numel() == hidden_dim:
            return weight, bias
        if weight.numel() % hidden_dim != 0:
            raise ValueError(
                f"DeepStack norm size mismatch: {weight.numel()} vs hidden_dim={hidden_dim}"
            )
        group = weight.numel() // hidden_dim
        weight = weight.view(group, hidden_dim).mean(dim=0)
        bias = bias.view(group, hidden_dim).mean(dim=0)
        return weight, bias

    def _init_deepstack_norms_from_pretrained(self) -> None:
        if self.encoder_type != "qwen3vl":
            logger.warning("DeepStack norm init requested for non-qwen3vl encoder; skipping.")
            return
        if self.deepstack_intermediate_norms is None:
            return

        import json
        import os
        from safetensors.torch import load_file

        config_path = os.path.join(self.encoder_name, "config.json")
        index_path = os.path.join(self.encoder_name, "model.safetensors.index.json")
        if not os.path.exists(config_path) or not os.path.exists(index_path):
            logger.warning("Qwen3-VL config or index file not found; skipping deepstack norm init.")
            return

        with open(config_path, "r") as f:
            config = json.load(f)
        vision_config = config.get("vision_config", {})
        deepstack_visual_indexes = vision_config.get("deepstack_visual_indexes", [])

        with open(index_path, "r") as f:
            weight_map = json.load(f).get("weight_map", {})

        # Map requested layers to deepstack merger indices
        layer_to_merger = {}
        for layer_idx in self.deepstack_layers:
            if layer_idx in deepstack_visual_indexes:
                layer_to_merger[layer_idx] = deepstack_visual_indexes.index(layer_idx)
            else:
                logger.warning(
                    f"Layer {layer_idx} not in Qwen3-VL deepstack_visual_indexes; "
                    "using default LN init."
                )

        # Collect needed parameter names by shard
        shard_to_names: Dict[str, List[str]] = {}
        for layer_idx, merger_idx in layer_to_merger.items():
            weight_name = f"model.visual.deepstack_merger_list.{merger_idx}.norm.weight"
            bias_name = f"model.visual.deepstack_merger_list.{merger_idx}.norm.bias"
            for name in (weight_name, bias_name):
                shard = weight_map.get(name)
                if shard is None:
                    logger.warning(f"Missing {name} in weight map; using default LN init.")
                    continue
                shard_to_names.setdefault(shard, []).append(name)

        loaded = {}
        for shard, names in shard_to_names.items():
            shard_path = os.path.join(self.encoder_name, shard)
            tensors = load_file(shard_path)
            for name in names:
                if name in tensors:
                    loaded[name] = tensors[name]

        for layer_idx, merger_idx in layer_to_merger.items():
            key = str(layer_idx)
            if key not in self.deepstack_intermediate_norms:
                continue
            weight_name = f"model.visual.deepstack_merger_list.{merger_idx}.norm.weight"
            bias_name = f"model.visual.deepstack_merger_list.{merger_idx}.norm.bias"
            if weight_name not in loaded or bias_name not in loaded:
                logger.warning(
                    f"Missing deepstack norm tensors for layer {layer_idx}; using default init."
                )
                continue
            weight, bias = loaded[weight_name], loaded[bias_name]
            weight, bias = self._reduce_deepstack_norm(weight, bias, self.hidden_dim)
            ln = self.deepstack_intermediate_norms[key]
            ln.weight.data.copy_(weight)
            ln.bias.data.copy_(bias)
            logger.info(f"Initialized deepstack LN for layer {layer_idx} from pretrained weights.")

    def _apply_time_embedding_to_tokens(
        self,
        tokens: torch.Tensor,
        time_indices: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, N = tokens.shape[:2]
        if time_indices is None:
            time_indices = torch.arange(N, device=tokens.device)
            time_indices = time_indices.unsqueeze(0).expand(B, -1)
        time_indices_expanded = time_indices.unsqueeze(-1).expand(
            B, N, tokens.shape[2]
        ).reshape(B, -1)
        tokens = tokens.reshape(B, -1, self.hidden_dim)
        tokens = self.time_embedding(tokens, time_indices_expanded)
        return tokens

    def _get_learnable_queries(
        self,
        batch_size: int,
        query_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tokens = query_tokens if query_tokens is not None else self.reconstruction_query_tokens
        if tokens is None:
            raise ValueError("Learnable query tokens are not initialized.")
        return tokens.expand(batch_size, -1, -1)

    def _build_reconstruction_kv(
        self,
        ref_tokens: torch.Tensor,
        residual_tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        kv_tokens = torch.cat([ref_tokens, residual_tokens], dim=1)
        kv_padding_mask = None
        if key_padding_mask is not None:
            pad_ref = torch.zeros(
                ref_tokens.size(0),
                ref_tokens.size(1),
                dtype=torch.bool,
                device=ref_tokens.device,
            )
            kv_padding_mask = torch.cat([pad_ref, key_padding_mask], dim=1)
        return kv_tokens, kv_padding_mask

    def _build_masked_learnable_attn_mask(
        self,
        num_learnable: int,
        num_ref: int,
        num_residual: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        total_len = num_learnable + num_ref + num_residual
        if num_learnable == 0 or total_len == 0:
            return None
        attn_mask = torch.zeros(total_len, total_len, dtype=torch.bool, device=device)
        attn_mask[num_learnable:, :num_learnable] = True
        return attn_mask

    def _reconstruct_with(
        self,
        reconstruction_module: nn.Module,
        ref_tokens: torch.Tensor,
        residual_tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        query_tokens: Optional[torch.Tensor] = None,
        kv_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.reconstruction_type == "cross_attention":
            query = query_tokens if query_tokens is not None else ref_tokens
            key_value = kv_tokens if kv_tokens is not None else residual_tokens
            return reconstruction_module(query, key_value, key_padding_mask=key_padding_mask)

        tokens = torch.cat([ref_tokens, residual_tokens], dim=1)
        combined_padding_mask = None
        if key_padding_mask is not None:
            pad_ref = torch.zeros(
                ref_tokens.size(0),
                ref_tokens.size(1),
                dtype=torch.bool,
                device=ref_tokens.device,
            )
            combined_padding_mask = torch.cat([pad_ref, key_padding_mask], dim=1)

        encoded = reconstruction_module(tokens, key_padding_mask=combined_padding_mask)
        return encoded[:, : ref_tokens.size(1), :]

    def _reconstruct_with_masked_learnable_encoder(
        self,
        reconstruction_module: nn.Module,
        ref_tokens: torch.Tensor,
        residual_tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        query_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        learnable_tokens = self._get_learnable_queries(ref_tokens.size(0), query_tokens)
        tokens = torch.cat([learnable_tokens, ref_tokens, residual_tokens], dim=1)

        combined_padding_mask = None
        if key_padding_mask is not None:
            pad_learnable = torch.zeros(
                ref_tokens.size(0),
                learnable_tokens.size(1),
                dtype=torch.bool,
                device=ref_tokens.device,
            )
            pad_ref = torch.zeros(
                ref_tokens.size(0),
                ref_tokens.size(1),
                dtype=torch.bool,
                device=ref_tokens.device,
            )
            combined_padding_mask = torch.cat(
                [pad_learnable, pad_ref, key_padding_mask], dim=1
            )

        attn_mask = self._build_masked_learnable_attn_mask(
            learnable_tokens.size(1),
            ref_tokens.size(1),
            residual_tokens.size(1),
            device=ref_tokens.device,
        )
        encoded = reconstruction_module(
            tokens,
            attn_mask=attn_mask,
            key_padding_mask=combined_padding_mask,
        )
        return encoded[:, : learnable_tokens.size(1), :]

    def _reconstruct_tokens(
        self,
        reconstruction_module: nn.Module,
        ref_tokens: torch.Tensor,
        residual_tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        query_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            self.reconstruction_type == "encoder"
            and self.reconstruction_query_source == "learnable"
        ):
            return self._reconstruct_with_masked_learnable_encoder(
                reconstruction_module,
                ref_tokens,
                residual_tokens,
                key_padding_mask=key_padding_mask,
                query_tokens=query_tokens,
            )

        if self.reconstruction_type == "cross_attention" and self.reconstruction_query_source == "learnable":
            query_tokens = self._get_learnable_queries(ref_tokens.size(0), query_tokens)
            kv_tokens, kv_padding_mask = self._build_reconstruction_kv(
                ref_tokens,
                residual_tokens,
                key_padding_mask,
            )
            return self._reconstruct_with(
                reconstruction_module,
                ref_tokens,
                residual_tokens,
                key_padding_mask=kv_padding_mask,
                query_tokens=query_tokens,
                kv_tokens=kv_tokens,
            )

        return self._reconstruct_with(
            reconstruction_module,
            ref_tokens,
            residual_tokens,
            key_padding_mask,
        )

    def _build_positional_kv(
        self,
        residual_frames: torch.Tensor,
        time_indices: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Build K/V tokens from time (and optional length) embeddings only.

        Args:
            residual_frames: Residual frames of shape (B, N, C, H, W)
            time_indices: Optional time indices of shape (B, N) or (N,)
            padding_mask: Optional padding mask of shape (B, N), True for padded positions

        Returns:
            Tuple of:
            - Positional-only tokens of shape (B, N*num_latent_tokens, hidden_dim)
            - Expanded padding mask of shape (B, N*num_latent_tokens) or None
        """
        B, N = residual_frames.shape[:2]

        if time_indices is None:
            time_indices = torch.arange(N, device=residual_frames.device)
        if time_indices.dim() == 1:
            time_indices = time_indices.unsqueeze(0).expand(B, -1)

        time_indices_expanded = time_indices.unsqueeze(-1).expand(
            B, N, self.num_latent_tokens
        ).reshape(B, -1)

        residual_tokens = residual_frames.new_zeros(
            B, N * self.num_latent_tokens, self.hidden_dim
        )
        residual_tokens = self.time_embedding(residual_tokens, time_indices_expanded)

        if self.time_embedding_use_length and self.length_embedding is not None:
            if padding_mask is None:
                lengths = torch.full(
                    (B,),
                    N,
                    device=residual_frames.device,
                    dtype=torch.long,
                )
            else:
                lengths = (~padding_mask).sum(dim=1).to(torch.long)
            max_len = self.time_embedding.max_seq_len
            lengths = torch.clamp(lengths, min=0, max=max_len)
            length_embed = self.length_embedding(lengths)
            residual_tokens = residual_tokens + length_embed.unsqueeze(1)

        expanded_padding_mask = None
        if padding_mask is not None:
            expanded_padding_mask = padding_mask.unsqueeze(-1).expand(
                B, N, self.num_latent_tokens
            ).reshape(B, -1)

        return residual_tokens, expanded_padding_mask

    def encode_reference(
        self,
        ref_frame: torch.Tensor,
        apply_final_norm: bool = True,
    ) -> torch.Tensor:
        """
        Encode reference frame using Reference Frame Encoder (参考帧编码器).

        Args:
            ref_frame: Reference frame of shape (B, 3, H, W)

        Returns:
            Reference tokens of shape (B, num_patches, hidden_dim)
        """
        with torch.no_grad():
            ref_tokens = self.ref_encoder(ref_frame, apply_final_norm=apply_final_norm)
        return ref_tokens

    def encode_target(
        self,
        target_frame: torch.Tensor,
        apply_final_norm: bool = True,
    ) -> torch.Tensor:
        """
        Encode target frame using Target Frame Encoder (目标帧编码器) for loss computation.

        Args:
            target_frame: Target frame of shape (B, 3, H, W)

        Returns:
            Target tokens of shape (B, num_patches, hidden_dim)
        """
        with torch.no_grad():
            target_tokens = self.target_encoder(target_frame, apply_final_norm=apply_final_norm)
        return target_tokens

    def tokenize_residuals(
        self,
        residual_frames: torch.Tensor,
        motion_vectors: Optional[torch.Tensor] = None,
        time_indices: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        use_batched: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Tokenize residual frames using Residual Tokenizer (残差分词器).

        Args:
            residual_frames: Residual frames of shape (B, N, C, H, W)
                where N is the number of residual frames (may be padded)
            motion_vectors: Optional MV of shape (B, N, 2, H, W)
            time_indices: Optional time indices of shape (B, N) or (N,)
            padding_mask: Optional padding mask of shape (B, N), True for padded positions
            use_batched: Whether to tokenize residual frames in a single batched forward
                by flattening (B, N, ...) -> (B*N, ...). When False, uses a per-frame
                Python loop (useful for debugging/verification).

        Returns:
            Tuple of:
            - Residual tokens of shape (B, N*num_latent_tokens, hidden_dim)
            - Expanded padding mask of shape (B, N*num_latent_tokens) or None
        """
        B, N, C, H, W = residual_frames.shape

        if not use_batched:
            # Process each residual frame (debug/verification path)
            all_residual_tokens = []

            for i in range(N):
                frame = residual_frames[:, i]  # (B, C, H, W)
                mv = motion_vectors[:, i] if motion_vectors is not None else None
                tokens = self.residual_tokenizer(frame, mv)

                if self.mv_adapter is not None and mv is not None:
                    mv_embed = self.mv_adapter(None, mv)
                    tokens = tokens + mv_embed.mean(dim=1, keepdim=True).expand_as(tokens)

                all_residual_tokens.append(tokens)

            residual_tokens = torch.stack(all_residual_tokens, dim=1)
        else:
            # Batched path: (B, N, ...) -> (B*N, ...)
            frames_flat = residual_frames.reshape(B * N, C, H, W)
            mv_flat = None
            if motion_vectors is not None:
                mv_flat = motion_vectors.reshape(B * N, 2, H, W)

            tokens_flat = self.residual_tokenizer(frames_flat, mv_flat)

            if self.mv_adapter is not None and mv_flat is not None:
                mv_embed = self.mv_adapter(None, mv_flat)
                tokens_flat = tokens_flat + mv_embed.mean(dim=1, keepdim=True).expand_as(
                    tokens_flat
                )

            num_latent_tokens = tokens_flat.size(1)
            residual_tokens = tokens_flat.reshape(B, N, num_latent_tokens, -1)

        # Apply time embedding
        if time_indices is not None and time_indices.dim() == 1:
            time_indices = time_indices.unsqueeze(0).expand(B, -1)
        residual_tokens = self._apply_time_embedding_to_tokens(residual_tokens, time_indices)

        # Expand padding mask to match query tokens
        expanded_padding_mask = None
        if padding_mask is not None:
            expanded_padding_mask = padding_mask.unsqueeze(-1).expand(
                B, N, residual_tokens.size(1) // N
            ).reshape(B, -1)

        return residual_tokens, expanded_padding_mask

    def tokenize_residuals_with_intermediates(
        self,
        residual_frames: torch.Tensor,
        motion_vectors: Optional[torch.Tensor] = None,
        time_indices: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        use_batched: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[int, torch.Tensor]]:
        """
        Tokenize residual frames and return DeepStack intermediate tokens.

        Returns:
            Tuple of:
            - Residual tokens of shape (B, N*num_latent_tokens, hidden_dim)
            - Expanded padding mask of shape (B, N*num_latent_tokens) or None
            - Dict of {layer_idx: residual tokens} for intermediate layers
        """
        if not self.deepstack_layers:
            raise ValueError("DeepStack layers are not configured.")
        B, N, C, H, W = residual_frames.shape

        if not use_batched:
            all_residual_tokens: List[torch.Tensor] = []
            all_intermediate_tokens: Dict[int, List[torch.Tensor]] = {
                layer_idx: [] for layer_idx in self.deepstack_layers
            }

            for i in range(N):
                frame = residual_frames[:, i]
                mv = motion_vectors[:, i] if motion_vectors is not None else None

                tokens, intermediate = self.residual_tokenizer(
                    frame,
                    mv,
                    return_intermediate_layers=self.deepstack_layers,
                )

                if self.mv_adapter is not None and mv is not None:
                    mv_embed = self.mv_adapter(None, mv)
                    tokens = tokens + mv_embed.mean(dim=1, keepdim=True).expand_as(tokens)
                    for layer_idx in self.deepstack_layers:
                        intermediate[layer_idx] = intermediate[layer_idx] + mv_embed.mean(
                            dim=1, keepdim=True
                        ).expand_as(intermediate[layer_idx])

                all_residual_tokens.append(tokens)
                for layer_idx in self.deepstack_layers:
                    if layer_idx not in intermediate:
                        raise ValueError(
                            f"Missing intermediate tokens for layer {layer_idx}"
                        )
                    all_intermediate_tokens[layer_idx].append(intermediate[layer_idx])

            residual_tokens = torch.stack(all_residual_tokens, dim=1)
            residual_tokens = self._apply_time_embedding_to_tokens(residual_tokens, time_indices)

            expanded_padding_mask = None
            if padding_mask is not None:
                expanded_padding_mask = padding_mask.unsqueeze(-1).expand(
                    B, N, self.num_latent_tokens
                ).reshape(B, -1)

            intermediate_tokens = {}
            for layer_idx, token_list in all_intermediate_tokens.items():
                layer_tokens = torch.stack(token_list, dim=1)
                if (
                    self.deepstack_apply_intermediate_ln
                    and self.deepstack_intermediate_norms is not None
                ):
                    ln = self.deepstack_intermediate_norms[str(layer_idx)]
                    layer_tokens = ln(layer_tokens)
                layer_tokens = self._apply_time_embedding_to_tokens(layer_tokens, time_indices)
                intermediate_tokens[layer_idx] = layer_tokens
        else:
            frames_flat = residual_frames.reshape(B * N, C, H, W)
            mv_flat = None
            if motion_vectors is not None:
                mv_flat = motion_vectors.reshape(B * N, 2, H, W)

            tokens_flat, intermediate_flat = self.residual_tokenizer(
                frames_flat,
                mv_flat,
                return_intermediate_layers=self.deepstack_layers,
            )

            if self.mv_adapter is not None and mv_flat is not None:
                mv_embed = self.mv_adapter(None, mv_flat)
                mv_delta = mv_embed.mean(dim=1, keepdim=True)
                tokens_flat = tokens_flat + mv_delta.expand_as(tokens_flat)
                for layer_idx in self.deepstack_layers:
                    if layer_idx not in intermediate_flat:
                        raise ValueError(f"Missing intermediate tokens for layer {layer_idx}")
                    intermediate_flat[layer_idx] = intermediate_flat[layer_idx] + mv_delta.expand_as(
                        intermediate_flat[layer_idx]
                    )

            num_latent_tokens = tokens_flat.size(1)
            residual_tokens = tokens_flat.reshape(B, N, num_latent_tokens, -1)
            if time_indices is not None and time_indices.dim() == 1:
                time_indices = time_indices.unsqueeze(0).expand(B, -1)
            residual_tokens = self._apply_time_embedding_to_tokens(residual_tokens, time_indices)

            expanded_padding_mask = None
            if padding_mask is not None:
                expanded_padding_mask = padding_mask.unsqueeze(-1).expand(
                    B, N, num_latent_tokens
                ).reshape(B, -1)

            intermediate_tokens = {}
            for layer_idx in self.deepstack_layers:
                if layer_idx not in intermediate_flat:
                    raise ValueError(f"Missing intermediate tokens for layer {layer_idx}")
                layer_tokens = intermediate_flat[layer_idx].reshape(
                    B, N, num_latent_tokens, -1
                )
                if (
                    self.deepstack_apply_intermediate_ln
                    and self.deepstack_intermediate_norms is not None
                ):
                    ln = self.deepstack_intermediate_norms[str(layer_idx)]
                    layer_tokens = ln(layer_tokens)
                layer_tokens = self._apply_time_embedding_to_tokens(layer_tokens, time_indices)
                intermediate_tokens[layer_idx] = layer_tokens

        return residual_tokens, expanded_padding_mask, intermediate_tokens

    def reconstruct(
        self,
        ref_tokens: torch.Tensor,
        residual_tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Reconstruct target tokens using Reconstruction Module (重建模块).

        Args:
            ref_tokens: Reference tokens of shape (B, num_patches, hidden_dim)
            residual_tokens: Residual tokens of shape (B, N*num_latent_tokens, hidden_dim)
            key_padding_mask: Optional padding mask of shape (B, N*num_latent_tokens)

        Returns:
            Predicted target tokens of shape (B, num_patches, hidden_dim)
        """
        return self._reconstruct_tokens(
            self.reconstruction_module,
            ref_tokens,
            residual_tokens,
            key_padding_mask=key_padding_mask,
        )

    def forward(
        self,
        ref_frame: torch.Tensor,
        residual_frames: torch.Tensor,
        target_frame: Optional[torch.Tensor] = None,
        motion_vectors: Optional[torch.Tensor] = None,
        time_indices: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass.

        Args:
            ref_frame: Reference frame of shape (B, 3, H, W)
            residual_frames: Residual frames of shape (B, N, C, H, W)
            target_frame: Optional target frame for computing loss (B, 3, H, W)
            motion_vectors: Optional motion vectors of shape (B, N, 2, H, W)
            time_indices: Optional time indices
            padding_mask: Optional padding mask of shape (B, N), True for padded positions

        Returns:
            Dictionary containing:
            - pred_tokens: Predicted target tokens (B, num_patches, hidden_dim)
            - target_tokens: Target tokens if target_frame provided (B, num_patches, hidden_dim)
            - ref_tokens: Reference tokens (B, num_patches, hidden_dim)
            - residual_tokens: Tokenized residual tokens (B, N*R, hidden_dim)
            - pred_tokens_deepstack: Dict of intermediate predictions if DeepStack enabled
            - target_tokens_deepstack: Dict of intermediate targets if provided
            - ref_tokens_deepstack: Dict of intermediate reference tokens
            - residual_tokens_deepstack: Dict of intermediate residual tokens
        """
        ref_tokens_deepstack: Optional[Dict[int, torch.Tensor]] = None
        if self.deepstack_enabled:
            apply_final_norm = self.deepstack_apply_final_ln and not self.merger_align_enabled
            allow_grad = self.deepstack_final_ln_trainable and apply_final_norm
            if allow_grad:
                ref_outputs = self.ref_encoder(
                    ref_frame,
                    return_intermediate_layers=self.deepstack_layers,
                    apply_final_norm=apply_final_norm,
                )
            else:
                with torch.no_grad():
                    ref_outputs = self.ref_encoder(
                        ref_frame,
                        return_intermediate_layers=self.deepstack_layers,
                        apply_final_norm=apply_final_norm,
                    )
            ref_tokens, ref_tokens_deepstack = ref_outputs
            if self.deepstack_apply_intermediate_ln and ref_tokens_deepstack:
                for layer_idx, tokens in ref_tokens_deepstack.items():
                    ln = self.deepstack_intermediate_norms[str(layer_idx)]
                    ref_tokens_deepstack[layer_idx] = ln(tokens)
        else:
            # Encode reference frame
            ref_tokens = self.encode_reference(
                ref_frame,
                apply_final_norm=not self.merger_align_enabled,
            )

        # Tokenize residual frames (or skip when testing without K/V)
        if self.reconstruction_use_empty_kv:
            residual_tokens = ref_tokens.new_zeros(
                ref_tokens.size(0),
                0,
                self.hidden_dim,
            )
            expanded_padding_mask = None
        elif self.reconstruction_use_positional_kv_only:
            residual_tokens, expanded_padding_mask = self._build_positional_kv(
                residual_frames,
                time_indices=time_indices,
                padding_mask=padding_mask,
            )
        else:
            if self.deepstack_enabled:
                residual_tokens, expanded_padding_mask, residual_tokens_deepstack = (
                    self.tokenize_residuals_with_intermediates(
                        residual_frames,
                        motion_vectors=motion_vectors,
                        time_indices=time_indices,
                        padding_mask=padding_mask,
                    )
                )
            else:
                residual_tokens, expanded_padding_mask = self.tokenize_residuals(
                    residual_frames,
                    motion_vectors=motion_vectors,
                    time_indices=time_indices,
                    padding_mask=padding_mask,
                )

        # Reconstruct to predict target tokens
        pred_tokens = self.reconstruct(ref_tokens, residual_tokens, key_padding_mask=expanded_padding_mask)

        # Build output dict
        outputs = {
            "pred_tokens": pred_tokens,
            "ref_tokens": ref_tokens,
            "residual_tokens": residual_tokens,
        }

        # Encode target frame if provided (for loss computation)
        if target_frame is not None:
            if self.deepstack_enabled:
                apply_final_norm = self.deepstack_apply_final_ln and not self.merger_align_enabled
                allow_grad = self.deepstack_final_ln_trainable and apply_final_norm
                if allow_grad:
                    target_outputs = self.target_encoder(
                        target_frame,
                        return_intermediate_layers=self.deepstack_layers,
                        apply_final_norm=apply_final_norm,
                    )
                else:
                    with torch.no_grad():
                        target_outputs = self.target_encoder(
                            target_frame,
                            return_intermediate_layers=self.deepstack_layers,
                            apply_final_norm=apply_final_norm,
                        )
                target_tokens, target_tokens_deepstack = target_outputs
                if self.deepstack_apply_intermediate_ln and target_tokens_deepstack:
                    for layer_idx, tokens in target_tokens_deepstack.items():
                        ln = self.deepstack_intermediate_norms[str(layer_idx)]
                        target_tokens_deepstack[layer_idx] = ln(tokens)
                outputs["target_tokens_deepstack"] = target_tokens_deepstack
            else:
                target_tokens = self.encode_target(
                    target_frame,
                    apply_final_norm=not self.merger_align_enabled,
                )
            outputs["target_tokens"] = target_tokens

        if self.deepstack_enabled:
            pred_tokens_deepstack = {}
            for layer_idx in self.deepstack_layers:
                reconstruction_module = self.deepstack_reconstruction_modules[str(layer_idx)]
                query_tokens = None
                if self.deepstack_query_tokens is not None:
                    query_tokens = self.deepstack_query_tokens[str(layer_idx)]
                pred_tokens_deepstack[layer_idx] = self._reconstruct_tokens(
                    reconstruction_module,
                    ref_tokens_deepstack[layer_idx],
                    residual_tokens_deepstack[layer_idx],
                    key_padding_mask=expanded_padding_mask,
                    query_tokens=query_tokens,
                )
            outputs["pred_tokens_deepstack"] = pred_tokens_deepstack
            outputs["ref_tokens_deepstack"] = ref_tokens_deepstack
            outputs["residual_tokens_deepstack"] = residual_tokens_deepstack

        if self.merger_align_enabled:
            outputs["pred_tokens"] = self._merge_tokens(
                pred_tokens,
                use_residual_merger=True,
            )
            outputs["ref_tokens"] = self._merge_tokens(ref_tokens, no_grad=True)
            if "target_tokens" in outputs:
                outputs["target_tokens"] = self._merge_tokens(
                    outputs["target_tokens"], no_grad=True
                )

            if self.deepstack_enabled:
                merged_ref = {}
                merged_pred = {}
                merged_target = {}
                for layer_idx in self.deepstack_layers:
                    merged_ref[layer_idx] = self._merge_tokens(
                        ref_tokens_deepstack[layer_idx],
                        layer_idx=layer_idx,
                        no_grad=True,
                    )
                    merged_pred[layer_idx] = self._merge_tokens(
                        pred_tokens_deepstack[layer_idx],
                        layer_idx=layer_idx,
                        use_residual_merger=True,
                    )
                    target_tokens_deepstack = outputs.get("target_tokens_deepstack")
                    if target_tokens_deepstack and layer_idx in target_tokens_deepstack:
                        merged_target[layer_idx] = self._merge_tokens(
                            target_tokens_deepstack[layer_idx],
                            layer_idx=layer_idx,
                            no_grad=True,
                        )
                outputs["ref_tokens_deepstack"] = merged_ref
                outputs["pred_tokens_deepstack"] = merged_pred
                if merged_target:
                    outputs["target_tokens_deepstack"] = merged_target

        return outputs

    def get_trainable_parameters(self) -> List[nn.Parameter]:
        """Get list of trainable parameters."""
        params = []

        # Residual Tokenizer (always trainable)
        params.extend(self.residual_tokenizer.parameters())

        # Time embedding (always trainable)
        params.extend(self.time_embedding.parameters())

        # Reconstruction Module (always trainable)
        params.extend(self.reconstruction_module.parameters())
        if self.reconstruction_query_tokens is not None:
            params.append(self.reconstruction_query_tokens)

        # MV adapter if present
        if self.mv_adapter is not None:
            params.extend(self.mv_adapter.parameters())

        if self.deepstack_reconstruction_modules is not None:
            params.extend(self.deepstack_reconstruction_modules.parameters())

        if self.deepstack_query_tokens is not None:
            params.extend(self.deepstack_query_tokens.parameters())

        if self.deepstack_intermediate_norms is not None:
            params.extend(self.deepstack_intermediate_norms.parameters())

        if self.res_merger is not None:
            params.extend(self.res_merger.parameters())

        if self.deepstack_enabled and self.deepstack_final_ln_trainable and self.deepstack_apply_final_ln:
            final_norm = self._get_qwen3vl_final_norm()
            if final_norm is not None:
                params.extend(final_norm.parameters())

        return params

    def count_parameters(self) -> Dict[str, int]:
        """Count parameters by component."""
        def count(module):
            return sum(p.numel() for p in module.parameters())

        def count_trainable(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)

        stats = {
            "ref_encoder_total": count(self.ref_encoder),
            "ref_encoder_trainable": count_trainable(self.ref_encoder),
            "residual_tokenizer_total": count(self.residual_tokenizer),
            "residual_tokenizer_trainable": count_trainable(self.residual_tokenizer),
            "time_embedding_total": count(self.time_embedding),
            "reconstruction_module_total": count(self.reconstruction_module),
        }
        if self.res_merger is not None:
            stats["res_merger_total"] = count(self.res_merger)
            stats["res_merger_trainable"] = count_trainable(self.res_merger)
        if self.reconstruction_query_tokens is not None:
            stats["reconstruction_query_tokens_total"] = self.reconstruction_query_tokens.numel()

        if self.mv_adapter is not None:
            stats["mv_adapter_total"] = count(self.mv_adapter)
        if self.deepstack_reconstruction_modules is not None:
            stats["deepstack_reconstruction_modules_total"] = count(self.deepstack_reconstruction_modules)
        if self.deepstack_query_tokens is not None:
            stats["deepstack_query_tokens_total"] = sum(
                p.numel() for p in self.deepstack_query_tokens.parameters()
            )
        if self.deepstack_intermediate_norms is not None:
            stats["deepstack_intermediate_norms_total"] = count(self.deepstack_intermediate_norms)

        stats["total"] = sum(count(m) for m in self.children())
        stats["trainable"] = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )

        return stats

    def extra_repr(self) -> str:
        params = self.count_parameters()
        return (
            f"hidden_dim={self.hidden_dim}, "
            f"num_patches={self.num_patches}, "
            f"num_latent_tokens={self.num_latent_tokens}, "
            f"trainable_params={params['trainable']:,}"
        )


# Backward compatibility alias
ResidualEncoder = VCVUModel

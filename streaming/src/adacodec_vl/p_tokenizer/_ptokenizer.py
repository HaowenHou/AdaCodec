"""PTokenizer — the AdaCodec P-frame (residual) tokenizer, native & self-contained.

This is the residual encoder used for P-frames (I-frames go through the main Qwen3-VL
`visual` ViT). It composes three submodules — `residual_tokenizer` (5-channel residual+MV
ViT), `time_embedding` (learnable, intra-GOP position), `res_merger` (2x2 merger + deepstack)
— and reproduces `VLMVideoTokensScheme2Direct.encode_residuals` 1:1 (exposed here as `encode_pframe`,
since a P-frame carries both the RGB residual and the motion vectors).

The forward-path methods are copied verbatim from the vcvu implementation, with the
MV-adapter branches removed (mv_adapter is disabled in training) and the unused query-mode /
per-frame-merge helpers dropped. Numerical parity vs the vcvu package is the Phase 1 gate
(tests/test_p_tokenizer_parity.py). No hydra / no OmegaConf / no external vcvu package.
"""
from __future__ import annotations

import json
import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from ._vendored.qwen3vl_merger import Qwen3VLVisionTokenMerger
from ._vendored.residual_tokenizer import Qwen3VLResidualTokenizer
from ._vendored.time_embedding import LearnableTimeEmbedding


@dataclass(frozen=True)
class DeepStackSpec:
    layers: list[int]
    target_llm_layers: list[int]


class PTokenizer(nn.Module):
    """Residual (P-frame) tokenizer. See module docstring."""

    def __init__(
        self,
        *,
        residual_tokenizer: Qwen3VLResidualTokenizer,
        time_embedding: LearnableTimeEmbedding,
        res_merger: Qwen3VLVisionTokenMerger,
        deepstack: Optional[DeepStackSpec],
    ) -> None:
        super().__init__()
        self.residual_tokenizer = residual_tokenizer
        self.time_embedding = time_embedding
        self.res_merger = res_merger
        self.deepstack = deepstack
        if self.deepstack is not None and len(self.deepstack.layers) != 3:
            raise ValueError("DeepStack must have exactly 3 layers to match Qwen3-VL.")

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_qwen3vl_dir(
        cls,
        model_dir: str,
        *,
        num_latent_tokens: int = 64,
        image_size: int = 512,
        in_channels: int = 5,
        attn_implementation: str = "flash_attention_2",
        masked_attn_implementation: str = "eager",
        load_pretrained_backbone: bool = False,
    ) -> "PTokenizer":
        """Build with architecture from `model_dir`/config.json's vision_config.

        `load_pretrained_backbone=False` skips reading the base checkpoint's model.visual.*
        at init (the caller loads the full residual state dict, which overwrites it anyway).
        """
        with open(os.path.join(model_dir, "config.json")) as f:
            vc = json.load(f)["vision_config"]
        hidden_dim = int(vc["hidden_size"])
        residual_tokenizer = Qwen3VLResidualTokenizer(
            model_path=model_dir,
            num_latent_tokens=num_latent_tokens,
            image_size=image_size,
            in_channels=in_channels,
            attn_implementation=attn_implementation,
            masked_attn_implementation=masked_attn_implementation,
            dropout=0.0,
            latent_pos_embed=False,
            compressor_num_layers=4,
            compressor_num_heads=16,
            compressor_mlp_ratio=4.0,
            compressor_dropout=0.1,
            compressor_pre_norm=True,
            compressor_type="append",
            load_pretrained_backbone=load_pretrained_backbone,
        )
        time_embedding = LearnableTimeEmbedding(hidden_dim, max_seq_len=16)
        res_merger = Qwen3VLVisionTokenMerger(
            hidden_dim=hidden_dim,
            out_hidden_size=int(vc["out_hidden_size"]),
            spatial_merge_size=int(vc["spatial_merge_size"]),
            deepstack_visual_indexes=list(vc["deepstack_visual_indexes"]),
        )
        deepstack = DeepStackSpec(
            layers=list(vc["deepstack_visual_indexes"]), target_llm_layers=[0, 1, 2]
        )
        return cls(
            residual_tokenizer=residual_tokenizer,
            time_embedding=time_embedding,
            res_merger=res_merger,
            deepstack=deepstack,
        )

    @classmethod
    def from_config(cls, config) -> "PTokenizer":
        """Build from an AdaCodecConfig (config.vision_config + config.p_tokenizer), with
        NO disk/dir read and NO pretrained backbone load — weights are loaded afterwards by
        the model's load_weights. This is the vLLM/HF construction path."""
        vc = config.vision_config
        vc = vc.to_dict() if hasattr(vc, "to_dict") else dict(vc)
        pt = dict(config.p_tokenizer)
        te = pt.get("time_embedding", {"type": "learnable", "max_seq_len": 16})
        hidden_dim = int(vc["hidden_size"])
        residual_tokenizer = Qwen3VLResidualTokenizer(
            model_path=None,
            vision_config=vc,
            num_latent_tokens=int(pt["num_latent_tokens"]),
            image_size=int(pt.get("image_size", 512)),
            in_channels=int(pt.get("in_channels", 5)),
            attn_implementation=pt.get("attn_implementation", "flash_attention_2"),
            masked_attn_implementation=pt.get("masked_attn_implementation", "eager"),
            dropout=float(pt.get("dropout", 0.0)),
            latent_pos_embed=bool(pt.get("latent_pos_embed", False)),
            compressor_num_layers=int(pt.get("compressor_num_layers", 4)),
            compressor_num_heads=int(pt.get("compressor_num_heads", 16)),
            compressor_mlp_ratio=float(pt.get("compressor_mlp_ratio", 4.0)),
            compressor_dropout=float(pt.get("compressor_dropout", 0.1)),
            compressor_pre_norm=bool(pt.get("compressor_pre_norm", True)),
            compressor_type=pt.get("compressor_type", "append"),
            load_pretrained_backbone=False,
        )
        time_embedding = LearnableTimeEmbedding(hidden_dim, max_seq_len=int(te["max_seq_len"]))
        res_merger = Qwen3VLVisionTokenMerger(
            hidden_dim=hidden_dim,
            out_hidden_size=int(vc["out_hidden_size"]),
            spatial_merge_size=int(vc["spatial_merge_size"]),
            deepstack_visual_indexes=list(vc["deepstack_visual_indexes"]),
        )
        deepstack = DeepStackSpec(
            layers=list(vc["deepstack_visual_indexes"]), target_llm_layers=[0, 1, 2]
        )
        return cls(
            residual_tokenizer=residual_tokenizer,
            time_embedding=time_embedding,
            res_merger=res_merger,
            deepstack=deepstack,
        )

    # ------------------------------------------------------- copied forward core
    def _residual_feature_stack_is_frozen(self) -> bool:
        modules = [self.residual_tokenizer, self.time_embedding]
        return not any(p.requires_grad for m in modules for p in m.parameters())

    def _get_residual_chunk_ranges(
        self, total_frames: int, residual_chunk_size: int
    ) -> list[tuple[int, int]]:
        if total_frames <= 0:
            return []
        if residual_chunk_size <= 0 or total_frames <= residual_chunk_size:
            return [(0, total_frames)]
        return [
            (start, min(start + residual_chunk_size, total_frames))
            for start in range(0, total_frames, residual_chunk_size)
        ]

    def _resolve_flat_time_indices(
        self,
        *,
        total_pframes: int,
        residual_cu_seqlens: torch.LongTensor,
        time_indices: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        if time_indices is not None:
            if time_indices.dim() == 2 and time_indices.size(1) == 1:
                time_indices = time_indices.squeeze(1)
            if time_indices.dim() != 1 or int(time_indices.numel()) != total_pframes:
                raise ValueError(
                    "Expect time_indices as (total_pframes,) for flat residual inputs."
                )
            return time_indices.to(device=device)

        if residual_cu_seqlens.ndim != 1:
            raise ValueError("Expect residual_cu_seqlens as 1D tensor.")
        if residual_cu_seqlens.numel() < 1:
            raise ValueError("residual_cu_seqlens must be non-empty.")
        if int(residual_cu_seqlens[0].item()) != 0:
            raise ValueError("residual_cu_seqlens[0] must be 0.")

        cu = residual_cu_seqlens.to(device=device)
        if torch.any(cu[1:] < cu[:-1]):
            raise ValueError("residual_cu_seqlens must be non-decreasing.")
        if int(cu[-1].item()) != total_pframes:
            raise ValueError("residual_cu_seqlens[-1] must equal total_pframes.")

        lens = cu[1:] - cu[:-1]
        gop_ids = torch.repeat_interleave(
            torch.arange(lens.numel(), device=device), lens
        )
        if int(gop_ids.numel()) != total_pframes:
            raise ValueError("repeat_interleave produced mismatched total_pframes.")
        return torch.arange(total_pframes, device=device) - cu[gop_ids]

    def _tokenize_residuals_flat(
        self,
        pframes: torch.Tensor,
        motion_vectors: Optional[torch.Tensor],
        time_indices: Optional[torch.Tensor],
        residual_cu_seqlens: torch.LongTensor,
    ) -> torch.Tensor:
        if pframes.ndim != 4:
            raise ValueError("Expect pframes as (total_pframes, 3, H, W).")
        T, C, H, W = pframes.shape
        if motion_vectors is not None:
            if motion_vectors.ndim != 4:
                raise ValueError("Expect motion_vectors as (total_pframes, 2, H, W).")
            if motion_vectors.shape[0] != T:
                raise ValueError("motion_vectors batch mismatch with pframes.")
            if motion_vectors.shape[-2:] != (H, W):
                raise ValueError("motion_vectors spatial size mismatch with pframes.")

        tokens = self.residual_tokenizer(pframes, motion_vectors)
        tokens = self._apply_time_embedding_flat(
            tokens, residual_cu_seqlens=residual_cu_seqlens, time_indices=time_indices
        )
        return tokens

    def _tokenize_residuals_flat_chunked(
        self,
        pframes: torch.Tensor,
        motion_vectors: Optional[torch.Tensor],
        time_indices: Optional[torch.Tensor],
        residual_cu_seqlens: torch.LongTensor,
        *,
        residual_chunk_size: int,
    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        T = int(pframes.shape[0])
        if residual_chunk_size <= 0:
            tokens = self._tokenize_residuals_flat(
                pframes, motion_vectors, time_indices, residual_cu_seqlens
            )
            return tokens, [(0, T)] if T > 0 else []

        chunk_ranges = self._get_residual_chunk_ranges(T, residual_chunk_size)
        flat_time_indices = (
            self._resolve_flat_time_indices(
                total_pframes=T,
                residual_cu_seqlens=residual_cu_seqlens,
                time_indices=time_indices,
                device=pframes.device,
            )
            if T > 0
            else None
        )
        token_chunks: list[torch.Tensor] = []
        residual_stack_is_frozen = self._residual_feature_stack_is_frozen()
        for start, end in chunk_ranges:
            chunk_cu = residual_cu_seqlens.new_tensor([0, end - start])
            mv_chunk = motion_vectors[start:end] if motion_vectors is not None else None
            with (torch.no_grad() if residual_stack_is_frozen else nullcontext()):
                token_chunks.append(
                    self._tokenize_residuals_flat(
                        pframes[start:end],
                        mv_chunk,
                        flat_time_indices[start:end],
                        chunk_cu,
                    )
                )

        if not token_chunks:
            tokens = self._tokenize_residuals_flat(
                pframes, motion_vectors, time_indices, residual_cu_seqlens
            )
            return tokens, chunk_ranges
        return torch.cat(token_chunks, dim=0), chunk_ranges

    def _tokenize_residuals_with_intermediates_flat(
        self,
        pframes: torch.Tensor,
        motion_vectors: Optional[torch.Tensor],
        time_indices: Optional[torch.Tensor],
        residual_cu_seqlens: torch.LongTensor,
        *,
        deepstack_layers: list[int],
    ) -> tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        if getattr(self.residual_tokenizer, "compressor_type", None) != "append":
            raise ValueError("DeepStack requires residual_tokenizer.compressor_type=append.")
        if pframes.ndim != 4:
            raise ValueError("Expect pframes as (total_pframes, 3, H, W).")
        T, C, H, W = pframes.shape
        if motion_vectors is not None:
            if motion_vectors.ndim != 4:
                raise ValueError("Expect motion_vectors as (total_pframes, 2, H, W).")
            if motion_vectors.shape[0] != T:
                raise ValueError("motion_vectors batch mismatch with pframes.")
            if motion_vectors.shape[-2:] != (H, W):
                raise ValueError("motion_vectors spatial size mismatch with pframes.")

        tokens, intermediate_flat = self.residual_tokenizer(
            pframes, motion_vectors, return_intermediate_layers=deepstack_layers
        )
        tokens = self._apply_time_embedding_flat(
            tokens, residual_cu_seqlens=residual_cu_seqlens, time_indices=time_indices
        )
        intermediates: Dict[int, torch.Tensor] = {}
        for layer_idx in deepstack_layers:
            intermediates[layer_idx] = self._apply_time_embedding_flat(
                intermediate_flat[layer_idx],
                residual_cu_seqlens=residual_cu_seqlens,
                time_indices=time_indices,
            )
        return tokens, intermediates

    def _tokenize_residuals_with_intermediates_flat_chunked(
        self,
        pframes: torch.Tensor,
        motion_vectors: Optional[torch.Tensor],
        time_indices: Optional[torch.Tensor],
        residual_cu_seqlens: torch.LongTensor,
        *,
        deepstack_layers: list[int],
        residual_chunk_size: int,
    ) -> tuple[torch.Tensor, Dict[int, torch.Tensor], list[tuple[int, int]]]:
        T = int(pframes.shape[0])
        if residual_chunk_size <= 0:
            tokens, intermediates = self._tokenize_residuals_with_intermediates_flat(
                pframes,
                motion_vectors,
                time_indices,
                residual_cu_seqlens,
                deepstack_layers=deepstack_layers,
            )
            return tokens, intermediates, [(0, T)] if T > 0 else []

        chunk_ranges = self._get_residual_chunk_ranges(T, residual_chunk_size)
        flat_time_indices = (
            self._resolve_flat_time_indices(
                total_pframes=T,
                residual_cu_seqlens=residual_cu_seqlens,
                time_indices=time_indices,
                device=pframes.device,
            )
            if T > 0
            else None
        )
        token_chunks: list[torch.Tensor] = []
        intermediate_chunks: dict[int, list[torch.Tensor]] = {
            layer_idx: [] for layer_idx in deepstack_layers
        }
        residual_stack_is_frozen = self._residual_feature_stack_is_frozen()
        for start, end in chunk_ranges:
            chunk_cu = residual_cu_seqlens.new_tensor([0, end - start])
            mv_chunk = motion_vectors[start:end] if motion_vectors is not None else None
            with (torch.no_grad() if residual_stack_is_frozen else nullcontext()):
                tokens, intermediates = self._tokenize_residuals_with_intermediates_flat(
                    pframes[start:end],
                    mv_chunk,
                    flat_time_indices[start:end],
                    chunk_cu,
                    deepstack_layers=deepstack_layers,
                )
            token_chunks.append(tokens)
            for layer_idx in deepstack_layers:
                intermediate_chunks[layer_idx].append(intermediates[layer_idx])

        if not token_chunks:
            tokens, intermediates = self._tokenize_residuals_with_intermediates_flat(
                pframes,
                motion_vectors,
                time_indices,
                residual_cu_seqlens,
                deepstack_layers=deepstack_layers,
            )
            return tokens, intermediates, chunk_ranges

        return (
            torch.cat(token_chunks, dim=0),
            {layer_idx: torch.cat(chunks, dim=0) for layer_idx, chunks in intermediate_chunks.items()},
            chunk_ranges,
        )

    def _apply_time_embedding_flat(
        self,
        tokens: torch.Tensor,
        *,
        residual_cu_seqlens: torch.LongTensor,
        time_indices: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if tokens.ndim != 3:
            raise ValueError("Expect tokens as (total_pframes, R, D).")
        T, R, _ = tokens.shape
        if T == 0:
            dummy_tokens = tokens.new_zeros((1, R, tokens.size(-1)))
            dummy_time_indices = torch.zeros((1, R), device=tokens.device, dtype=torch.long)
            _ = self.time_embedding(dummy_tokens, dummy_time_indices)
            return tokens

        time_indices = self._resolve_flat_time_indices(
            total_pframes=T,
            residual_cu_seqlens=residual_cu_seqlens,
            time_indices=time_indices,
            device=tokens.device,
        )

        if hasattr(self.time_embedding, "max_seq_len"):
            max_seq_len = int(getattr(self.time_embedding, "max_seq_len"))
            if max_seq_len <= 0:
                raise ValueError("time_embedding.max_seq_len must be positive.")
            if int(time_indices.max().item()) >= max_seq_len:
                raise ValueError(
                    f"time_indices out of range for time_embedding.max_seq_len={max_seq_len} "
                    f"(max_index={int(time_indices.max().item())})."
                )

        time_indices_expanded = time_indices.unsqueeze(1).expand(T, R)
        return self.time_embedding(tokens, time_indices_expanded)

    def encode_pframe(
        self,
        *,
        pframes: torch.Tensor,
        motion_vectors: Optional[torch.Tensor] = None,
        time_indices: Optional[torch.Tensor] = None,
        residual_cu_seqlens: torch.LongTensor,
        residual_chunk_size: int = 0,
        total_gops: Optional[int] = None,
    ) -> Dict[str, object]:
        if pframes.ndim != 4:
            raise ValueError("Expect pframes as (total_pframes, 3, H, W).")
        if motion_vectors is not None and motion_vectors.ndim != 4:
            raise ValueError("Expect motion_vectors as (total_pframes, 2, H, W).")
        if residual_cu_seqlens.ndim != 1:
            raise ValueError("Expect residual_cu_seqlens as 1D tensor.")
        if residual_cu_seqlens.numel() < 1:
            raise ValueError("residual_cu_seqlens must be non-empty.")

        if total_gops is None:
            total_gops = int(residual_cu_seqlens.numel()) - 1
        if residual_cu_seqlens.numel() != int(total_gops) + 1:
            raise ValueError("residual_cu_seqlens size mismatch with total_gops.")

        total_pframes = int(pframes.shape[0])
        if int(residual_cu_seqlens[0].item()) != 0:
            raise ValueError("residual_cu_seqlens[0] must be 0.")
        if int(residual_cu_seqlens[-1].item()) != total_pframes:
            raise ValueError("residual_cu_seqlens[-1] must equal total_pframes.")

        if residual_chunk_size < 0:
            raise ValueError("residual_chunk_size must be non-negative.")

        deepstack_layers = self.deepstack.layers if self.deepstack is not None else []
        if deepstack_layers:
            residual_tokens, residual_tokens_deepstack, residual_chunk_ranges = (
                self._tokenize_residuals_with_intermediates_flat_chunked(
                    pframes,
                    motion_vectors,
                    time_indices,
                    residual_cu_seqlens,
                    deepstack_layers=deepstack_layers,
                    residual_chunk_size=residual_chunk_size,
                )
            )
        else:
            residual_tokens, residual_chunk_ranges = self._tokenize_residuals_flat_chunked(
                pframes,
                motion_vectors,
                time_indices,
                residual_cu_seqlens,
                residual_chunk_size=residual_chunk_size,
            )
            residual_tokens_deepstack = {}

        pframe_tokens_merged = self.res_merger.merge_tokens(residual_tokens, layer_idx=None)

        pframe_tokens_merged_deepstack = []
        if deepstack_layers:
            for layer_idx in deepstack_layers:
                if layer_idx not in residual_tokens_deepstack:
                    raise ValueError(f"Missing residual deepstack tokens for layer {layer_idx}")
                pframe_tokens_merged_deepstack.append(
                    self.res_merger.merge_tokens(
                        residual_tokens_deepstack[layer_idx], layer_idx=layer_idx
                    )
                )

        return {
            "pframe_tokens_merged": pframe_tokens_merged,
            "pframe_tokens_merged_deepstack": pframe_tokens_merged_deepstack,
            "deepstack_layers": deepstack_layers,
            "deepstack_target_llm_layers": [0, 1, 2] if deepstack_layers else [],
            "residual_chunk_size": residual_chunk_size,
            "residual_chunk_ranges": residual_chunk_ranges,
        }

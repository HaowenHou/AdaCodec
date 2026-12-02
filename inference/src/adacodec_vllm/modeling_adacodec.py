# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The vLLM team.
# Copyright 2025 The Qwen Team.
# Copyright 2025 The HuggingFace Inc. team.
"""AdaCodec's incremental multimodal adapter for stock vLLM 0.22.0.

The language model and I-frame visual tower are inherited from vLLM's Qwen3-VL.
Only P-frame inputs, codec weights, and interleaved M-RoPE handling are adapted.
"""

from __future__ import annotations
from collections.abc import Iterable, Mapping, Sequence
from typing import Any
import numpy as np
import torch
from transformers import BatchFeature, Qwen3VLConfig
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen2_vl import (
    Qwen2VLMultiModalDataParser,
    _create_qwen2vl_field_factory,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessingInfo,
    Qwen3VLMultiModalProcessor,
    Qwen3VLDummyInputsBuilder,
)
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    MultiModalFeatureSpec,
)
from vllm.multimodal.parse import DictEmbeddingItems, MultiModalDataItems
from vllm.multimodal.processing import (
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.multimodal.evs import compute_retained_tokens_count
from vllm.utils.collection_utils import is_list_of
from .multimodal import _is_adacodec_residual_video, _merge_adacodec_residual_items
from .p_tokenizer import PTokenizer
from .checkpoint import P_PREFIX
from .plugin import require_supported_runtime

require_supported_runtime()

ADACODEC_RESIDUAL_KEYS = {
    "pixel_values_videos",
    "video_grid_thw",
    "adacodec_residual",
    "adacodec_time_indices",
}


def _adacodec_residual_field_factory(spatial_merge_size: int):
    """Field config for the custom 5-channel P-frame dict.

    All four fields are per-item batched (one element along dim 0 per
    P-frame video item), matching frame-mode (one video item per P-frame).
    """

    def _factory(hf_inputs: Mapping[str, torch.Tensor]):
        return dict(
            pixel_values_videos=MultiModalFieldConfig.batched("video"),
            video_grid_thw=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
            adacodec_residual=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
            adacodec_time_indices=MultiModalFieldConfig.batched(
                "video", keep_on_cpu=True
            ),
        )

    return _factory


class AdaCodecMultiModalDataParser(Qwen2VLMultiModalDataParser):
    """Data parser that recognises the custom 5-channel P-frame dict and
    routes it through a passthrough DictEmbeddingItems, while preserving the
    stock behaviour for raw (array) videos, embedding dicts, and images.
    """

    def _parse_video_data(self, data):
        if _is_adacodec_residual_video(data):
            merged = _merge_adacodec_residual_items(data)
            return DictEmbeddingItems(
                merged,
                modality="video",
                required_fields=ADACODEC_RESIDUAL_KEYS,
                fields_factory=_adacodec_residual_field_factory(
                    self._spatial_merge_size
                ),
            )
        return super()._parse_video_data(data)


class AdaCodecProcessingInfo(Qwen3VLProcessingInfo):
    def get_data_parser(self):
        # ADACODEC-GOP M1c-2: custom parser recognises the 5-channel P-frame dict.
        return AdaCodecMultiModalDataParser(
            self.get_hf_config().vision_config.spatial_merge_size,
            video_needs_metadata=True,
            expected_hidden_size=self._get_expected_hidden_size(),
        )


class AdaCodecMultiModalProcessor(Qwen3VLMultiModalProcessor):
    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        spatial_merge_size = self.info.get_hf_config().vision_config.spatial_merge_size
        # ADACODEC-GOP: keep the stock fields (image pixel_values/grid + standard
        # video), and OVERLAY the custom 5-channel P-frame passthrough fields.
        # A mixed I(image)+P(video) request needs BOTH; the custom factory alone
        # dropped the image field config -> KeyError 'image' in prompt updates.
        cfg = dict(_create_qwen2vl_field_factory(spatial_merge_size)(hf_inputs))
        if "adacodec_residual" in hf_inputs:
            cfg.update(_adacodec_residual_field_factory(spatial_merge_size)(hf_inputs))
        return cfg

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        hf_processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        image_processor = self.info.get_image_processor(**hf_processor_mm_kwargs)
        tokenizer = self.info.get_tokenizer()
        hf_config = self.info.get_hf_config()

        video_token_id = hf_config.video_token_id
        vision_start_token_id = hf_config.vision_start_token_id
        vision_end_token_id = hf_config.vision_end_token_id

        merge_length = image_processor.merge_size**2

        def get_image_replacement_qwen3vl(item_idx: int):
            out_item = out_mm_kwargs["image"][item_idx]
            grid_thw = out_item["image_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)

            num_tokens = int(grid_thw.prod()) // merge_length
            return [hf_config.image_token_id] * num_tokens

        def get_video_replacement_qwen3vl(item_idx: int):
            out_item = out_mm_kwargs["video"][item_idx]
            grid_thw = out_item["video_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)

            # ADACODEC-GOP M1c-2: custom P-frame item. Replace the whole
            # <|vision_start|><|video_pad|><|vision_end|> span with
            #   vision_start + N*video_token_id + vision_end
            # WITHOUT timestamp tokens / the stock timestamps assertion. The
            # vision_start/end wrappers MUST be kept so the mrope iterator
            # (`_iter_mm_grid_hw`) can still locate each frame. Only the N
            # video tokens are marked as embedding slots via select_token_id.
            if "adacodec_residual" in out_item:
                num_tokens = int(grid_thw[1:].prod()) // merge_length
                full = (
                    [vision_start_token_id]
                    + [video_token_id] * num_tokens
                    + [vision_end_token_id]
                )
                return PromptUpdateDetails.select_token_id(full, video_token_id)

            sampled_fps = hf_processor_mm_kwargs.get("fps")
            if is_list_of(sampled_fps, float):
                sampled_fps = sampled_fps[item_idx]

            timestamps = out_item["timestamps"].data
            assert len(timestamps) == grid_thw[0], (
                f"The timestamps length({len(timestamps)}) should be equal "
                f"video length ({grid_thw[0]})."
            )

            # Compute tokens per frame, with EVS support
            num_frames = int(grid_thw[0])
            tokens_per_frame_base = int(grid_thw[1:].prod()) // merge_length

            video_pruning_rate = self.info.ctx.get_mm_config().video_pruning_rate
            if video_pruning_rate is not None and video_pruning_rate > 0.0:
                num_tokens = compute_retained_tokens_count(
                    tokens_per_frame=tokens_per_frame_base,
                    num_frames=num_frames,
                    q=video_pruning_rate,
                )
                tokens_per_frame = [num_tokens] + [0] * (num_frames - 1)
                select_token_id = False
            else:
                tokens_per_frame = [tokens_per_frame_base] * num_frames
                select_token_id = True

            return Qwen3VLMultiModalProcessor.get_video_repl(
                tokens_per_frame=tokens_per_frame,
                timestamps=timestamps,
                tokenizer=tokenizer,
                vision_start_token_id=vision_start_token_id,
                vision_end_token_id=vision_end_token_id,
                video_token_id=video_token_id,
                select_token_id=select_token_id,
            )

        return [
            PromptReplacement(
                modality="image",
                target=hf_processor.image_token,
                replacement=get_image_replacement_qwen3vl,
            ),
            # NOTE: We match string on purpose since searching sequence of
            # token ids takes more time.
            PromptReplacement(
                modality="video",
                target="<|vision_start|><|video_pad|><|vision_end|>",
                replacement=get_video_replacement_qwen3vl,
            ),
        ]


@MULTIMODAL_REGISTRY.register_processor(
    AdaCodecMultiModalProcessor,
    info=AdaCodecProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class AdaCodecForConditionalGeneration(Qwen3VLForConditionalGeneration):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.p_tokenizer = PTokenizer.from_config(vllm_config.model_config.hf_config)

    def _parse_and_validate_video_input(self, **kwargs):
        if kwargs.get("adacodec_residual") is not None:
            required = (
                "pixel_values_videos",
                "video_grid_thw",
                "adacodec_time_indices",
            )
            if any(kwargs.get(key) is None for key in required):
                raise ValueError(
                    "P-frame input needs pixels, grid, and relative time indices"
                )
            return {
                "type": "adacodec_residual",
                **{key: kwargs[key] for key in required},
            }
        return super()._parse_and_validate_video_input(**kwargs)

    def _encode_adacodec_residual_video(
        self, video_input: dict
    ) -> tuple[torch.Tensor, ...]:
        """ADACODEC-GOP M1c-2: encode custom 5-channel P-frame items via the
        in-process residual encoder (self.p_tokenizer) and return per-item
        [16, 16384] embeddings with deepstack concatenated along the hidden
        dim (column order [main, ds0, ds1, ds2]).

        The output stays an on-GPU tensor and flows directly into vLLM's
        native deepstack merge (`_compute_deepstack_embeds`). NO .cpu(), NO
        serialization, NO cross-process hop on the encoder output.
        """
        pix = video_input["pixel_values_videos"]
        time_indices = video_input["adacodec_time_indices"]
        enc_param = next(self.p_tokenizer.parameters())
        device = enc_param.device
        dtype = enc_param.dtype
        pix = pix.to(device=device, dtype=dtype)
        n = int(pix.shape[0])
        residual = pix[:, :3].contiguous()
        mv = pix[:, 3:5].contiguous()
        residual_cu_seqlens = torch.arange(n + 1, device=device, dtype=torch.long)
        time_idx = time_indices.reshape(-1).to(device=device, dtype=torch.long)
        assert int(time_idx.numel()) == n, (
            f"adacodec_time_indices count {int(time_idx.numel())} != N={n}"
        )
        with torch.inference_mode():
            out = self.p_tokenizer.encode_pframe(
                pframes=residual,
                motion_vectors=mv,
                time_indices=time_idx,
                residual_cu_seqlens=residual_cu_seqlens,
                residual_chunk_size=int(
                    self.config.p_tokenizer.get("residual_chunk_size", 64)
                ),
                total_gops=n,
            )
        main = out["pframe_tokens_merged"]
        ds_list = out["pframe_tokens_merged_deepstack"]
        merged = torch.cat([main] + list(ds_list), dim=-1)
        per_frame = int(merged.shape[1])
        merged = merged.reshape(n * per_frame, merged.shape[-1])
        sizes = [per_frame] * n
        return merged.split(sizes)

    def _process_video_input(self, video_input):
        if (
            isinstance(video_input, dict)
            and video_input.get("type") == "adacodec_residual"
        ):
            return self._encode_adacodec_residual_video(video_input)
        return super()._process_video_input(video_input)

    @staticmethod
    def _get_mrope_input_positions(
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
        config: Qwen3VLConfig,
    ):
        llm_pos_ids_list = []
        st = 0
        for (
            offset,
            llm_grid_h,
            llm_grid_w,
            actual_num_tokens,
        ) in AdaCodecForConditionalGeneration._iter_mm_grid_hw(
            input_tokens,
            mm_features,
            video_token_id=config.video_token_id,
            vision_start_token_id=config.vision_start_token_id,
            vision_end_token_id=config.vision_end_token_id,
            spatial_merge_size=config.vision_config.spatial_merge_size,
        ):
            # Skip frames with 0 tokens (EVS placeholder with tokens lumped elsewhere)
            if actual_num_tokens == 0:
                continue

            text_len = offset - st
            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
            llm_pos_ids_list.append(
                np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx
            )

            # Check if this is a "lumped placeholder" (all tokens from multiple frames
            # assigned to the 0-th frame - see
            # `Qwen3VLMultiModalProcessor.get_video_repl`.
            expected_tokens_per_frame = llm_grid_h * llm_grid_w
            if actual_num_tokens > expected_tokens_per_frame:
                # Lumped placeholder: create grid positions for all "logical" frames
                # represented.
                num_logical_frames = actual_num_tokens // expected_tokens_per_frame
                remainder = actual_num_tokens % expected_tokens_per_frame

                # Create positions for complete frames.
                for _ in range(num_logical_frames):
                    grid_indices = np.indices((1, llm_grid_h, llm_grid_w)).reshape(
                        3, -1
                    )
                    llm_pos_ids_list.append(grid_indices + text_len + st_idx)
                    st_idx = llm_pos_ids_list[-1].max() + 1
                    text_len = 0  # No text between frames within the lump

                # Handle remainder tokens if any (partial frame).
                # NOTE: this should never be the case. Should we have an assert?
                if remainder > 0:
                    # Create a partial grid - take first 'remainder' positions
                    full_grid = np.indices((1, llm_grid_h, llm_grid_w)).reshape(3, -1)
                    grid_indices = full_grid[:, :remainder]
                    llm_pos_ids_list.append(grid_indices + text_len + st_idx)
            else:
                # Normal case: frame has exactly the expected tokens (after actual EVS
                # pruning).
                grid_indices = np.indices((1, llm_grid_h, llm_grid_w)).reshape(3, -1)
                llm_pos_ids_list.append(grid_indices + text_len + st_idx)

            st = offset + actual_num_tokens

        if st < len(input_tokens):
            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
            text_len = len(input_tokens) - st
            llm_pos_ids_list.append(
                np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx
            )

        llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
        mrope_position_delta = (llm_positions.max() + 1 - len(input_tokens)).item()
        return torch.from_numpy(llm_positions), mrope_position_delta

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        residual = {}

        def backbone_weights():
            for name, tensor in weights:
                if name.startswith(P_PREFIX):
                    key = name[len(P_PREFIX) :]
                    if key in residual:
                        raise ValueError(f"Duplicate P-frame tensor: {key}")
                    residual[key] = tensor
                else:
                    yield name, tensor

        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(backbone_weights(), mapper=self.hf_to_vllm_mapper)
        if not residual:
            raise ValueError("No AdaCodec P-frame encoder weights were found")
        self.p_tokenizer.load_state_dict(residual, strict=True)
        loaded |= {f"p_tokenizer.{name}" for name in residual}
        return loaded

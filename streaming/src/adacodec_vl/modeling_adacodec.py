# SPDX-License-Identifier: Apache-2.0
# AdaCodec-specific extensions to the vLLM Qwen3-VL implementation.
# Retains attribution to the vLLM, Qwen, and Hugging Face contributors.
"""Thin external model adapter. All standard Qwen3-VL code is imported from vLLM."""
from collections.abc import Iterable

import torch
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import DictEmbeddingItems
from vllm.multimodal.processing import PromptReplacement, PromptUpdateDetails
from vllm.model_executor.models import qwen3_vl as base
from vllm.model_executor.models.utils import AutoWeightsLoader

from .p_tokenizer import PTokenizer
from .residual_inputs import (
    ADACODEC_RESIDUAL_KEYS,
    _adacodec_residual_field_factory,
    _is_adacodec_residual_video,
    _merge_adacodec_residual_items,
)


class AdaCodecMultiModalDataParser(base.Qwen2VLMultiModalDataParser):
    def _parse_video_data(self, data):
        if _is_adacodec_residual_video(data):
            return DictEmbeddingItems(
                _merge_adacodec_residual_items(data), modality="video",
                required_fields=ADACODEC_RESIDUAL_KEYS,
                fields_factory=_adacodec_residual_field_factory(self._spatial_merge_size),
            )
        return super()._parse_video_data(data)


class AdaCodecProcessingInfo(base.Qwen3VLProcessingInfo):
    def get_data_parser(self):
        return AdaCodecMultiModalDataParser(
            self.get_hf_config().vision_config.spatial_merge_size,
            video_needs_metadata=True, expected_hidden_size=self._get_expected_hidden_size(),
        )


class AdaCodecMultiModalProcessor(base.Qwen3VLMultiModalProcessor):
    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        fields = dict(super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs))
        if "adacodec_residual" in hf_inputs:
            merge = self.info.get_hf_config().vision_config.spatial_merge_size
            fields.update(_adacodec_residual_field_factory(merge)(hf_inputs))
        return fields

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        updates = super()._get_prompt_updates(mm_items, hf_processor_mm_kwargs, out_mm_kwargs)
        config = self.info.get_hf_config()
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        merge = int(config.vision_config.spatial_merge_size) ** 2
        stock_video = next(u for u in updates if u.modality == "video")

        def image_replacement(item_idx):
            grid = out_mm_kwargs["image"][item_idx]["image_grid_thw"].data
            return [int(config.image_token_id)] * (int(grid.prod()) // merge)

        def video_replacement(item_idx):
            item = out_mm_kwargs["video"][item_idx]
            if "adacodec_residual" not in item:
                return stock_video.replacement(item_idx)
            grid = item["video_grid_thw"].data
            count = int(grid[1:].prod()) // merge
            full = [int(config.vision_start_token_id)] + [int(config.video_token_id)] * count
            full += [int(config.vision_end_token_id)]
            return PromptUpdateDetails.select_token_id(full, int(config.video_token_id))

        return [
            PromptReplacement(modality="image", target=processor.image_token, replacement=image_replacement),
            PromptReplacement(modality="video", target="<|vision_start|><|video_pad|><|vision_end|>",
                              replacement=video_replacement),
        ]


@MULTIMODAL_REGISTRY.register_processor(
    AdaCodecMultiModalProcessor, info=AdaCodecProcessingInfo,
    dummy_inputs=base.Qwen3VLDummyInputsBuilder,
)
class AdaCodecForConditionalGeneration(base.Qwen3VLForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix="model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.p_tokenizer = PTokenizer.from_config(self.config)

    def _parse_and_validate_video_input(self, **kwargs):
        if kwargs.get("adacodec_residual") is not None:
            return {"type": "adacodec_residual", "pixel_values_videos": kwargs["pixel_values_videos"],
                    "video_grid_thw": kwargs["video_grid_thw"],
                    "adacodec_time_indices": kwargs["adacodec_time_indices"]}
        return super()._parse_and_validate_video_input(**kwargs)

    def _encode_adacodec_residual_video(self, video_input):
        parameter = next(self.p_tokenizer.parameters())
        pixels = video_input["pixel_values_videos"].to(device=parameter.device, dtype=parameter.dtype)
        count = int(pixels.shape[0])
        times = video_input["adacodec_time_indices"].reshape(-1).to(parameter.device, torch.long)
        if times.numel() != count:
            raise ValueError("P-frame time-index count differs from the number of P frames")
        with torch.inference_mode():
            result = self.p_tokenizer.encode_pframe(
                pframes=pixels[:, :3].contiguous(), motion_vectors=pixels[:, 3:5].contiguous(),
                time_indices=times, residual_cu_seqlens=torch.arange(count + 1, device=parameter.device),
                residual_chunk_size=512, total_gops=count,
            )
        merged = torch.cat([result["pframe_tokens_merged"],
                            *result["pframe_tokens_merged_deepstack"]], dim=-1)
        tokens_per_frame = int(merged.shape[1])
        return merged.reshape(count * tokens_per_frame, -1).split([tokens_per_frame] * count)

    def _process_video_input(self, video_input):
        if isinstance(video_input, dict) and video_input.get("type") == "adacodec_residual":
            return self._encode_adacodec_residual_video(video_input)
        return super()._process_video_input(video_input)

    def load_weights(self, weights: Iterable):
        p_weights = {}

        def remaining():
            for name, tensor in weights:
                if name.startswith(("model.vcvu_vlm.", "vcvu_vlm.")):
                    raise ValueError("Legacy Stage2 checkpoint is unsupported; expected native model.p_tokenizer.* weights")
                if name.startswith("model.p_tokenizer."):
                    p_weights[name[len("model.p_tokenizer."):]] = tensor
                elif name.startswith("p_tokenizer."):
                    p_weights[name[len("p_tokenizer."):]] = tensor
                else:
                    yield name, tensor

        loader = AutoWeightsLoader(self, skip_prefixes=["p_tokenizer.", "model.p_tokenizer."])
        loaded = loader.load_weights(remaining(), mapper=self.hf_to_vllm_mapper)
        if not p_weights:
            raise ValueError("Checkpoint contains no model.p_tokenizer.* weights")
        self.p_tokenizer.load_state_dict(p_weights, strict=True)
        return loaded | {f"p_tokenizer.{name}" for name in p_weights}

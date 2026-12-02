import numpy as np
import pytest
import torch

from adacodec_vllm.gop_encode import decide_ip, gop_encode
from adacodec_vllm.processing_adacodec import AdaCodecProcessor
from adacodec_vllm.multimodal import _merge_adacodec_residual_items


def test_gop_motion_and_bounded_positions():
    frame = np.full((32, 32, 3), 128, dtype=np.uint8)
    result = gop_encode(frame, frame, device="cpu")
    assert result["inter_cost"] == 0
    assert not torch.any(result["mv"])
    assert result["residual"].shape == (3, 32, 32)
    assert torch.isfinite(result["residual"]).all()
    plan = decide_ip([0.0] * 35)
    assert [i for i, (kind, _) in enumerate(plan) if kind == "I"] == [0, 17, 34]
    assert max(position for kind, position in plan if kind == "P") == 15


def test_processor_interleaving_timestamps_and_cache_ids(tokenizer):
    frames = [np.zeros((32, 32, 3), dtype=np.uint8)] * 3
    processor = AdaCodecProcessor(tokenizer, num_latent_tokens=4)
    out = processor.process(frames, "Describe the video", timestamps=[0.0, 0.5, 2.0])
    assert out.plan == "IPP" and (out.n_i, out.n_p) == (1, 2)
    videos = out.multi_modal_data["video"]
    assert [int(x["adacodec_time_indices"][0]) for x in videos] == [0, 1]
    assert videos[0]["pixel_values_videos"].shape == (1, 5, 32, 32)
    assert videos[0]["video_grid_thw"].tolist() == [[1, 2, 2]]
    assert (
        out.prompt_token_ids.count(tokenizer.convert_tokens_to_ids("<|image_pad|>"))
        == 1
    )
    assert (
        out.prompt_token_ids.count(tokenizer.convert_tokens_to_ids("<|video_pad|>"))
        == 2
    )
    again = processor.process(frames, "Another question")
    assert out.multi_modal_uuids["image"] != again.multi_modal_uuids["image"]
    all_i = processor.process(frames, "Describe", force_all_i=True)
    assert all_i.plan == "III" and "video" not in all_i.multi_modal_data
    with pytest.raises(ValueError, match="timestamp"):
        processor.process(frames, "Describe", timestamps=[0.0])
    with pytest.raises(ValueError):
        processor.process([], "Describe")


def test_multimodal_cache_roundtrip(tokenizer):
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    out = AdaCodecProcessor(tokenizer).process([frame, frame, frame], "Describe")
    items = out.multi_modal_data["video"]
    merged = _merge_adacodec_residual_items(items)
    assert merged["video_grid_thw"].shape == (2, 3)
    assert (
        merged["pixel_values_videos"][0].data_ptr()
        == items[0]["pixel_values_videos"].data_ptr()
    )
    reparsed = [
        {key: value.squeeze(0) for key, value in item.items()} for item in items
    ]
    roundtrip = _merge_adacodec_residual_items(reparsed)
    assert torch.equal(merged["video_grid_thw"], roundtrip["video_grid_thw"])
    assert torch.equal(
        merged["adacodec_time_indices"], roundtrip["adacodec_time_indices"]
    )

import numpy as np
import pytest
import torch

import adacodec_vllm.processing_adacodec as processing
from adacodec_vllm.processing_adacodec import AdaCodecProcessor
from adacodec_vllm.sampling import FrameRef, GOP, select_gops, timestamp_uniform_indices


def test_time_uniform_picker_covers_endpoints_and_irregular_times():
    assert timestamp_uniform_indices([0, 1, 2, 3, 4, 100], 3) == (0, 4, 5)
    assert timestamp_uniform_indices([0, 1, 2, 3, 4, 100], 2) == (0, 5)
    assert timestamp_uniform_indices([0, 1, 2, 3, 4, 100], 1) == (0,)
    assert timestamp_uniform_indices([0, 0, 0, 0, 0, 0], 4) == (0, 2, 4, 5)


def groups_at(times):
    return tuple(GOP(i, (FrameRef(i, float(t), "I", 0),)) for i, t in enumerate(times))


def test_budget_search_does_not_assume_monotonic_candidate_costs():
    gops = groups_at([0, 25, 33, 50, 66, 75, 100])
    costs = [256, 256, 512, 256, 512, 256, 256]
    assert (
        sum(costs[i] for i in timestamp_uniform_indices([g.timestamp for g in gops], 4))
        == 1536
    )
    result = select_gops(gops, costs, costs, visual_budget=1280, prompt_budget=1280)
    assert result.indices == (0, 1, 3, 5, 6)
    assert result.visual_tokens == result.prompt_tokens == 1280


def test_equal_prompt_lengths_prefer_more_gops():
    gops = groups_at([0, 1, 2, 3, 4])
    result = select_gops(
        gops, [1, 1, 2, 1, 1], [5, 5, 10, 5, 5], visual_budget=4, prompt_budget=20
    )
    assert result.indices == (0, 1, 3, 4)


def test_whole_gops_keep_original_times_p_positions_and_motion_predecessors(
    tokenizer, monkeypatch
):
    calls = []

    def estimate(previous, current, **kwargs):
        left, right = int(previous[0, 0, 0]), int(current[0, 0, 0])
        calls.append((left, right))
        return {
            "inter_cost": 31566630 if right % 5 == 0 and left + 1 == right else 0,
            "residual": torch.full((3, 32, 32), right / 100),
            "mv": torch.zeros(2, 32, 32),
        }

    monkeypatch.setattr(processing, "gop_encode", estimate)
    frames = [np.full((32, 32, 3), i, dtype=np.uint8) for i in range(30)]
    processor = AdaCodecProcessor(tokenizer, fps=10, num_latent_tokens=4)
    prepared = processor.process(
        frames, "Describe", max_visual_tokens=10, max_prompt_tokens=2000
    )
    assert prepared.candidate_frames == 30 and prepared.candidate_gops == 6
    assert prepared.selected_gop_indices == (0, 5)
    assert prepared.frame_indices == tuple(range(5)) + tuple(range(25, 30))
    assert prepared.plan == "IPPPPIPPPP"
    assert prepared.timestamps[5] == 2.5 and prepared.timestamps[-1] == 2.9
    videos = prepared.multi_modal_data["video"]
    assert [int(item["adacodec_time_indices"][0]) for item in videos] == [
        0,
        1,
        2,
        3,
    ] * 2
    assert videos[4]["pixel_values_videos"][0, 0, 0, 0] == pytest.approx(0.26)
    assert calls[:29] == [(i - 1, i) for i in range(1, 30)]
    assert calls[29:] == [(i - 1, i) for i in (*range(1, 5), *range(26, 30))]
    assert (4, 25) not in calls


def test_text_and_generation_reserve_can_reduce_the_gop_selection(tokenizer):
    frames = [np.zeros((32, 32, 3), dtype=np.uint8)] * 12
    processor = AdaCodecProcessor(tokenizer, num_latent_tokens=4)
    all_frames = processor.process(
        frames,
        "A question",
        force_all_i=True,
        max_visual_tokens=12,
        max_prompt_tokens=1000,
    )
    limit = all_frames.prompt_tokens - 1
    selected = processor.process(
        frames,
        "A question",
        force_all_i=True,
        max_visual_tokens=12,
        max_prompt_tokens=limit,
    )
    assert len(selected.selected_gop_indices) < 12
    assert selected.prompt_tokens <= limit
    assert selected.visual_tokens <= 12
    assert (
        selected.selected_gop_indices[0] == 0
        and selected.selected_gop_indices[-1] == 11
    )


def test_budget_never_cuts_a_gop_or_omits_its_i_frame(tokenizer):
    frames = [np.zeros((32, 32, 3), dtype=np.uint8)] * 17
    processor = AdaCodecProcessor(tokenizer, num_latent_tokens=4)
    with pytest.raises(ValueError, match="complete GOP"):
        processor.process(
            frames, "Describe", max_visual_tokens=16, max_prompt_tokens=1000
        )

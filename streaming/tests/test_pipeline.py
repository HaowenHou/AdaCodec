import numpy as np
import pytest
import torch

from adacodec_streaming.pipeline import GopRequestBuilder, decide_ip
from adacodec_streaming.server import decode_image
from conftest import messages, simple_estimate


def compare_requests(a, b):
    assert a.prompt_token_ids == b.prompt_token_ids
    assert a.plans == b.plans
    assert a.multi_modal_uuids == b.multi_modal_uuids
    for modality, items in a.multi_modal_data.items():
        for x, y in zip(items, b.multi_modal_data[modality]):
            if isinstance(x, dict):
                for key in x:
                    assert torch.equal(x[key], y[key])
            else:
                assert np.array_equal(x, y)


def test_incremental_equals_full_and_processes_only_new_frames(tokenizer, frame_urls):
    builder = GopRequestBuilder(tokenizer, session_id="one")
    state, decoded, estimated = {}, [], []

    def decode(url):
        decoded.append(url)
        return decode_image(url, 32)

    def estimate(a, b):
        estimated.append(1)
        return simple_estimate(a, b)

    for n in (1, 3, 5):
        inc = builder.build_incremental(messages(frame_urls[:n]), estimate_fn=estimate,
                                        load_image_fn=decode, state=state)
        full = builder.build_from_messages(messages(frame_urls[:n]), estimate_fn=simple_estimate,
                                           load_image_fn=lambda url: decode_image(url, 32))
        compare_requests(inc, full)
    assert len(decoded) == 5 and len(estimated) == 4
    repeated = builder.build_incremental(messages(frame_urls), estimate_fn=estimate,
                                         load_image_fn=decode, state=state)
    assert repeated.timing["n_new"] == 0
    assert len(decoded) == 5


def test_failure_rolls_back_and_settings_reset(tokenizer, frame_urls):
    builder, state = GopRequestBuilder(tokenizer), {}
    kwargs = {"load_image_fn": lambda url: decode_image(url, 32), "state": state}
    builder.build_incremental(messages(frame_urls[:1]), estimate_fn=simple_estimate, **kwargs)
    hashes, last = list(state["hashes"]), state["last_frame"]
    calls = []

    def fail(a, b):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("broken next frame")
        return simple_estimate(a, b)

    with pytest.raises(ValueError, match="broken next frame"):
        builder.build_incremental(messages(frame_urls[:3]), estimate_fn=fail, **kwargs)
    assert state["hashes"] == hashes and state["last_frame"] is last
    changed = GopRequestBuilder(tokenizer, fps=8)
    request = changed.build_incremental(messages(frame_urls[:3]), estimate_fn=simple_estimate, **kwargs)
    assert request.timing["n_new"] == 3


def test_p_frame_uuid_changes_when_reference_changes(tokenizer, frame_urls):
    builder = GopRequestBuilder(tokenizer, session_id="same")
    a = builder.build_from_messages(messages([frame_urls[0], frame_urls[2]]), estimate_fn=simple_estimate,
                                    load_image_fn=lambda url: decode_image(url, 32))
    b = builder.build_from_messages(messages([frame_urls[1], frame_urls[2]]), estimate_fn=simple_estimate,
                                    load_image_fn=lambda url: decode_image(url, 32))
    assert a.multi_modal_uuids["video"][0] != b.multi_modal_uuids["video"][0]


def test_causal_gop_cap_and_scene_change():
    plans = decide_ip([0] * 18)
    assert "".join(p.kind for p in plans) == "I" + "P" * 16 + "I"
    assert [p.p_pos for p in plans[1:17]] == list(range(16))
    assert decide_ip([0, 1e9])[1].kind == "I"

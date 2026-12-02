from types import SimpleNamespace
import torch

from adacodec_vllm.configuration_adacodec import p_tokenizer_config
from adacodec_vllm.p_tokenizer import PTokenizer


def test_native_residual_encoder_and_three_deepstack_heads():
    config = SimpleNamespace(
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "depth": 4,
            "num_heads": 4,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
            "spatial_merge_size": 2,
            "out_hidden_size": 64,
            "deepstack_visual_indexes": [1, 2, 3],
        },
        p_tokenizer=p_tokenizer_config({"num_latent_tokens": 4, "image_size": 32}),
    )
    model = PTokenizer.from_config(config).eval()
    inputs = dict(
        pframes=torch.randn(2, 3, 32, 32),
        motion_vectors=torch.zeros(2, 2, 32, 32),
        time_indices=torch.tensor([0, 1]),
        residual_cu_seqlens=torch.tensor([0, 2]),
        residual_chunk_size=1,
        total_gops=1,
    )
    with torch.inference_mode():
        out = model.encode_pframe(**inputs)
        unchunked = model.encode_pframe(**{**inputs, "residual_chunk_size": 0})
        other = PTokenizer.from_config(config).eval()
        other.load_state_dict(model.state_dict(), strict=True)
        restored = other.encode_pframe(**inputs)
    assert out["pframe_tokens_merged"].shape == (2, 1, 64)
    assert len(out["pframe_tokens_merged_deepstack"]) == 3
    for a, b in zip(
        [out["pframe_tokens_merged"]] + out["pframe_tokens_merged_deepstack"],
        [restored["pframe_tokens_merged"]] + restored["pframe_tokens_merged_deepstack"],
    ):
        assert torch.isfinite(a).all() and torch.equal(a, b)
    for a, b in zip(
        [out["pframe_tokens_merged"]] + out["pframe_tokens_merged_deepstack"],
        [unchunked["pframe_tokens_merged"]]
        + unchunked["pframe_tokens_merged_deepstack"],
    ):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)

"""Opt-in functional generation check; no benchmark dataset or score computation."""

import os
import numpy as np
import pytest


@pytest.mark.gpu
def test_one_video_generation(monkeypatch):
    model_dir = os.environ.get("ADACODEC_TEST_MODEL")
    if not model_dir:
        pytest.skip("Set ADACODEC_TEST_MODEL to the released AdaCodec checkpoint")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU unavailable")
    from transformers import AutoTokenizer
    from adacodec_vllm import AdaCodecProcessor, register
    from adacodec_vllm.checkpoint import model_options
    from adacodec_vllm.plugin import require_supported_runtime

    require_supported_runtime()
    register()
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    config, overrides = model_options(model_dir)
    size = config["p_tokenizer"]["image_size"]
    frames = [np.zeros((size, size, 3), dtype=np.uint8)] * 2
    processor = AdaCodecProcessor(
        AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    )
    prepared = processor.process(
        frames, "Describe this video.", max_prompt_tokens=4096 - 8
    )
    assert prepared.plan == "IP"
    llm = LLM(
        model=model_dir,
        hf_overrides=overrides,
        trust_remote_code=False,
        enable_mm_embeds=True,
        enforce_eager=True,
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1, "video": 1},
        gpu_memory_utilization=0.8,
    )
    result = llm.generate(
        [
            TokensPrompt(
                prompt_token_ids=prepared.prompt_token_ids,
                multi_modal_data=prepared.multi_modal_data,
                multi_modal_uuids=prepared.multi_modal_uuids,
            )
        ],
        SamplingParams(max_tokens=8, temperature=0.0),
    )
    assert len(result) == 1 and len(result[0].outputs[0].token_ids) > 0

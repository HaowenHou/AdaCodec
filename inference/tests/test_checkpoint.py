import json

import pytest

from adacodec_vllm.checkpoint import config_for_inference, model_options
from adacodec_vllm.configuration_adacodec import AdaCodecConfig


def test_released_checkpoint_configuration_is_read_only(released_checkpoint):
    config_path = released_checkpoint / "config.json"
    before = config_path.read_bytes()

    config, overrides = model_options(released_checkpoint)

    assert config["model_type"] == "adacodec"
    assert config["architectures"] == ["AdaCodecForConditionalGeneration"]
    assert config["image_token_id"] == config["adacodec_i_token_id"] == 7
    assert config["video_token_id"] == config["adacodec_p_token_id"] == 8
    assert config["p_tokenizer"]["attn_implementation"] == "eager"
    assert set(overrides) == {"p_tokenizer"}
    assert config_path.read_bytes() == before
    assert (
        json.loads(before)["p_tokenizer"]["attn_implementation"] == "flash_attention_2"
    )


def test_configuration_defaults_are_independent():
    first = AdaCodecConfig(adacodec_i_token_id=20, adacodec_p_token_id=21)
    second = AdaCodecConfig()
    assert first.image_token_id == 20 and first.video_token_id == 21
    first.p_tokenizer["time_embedding"]["max_seq_len"] = 2
    assert second.p_tokenizer["time_embedding"]["max_seq_len"] == 16


def test_checkpoint_requires_adacodec_model_type(released_checkpoint):
    config = json.loads((released_checkpoint / "config.json").read_text())
    config["model_type"] = "qwen3_vl"
    with pytest.raises(ValueError, match="model_type='adacodec'"):
        config_for_inference(config)


def test_checkpoint_requires_native_frame_token_ids(released_checkpoint):
    config = json.loads((released_checkpoint / "config.json").read_text())
    del config["adacodec_i_token_id"]
    with pytest.raises(ValueError, match="Missing required AdaCodec"):
        config_for_inference(config)

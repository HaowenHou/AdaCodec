"""Read and validate released AdaCodec checkpoint configuration."""

from copy import deepcopy
import json
from pathlib import Path

from .configuration_adacodec import p_tokenizer_config

ARCHITECTURE = "AdaCodecForConditionalGeneration"
P_PREFIX = "model.p_tokenizer."


def read_config(model):
    path = Path(model).expanduser()
    if path.is_dir():
        filename = path / "config.json"
    else:
        from huggingface_hub import hf_hub_download

        filename = Path(hf_hub_download(str(model), "config.json"))
    return json.loads(filename.read_text())


def config_for_inference(config, *, p_attention="eager"):
    out = deepcopy(config)
    if out.get("model_type") != "adacodec":
        raise ValueError("Expected an AdaCodec checkpoint with model_type='adacodec'")
    if ARCHITECTURE not in out.get("architectures", []):
        raise ValueError(f"Checkpoint architectures must include {ARCHITECTURE}")
    required = (
        "vision_config",
        "p_tokenizer",
        "adacodec_i_token_id",
        "adacodec_p_token_id",
    )
    missing = [name for name in required if out.get(name) is None]
    if missing:
        raise ValueError(f"Missing required AdaCodec configuration fields: {missing}")
    i_id, p_id = int(out["adacodec_i_token_id"]), int(out["adacodec_p_token_id"])
    if i_id == p_id:
        raise ValueError("I-frame and P-frame token IDs must differ")
    for name, expected in (("image_token_id", i_id), ("video_token_id", p_id)):
        if name in out and out[name] != expected:
            raise ValueError(f"{name} must match its AdaCodec frame token ID")
    if len(out["vision_config"].get("deepstack_visual_indexes", [])) != 3:
        raise ValueError(
            "The AdaCodec visual configuration must have three DeepStack levels"
        )
    out["p_tokenizer"] = p_tokenizer_config(out["p_tokenizer"])
    out["p_tokenizer"]["attn_implementation"] = p_attention
    return out


def model_options(model, *, p_attention="eager"):
    """Read native model metadata and select an attention backend in memory."""
    config = config_for_inference(read_config(model), p_attention=p_attention)
    return config, {"p_tokenizer": config["p_tokenizer"]}

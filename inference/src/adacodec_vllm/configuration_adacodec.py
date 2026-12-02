"""AdaCodec's residual encoder configuration and Qwen3-VL backbone configuration."""

from copy import deepcopy
from transformers import Qwen3VLConfig

DEFAULT_P_TOKENIZER = {
    "num_latent_tokens": 64,
    "image_size": 512,
    "in_channels": 5,
    "dropout": 0.0,
    "latent_pos_embed": False,
    "compressor_type": "append",
    "compressor_num_layers": 4,
    "compressor_num_heads": 16,
    "compressor_mlp_ratio": 4.0,
    "compressor_dropout": 0.1,
    "compressor_pre_norm": True,
    "time_embedding": {"type": "learnable", "max_seq_len": 16},
    # The historical 'eager' option uses PyTorch SDPA, without a flash-attn build.
    "attn_implementation": "eager",
    "masked_attn_implementation": "eager",
    "residual_chunk_size": 64,
}


def p_tokenizer_config(overrides=None):
    result = deepcopy(DEFAULT_P_TOKENIZER)
    overrides = deepcopy(overrides or {})
    result["time_embedding"].update(overrides.pop("time_embedding", {}))
    result.update(overrides)
    return result


class AdaCodecConfig(Qwen3VLConfig):
    model_type = "adacodec"

    def __init__(
        self,
        p_tokenizer=None,
        adacodec_i_token_id=151671,
        adacodec_p_token_id=151672,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.p_tokenizer = p_tokenizer_config(p_tokenizer)
        self.adacodec_i_token_id = int(adacodec_i_token_id)
        self.adacodec_p_token_id = int(adacodec_p_token_id)
        if self.adacodec_i_token_id == self.adacodec_p_token_id:
            raise ValueError("I-frame and P-frame token IDs must differ")
        self.image_token_id = self.adacodec_i_token_id
        self.video_token_id = self.adacodec_p_token_id

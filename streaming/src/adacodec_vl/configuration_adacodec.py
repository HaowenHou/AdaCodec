"""Configuration for AdaCodec checkpoints; no Stage1 path dependencies."""
from copy import deepcopy
from transformers import Qwen3VLConfig

from .model_spec import DEFAULT_P_TOKENIZER


class AdaCodecConfig(Qwen3VLConfig):
    model_type = "adacodec"

    def __init__(self, p_tokenizer=None, adacodec_i_token_id=151671,
                 adacodec_p_token_id=151672, **kwargs):
        super().__init__(**kwargs)
        self.p_tokenizer = deepcopy(DEFAULT_P_TOKENIZER)
        if p_tokenizer is not None:
            self.p_tokenizer.update(deepcopy(p_tokenizer))
        self.adacodec_i_token_id = int(adacodec_i_token_id)
        self.adacodec_p_token_id = int(adacodec_p_token_id)
        self.image_token_id = self.adacodec_i_token_id
        self.video_token_id = self.adacodec_p_token_id
        self.architectures = ["AdaCodecForConditionalGeneration"]

"""AdaCodec's native P-frame tokenizer and external vLLM model registration."""
__version__ = "0.1.0"


def __getattr__(name):
    if name == "AdaCodecConfig":
        from .configuration_adacodec import AdaCodecConfig
        return AdaCodecConfig
    if name == "PTokenizer":
        from .p_tokenizer import PTokenizer
        return PTokenizer
    if name == "register":
        from .vllm_plugin import register
        return register
    raise AttributeError(name)


__all__ = ["AdaCodecConfig", "PTokenizer", "register"]

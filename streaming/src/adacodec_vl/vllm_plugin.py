"""Register AdaCodec on an installed vLLM 0.22.0; no library files are replaced."""


def register():
    from adacodec_streaming.compatibility import require_vllm_version
    require_vllm_version()
    from transformers import AutoConfig
    from vllm import ModelRegistry
    from .configuration_adacodec import AdaCodecConfig
    AutoConfig.register("adacodec", AdaCodecConfig, exist_ok=True)
    ModelRegistry.register_model(
        "AdaCodecForConditionalGeneration",
        "adacodec_vl.modeling_adacodec:AdaCodecForConditionalGeneration",
    )

"""General-plugin entry point: lazy registration, without initializing CUDA."""

from packaging.version import Version

_registered = False


def register_hf_config():
    from transformers import AutoConfig
    from .configuration_adacodec import AdaCodecConfig

    AutoConfig.register("adacodec", AdaCodecConfig, exist_ok=True)


def require_supported_runtime():
    import vllm

    if Version(vllm.__version__).release[:3] != (0, 22, 0):
        raise RuntimeError(
            f"This adapter targets vLLM 0.22.0; found {vllm.__version__}. "
            "Install adacodec-vllm[runtime] in a separate environment."
        )


def register():
    global _registered
    if _registered:
        return
    from vllm import ModelRegistry

    register_hf_config()
    ModelRegistry.register_model(
        "AdaCodecForConditionalGeneration",
        "adacodec_vllm.modeling_adacodec:AdaCodecForConditionalGeneration",
    )
    _registered = True

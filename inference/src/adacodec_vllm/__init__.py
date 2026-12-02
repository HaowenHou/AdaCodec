"""AdaCodec preprocessing and an out-of-tree vLLM model plugin."""

from .configuration_adacodec import AdaCodecConfig
from .processing_adacodec import AdaCodecProcessor, ProcessedInput
from .plugin import register

__version__ = "0.1.0"
__all__ = ["AdaCodecConfig", "AdaCodecProcessor", "ProcessedInput", "register"]

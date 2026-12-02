"""AdaCodec P-frame (residual) tokenizer — native, self-contained (no vcvu package/hydra).

I-frames use the main Qwen3-VL `visual` ViT; P-frames use this `PTokenizer`. See _ptokenizer.py.
"""

from ._ptokenizer import DeepStackSpec, PTokenizer

__all__ = ["PTokenizer", "DeepStackSpec"]

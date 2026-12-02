"""Model components for video compression visual understanding."""

from .vision_encoder import FrozenViTEncoder, VisionEncoderBase
from .qwen3vl_merger import Qwen3VLVisionTokenMerger
from .residual_tokenizer import ResidualTokenizer, ResidualTokenizerFromPretrained
from .reconstruction_module import (
    CrossAttentionReconstructionModule,
    CrossAttentionLayer,
    SelfAttentionReconstructionModule,
    SelfAttentionLayer,
    # Backward compatibility aliases
    CrossAttentionDecoder,
    SelfAttentionEncoder,
)
from .time_embedding import (
    TimeEmbeddingBase,
    LearnableTimeEmbedding,
    SinusoidalTimeEmbedding,
    RoPETimeEmbedding,
    get_time_embedding,
)
from .mv_adapter import (
    MVAdapterBase,
    FiveChannelAdapter,
    SAMStyleAdapter,
    get_mv_adapter,
)
from .vcvu_model import VCVUModel, ResidualEncoder

__all__ = [
    # Vision encoders
    "VisionEncoderBase",
    "FrozenViTEncoder",
    # Qwen3-VL merger (2x2 patch merger)
    "Qwen3VLVisionTokenMerger",
    # Residual Tokenizer
    "ResidualTokenizer",
    "ResidualTokenizerFromPretrained",
    # Reconstruction Module
    "CrossAttentionLayer",
    "CrossAttentionReconstructionModule",
    "SelfAttentionLayer",
    "SelfAttentionReconstructionModule",
    # Backward compatibility aliases
    "CrossAttentionDecoder",
    "SelfAttentionEncoder",
    # Time embeddings
    "TimeEmbeddingBase",
    "LearnableTimeEmbedding",
    "SinusoidalTimeEmbedding",
    "RoPETimeEmbedding",
    "get_time_embedding",
    # MV adapters
    "MVAdapterBase",
    "FiveChannelAdapter",
    "SAMStyleAdapter",
    "get_mv_adapter",
    # Full model (VCVU Model)
    "VCVUModel",
    # Backward compatibility alias
    "ResidualEncoder",
]

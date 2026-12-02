"""Loss functions for residual encoder training."""

from .alignment_loss import (
    AlignmentLossBase,
    L1AlignmentLoss,
    CosineAlignmentLoss,
    MSEAlignmentLoss,
    DirMagValAlignmentLoss,
    CombinedAlignmentLoss,
    get_alignment_loss,
)

__all__ = [
    "AlignmentLossBase",
    "L1AlignmentLoss",
    "CosineAlignmentLoss",
    "MSEAlignmentLoss",
    "DirMagValAlignmentLoss",
    "CombinedAlignmentLoss",
    "get_alignment_loss",
]

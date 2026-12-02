"""Token alignment loss functions for residual encoder training."""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger


class AlignmentLossBase(ABC, nn.Module):
    """Abstract base class for alignment losses."""

    @abstractmethod
    def forward(
        self,
        pred_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute alignment loss.

        Args:
            pred_tokens: Predicted tokens (B, P, D)
            target_tokens: Target tokens (B, P, D)
            mask: Optional mask (B, P) where True means ignore

        Returns:
            Scalar loss tensor
        """
        pass


class L1AlignmentLoss(AlignmentLossBase):
    """
    L1 (Mean Absolute Error) alignment loss.

    Computes element-wise absolute difference between predicted and target tokens.
    """

    def __init__(
        self,
        normalize: bool = False,
        reduction: str = "mean",
    ):
        """
        Initialize L1 loss.

        Args:
            normalize: Whether to L2-normalize tokens before computing loss
            reduction: Reduction method ("mean", "sum", "none")
        """
        super().__init__()

        self.normalize = normalize
        self.reduction = reduction

        logger.info(f"L1AlignmentLoss: normalize={normalize}, reduction={reduction}")

    def forward(
        self,
        pred_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute L1 loss."""
        if self.normalize:
            pred_tokens = F.normalize(pred_tokens, p=2, dim=-1)
            target_tokens = F.normalize(target_tokens, p=2, dim=-1)

        # Compute L1 distance
        loss = torch.abs(pred_tokens - target_tokens)  # (B, P, D)

        # Apply mask if provided
        if mask is not None:
            # Expand mask to match loss shape
            mask = mask.unsqueeze(-1).expand_as(loss)
            loss = loss.masked_fill(mask, 0.0)

            # Compute mean over non-masked elements
            if self.reduction == "mean":
                num_valid = (~mask).sum()
                return loss.sum() / (num_valid + 1e-8)
            elif self.reduction == "sum":
                return loss.sum()
            else:
                return loss
        else:
            if self.reduction == "mean":
                return loss.mean()
            elif self.reduction == "sum":
                return loss.sum()
            else:
                return loss


class CosineAlignmentLoss(AlignmentLossBase):
    """
    Cosine similarity alignment loss.

    Computes 1 - cosine_similarity between predicted and target tokens.
    """

    def __init__(
        self,
        reduction: str = "mean",
    ):
        """
        Initialize cosine loss.

        Args:
            reduction: Reduction method ("mean", "sum", "none")
        """
        super().__init__()

        self.reduction = reduction

        logger.info(f"CosineAlignmentLoss: reduction={reduction}")

    def forward(
        self,
        pred_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute cosine loss."""
        # Compute cosine similarity per token
        # Shape: (B, P)
        cos_sim = F.cosine_similarity(pred_tokens, target_tokens, dim=-1)

        # Convert to loss (1 - similarity)
        loss = 1.0 - cos_sim

        # Apply mask if provided
        if mask is not None:
            loss = loss.masked_fill(mask, 0.0)

            if self.reduction == "mean":
                num_valid = (~mask).sum()
                return loss.sum() / (num_valid + 1e-8)
            elif self.reduction == "sum":
                return loss.sum()
            else:
                return loss
        else:
            if self.reduction == "mean":
                return loss.mean()
            elif self.reduction == "sum":
                return loss.sum()
            else:
                return loss


class MSEAlignmentLoss(AlignmentLossBase):
    """
    Mean Squared Error alignment loss.

    Computes element-wise squared difference between predicted and target tokens.
    """

    def __init__(
        self,
        normalize: bool = False,
        reduction: str = "mean",
    ):
        """
        Initialize MSE loss.

        Args:
            normalize: Whether to L2-normalize tokens before computing loss
            reduction: Reduction method ("mean", "sum", "none")
        """
        super().__init__()

        self.normalize = normalize
        self.reduction = reduction

        logger.info(f"MSEAlignmentLoss: normalize={normalize}, reduction={reduction}")

    def forward(
        self,
        pred_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute MSE loss."""
        if self.normalize:
            pred_tokens = F.normalize(pred_tokens, p=2, dim=-1)
            target_tokens = F.normalize(target_tokens, p=2, dim=-1)

        # Compute MSE
        loss = (pred_tokens - target_tokens) ** 2  # (B, P, D)

        # Apply mask if provided
        if mask is not None:
            mask = mask.unsqueeze(-1).expand_as(loss)
            loss = loss.masked_fill(mask, 0.0)

            if self.reduction == "mean":
                num_valid = (~mask).sum()
                return loss.sum() / (num_valid + 1e-8)
            elif self.reduction == "sum":
                return loss.sum()
            else:
                return loss
        else:
            if self.reduction == "mean":
                return loss.mean()
            elif self.reduction == "sum":
                return loss.sum()
            else:
                return loss


class DirMagValAlignmentLoss(AlignmentLossBase):
    """
    Direction + Magnitude + Value alignment loss.

    - Direction: cosine loss on tokens with target norm > tau
    - Magnitude: absolute log-norm difference
    - Value: SmoothL1 on clamped values
    """

    def __init__(
        self,
        dir_weight: float = 1.0,
        mag_weight: float = 1.0,
        val_weight: float = 1.0,
        tau: float = 1.4,
        clamp_c: float = 1.2,
        eps: float = 1e-3,
        smooth_l1_beta: float = 0.2,
        reduction: str = "mean",
    ):
        super().__init__()

        self.dir_weight = dir_weight
        self.mag_weight = mag_weight
        self.val_weight = val_weight
        self.tau = tau
        self.clamp_c = clamp_c
        self.eps = eps
        self.smooth_l1_beta = smooth_l1_beta
        self.reduction = reduction
        self.value_loss = nn.SmoothL1Loss(beta=smooth_l1_beta, reduction=reduction)

        logger.info(
            "DirMagValAlignmentLoss: "
            f"dir={dir_weight}, mag={mag_weight}, val={val_weight}, "
            f"tau={tau}, clamp_c={clamp_c}, eps={eps}, beta={smooth_l1_beta}"
        )

    def _reduce_masked_mean(
        self,
        loss: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        masked_loss = loss.masked_fill(~valid_mask, 0.0)
        if self.reduction == "mean":
            num_valid = valid_mask.sum()
            return masked_loss.sum() / (num_valid + 1e-8)
        if self.reduction == "sum":
            return masked_loss.sum()
        return masked_loss

    def _compute_components(
        self,
        pred_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        t_norm = torch.linalg.norm(target_tokens, ord=2, dim=-1)
        p_norm = torch.linalg.norm(pred_tokens, ord=2, dim=-1)

        t_u = target_tokens / (t_norm.unsqueeze(-1) + self.eps)
        p_u = pred_tokens / (p_norm.unsqueeze(-1) + self.eps)

        cos_loss_tok = 1.0 - (t_u * p_u).sum(dim=-1)
        cos_mask = t_norm > self.tau
        loss_dir = self._reduce_masked_mean(cos_loss_tok, cos_mask)

        log_t = torch.log(t_norm + self.eps)
        log_p = torch.log(p_norm + self.eps)
        loss_mag = torch.abs(log_p - log_t)
        if self.reduction == "mean":
            loss_mag = loss_mag.mean()
        elif self.reduction == "sum":
            loss_mag = loss_mag.sum()

        pred_clamped = torch.clamp(pred_tokens, -self.clamp_c, self.clamp_c)
        target_clamped = torch.clamp(target_tokens, -self.clamp_c, self.clamp_c)
        loss_val = self.value_loss(pred_clamped, target_clamped)

        return {
            "dir": loss_dir,
            "mag": loss_mag,
            "val": loss_val,
        }

    def forward(
        self,
        pred_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        losses = self._compute_components(pred_tokens, target_tokens)
        total_loss = (
            self.dir_weight * losses["dir"]
            + self.mag_weight * losses["mag"]
            + self.val_weight * losses["val"]
        )
        return total_loss

    def compute_all(
        self,
        pred_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        losses = self._compute_components(pred_tokens, target_tokens)
        total_loss = (
            self.dir_weight * losses["dir"]
            + self.mag_weight * losses["mag"]
            + self.val_weight * losses["val"]
        )
        losses["total"] = total_loss
        return losses


class CombinedAlignmentLoss(AlignmentLossBase):
    """
    Combined alignment loss.

    Weighted combination of multiple loss functions.
    """

    def __init__(
        self,
        l1_weight: float = 1.0,
        cosine_weight: float = 0.0,
        mse_weight: float = 0.0,
        normalize_l1: bool = False,
        normalize_mse: bool = False,
    ):
        """
        Initialize combined loss.

        Args:
            l1_weight: Weight for L1 loss
            cosine_weight: Weight for cosine loss
            mse_weight: Weight for MSE loss
            normalize_l1: Whether to normalize tokens for L1 loss
            normalize_mse: Whether to normalize tokens for MSE loss
        """
        super().__init__()

        self.l1_weight = l1_weight
        self.cosine_weight = cosine_weight
        self.mse_weight = mse_weight

        # Initialize component losses
        self.losses = nn.ModuleDict()

        if l1_weight > 0:
            self.losses["l1"] = L1AlignmentLoss(normalize=normalize_l1)

        if cosine_weight > 0:
            self.losses["cosine"] = CosineAlignmentLoss()

        if mse_weight > 0:
            self.losses["mse"] = MSEAlignmentLoss(normalize=normalize_mse)

        logger.info(
            f"CombinedAlignmentLoss: l1={l1_weight}, cosine={cosine_weight}, mse={mse_weight}"
        )

    def forward(
        self,
        pred_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute combined loss."""
        total_loss = 0.0

        if self.l1_weight > 0:
            total_loss = total_loss + self.l1_weight * self.losses["l1"](
                pred_tokens, target_tokens, mask
            )

        if self.cosine_weight > 0:
            total_loss = total_loss + self.cosine_weight * self.losses["cosine"](
                pred_tokens, target_tokens, mask
            )

        if self.mse_weight > 0:
            total_loss = total_loss + self.mse_weight * self.losses["mse"](
                pred_tokens, target_tokens, mask
            )

        return total_loss

    def compute_all(
        self,
        pred_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all component losses for logging.

        Returns:
            Dictionary with loss names and values
        """
        losses: Dict[str, torch.Tensor] = {}
        total_loss = 0.0

        if self.l1_weight > 0:
            l1_loss = self.losses["l1"](pred_tokens, target_tokens, mask)
            losses["l1"] = l1_loss
            total_loss = total_loss + self.l1_weight * l1_loss

        if self.cosine_weight > 0:
            cosine_loss = self.losses["cosine"](pred_tokens, target_tokens, mask)
            losses["cosine"] = cosine_loss
            total_loss = total_loss + self.cosine_weight * cosine_loss

        if self.mse_weight > 0:
            mse_loss = self.losses["mse"](pred_tokens, target_tokens, mask)
            losses["mse"] = mse_loss
            total_loss = total_loss + self.mse_weight * mse_loss

        losses["total"] = total_loss

        return losses


def get_alignment_loss(
    loss_type: Literal["l1", "cosine", "mse", "combined", "dir_mag_val"],
    **kwargs,
) -> AlignmentLossBase:
    """
    Factory function to create alignment loss.

    Args:
        loss_type: Type of loss
        **kwargs: Additional arguments for loss

    Returns:
        Alignment loss module
    """
    if loss_type == "l1":
        return L1AlignmentLoss(**kwargs)
    elif loss_type == "cosine":
        return CosineAlignmentLoss(**kwargs)
    elif loss_type == "mse":
        return MSEAlignmentLoss(**kwargs)
    elif loss_type == "combined":
        return CombinedAlignmentLoss(**kwargs)
    elif loss_type == "dir_mag_val":
        return DirMagValAlignmentLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

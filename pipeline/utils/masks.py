"""Mask geometry shared by reconstruction preprocessing and optimization."""

from __future__ import annotations

import numpy as np
import torch


def mask_centroid(mask: np.ndarray) -> np.ndarray | None:
    support = np.asarray(mask, dtype=np.float32) > 0.5
    if not np.any(support):
        return None
    rows, columns = np.nonzero(support)
    return np.asarray([float(columns.mean()), float(rows.mean())], dtype=np.float32)


def silhouette_mask_loss_with_visible_region(
    *,
    pred_mask: torch.Tensor,
    gt_mask: torch.Tensor,
    valid_weight: torch.Tensor,
    loss_type: str,
) -> torch.Tensor:
    """Compute the shared object silhouette loss for a precomputed visible region."""
    return silhouette_mask_batch_losses_with_visible_region(
        pred_masks=pred_mask.unsqueeze(0),
        gt_masks=gt_mask.unsqueeze(0),
        valid_weights=valid_weight.unsqueeze(0),
        loss_type=loss_type,
    )[0]


def silhouette_mask_batch_losses_with_visible_region(
    *,
    pred_masks: torch.Tensor,
    gt_masks: torch.Tensor,
    valid_weights: torch.Tensor,
    loss_type: str,
) -> torch.Tensor:
    """Compute one silhouette loss per frame."""
    # Ground-truth masks are semantically binary.  Shared loaders already
    # return 0/1, while this boundary normalization prevents a legacy 0/255
    # tensor from silently scaling the reconstruction objective by 255.
    gt_binary = (gt_masks > 0.5).to(dtype=pred_masks.dtype)
    gt_visible = gt_binary * valid_weights
    pred_visible = pred_masks.float() * valid_weights
    mask_loss_type = str(loss_type).strip().lower()
    if mask_loss_type == "d3dhoi":
        pred_fg = (pred_visible > 0.0).detach().to(dtype=pred_visible.dtype)
        diff_sq = ((pred_visible - gt_visible) ** 2) * valid_weights
        gt_term = (gt_visible * diff_sq).mean(dim=(1, 2))
        pred_term = (pred_fg * diff_sq).mean(dim=(1, 2))
        full_term = diff_sq.mean(dim=(1, 2))
        return 0.3 * pred_term + 0.6 * gt_term + 0.1 * full_term
    if mask_loss_type in {"3dhoi", "silhouette_dice"}:
        diff_sq = ((pred_visible - gt_visible) ** 2) * valid_weights
        silhouette_loss = diff_sq.sum(dim=(1, 2)) / gt_visible.sum(dim=(1, 2)).clamp_min(1.0)
        pred_flat = pred_visible.flatten(start_dim=1)
        gt_flat = gt_visible.flatten(start_dim=1)
        dice_numer = 2.0 * (pred_flat * gt_flat).sum(-1)
        dice_denom = pred_flat.sum(-1) + gt_flat.sum(-1)
        dice_loss = 1.0 - (dice_numer + 1.0) / (dice_denom + 1.0)
        return silhouette_loss + dice_loss
    raise RuntimeError(
        "Mask loss type must be one of d3dhoi, 3dhoi, or silhouette_dice; "
        f"got {loss_type!r}"
    )

from __future__ import annotations

import torch
import torch.nn.functional as F


def _apply_valid_mask(tensor: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    return tensor if valid_mask is None else tensor * valid_mask


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    probs = _apply_valid_mask(probs, valid_mask)
    targets = _apply_valid_mask(targets, valid_mask)
    dims = tuple(range(1, probs.ndim))
    intersection = torch.sum(probs * targets, dim=dims)
    union = torch.sum(probs, dim=dims) + torch.sum(targets, dim=dims)
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    alpha: float = 0.25,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * torch.pow(1.0 - pt, gamma) * bce
    if valid_mask is not None:
        loss = loss * valid_mask
        return loss.sum() / (valid_mask.sum() + 1e-6)
    return loss.mean()


def tversky_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.3,
    beta: float = 0.7,
    eps: float = 1e-6,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    probs = _apply_valid_mask(probs, valid_mask)
    targets = _apply_valid_mask(targets, valid_mask)
    dims = tuple(range(1, probs.ndim))
    tp = torch.sum(probs * targets, dim=dims)
    fp = torch.sum(probs * (1.0 - targets), dim=dims)
    fn = torch.sum((1.0 - probs) * targets, dim=dims)
    score = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return 1.0 - score.mean()


def segmentation_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mode: str = "bce_dice",
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.25,
    tversky_alpha: float = 0.3,
    tversky_beta: float = 0.7,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if mode == "dice_ce":
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        if valid_mask is not None:
            bce = (bce * valid_mask).sum() / (valid_mask.sum() + 1e-6)
        else:
            bce = bce.mean()
        return dice_loss(logits, targets, valid_mask=valid_mask) + bce
    if mode == "bce_dice":
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        if valid_mask is not None:
            bce = (bce * valid_mask).sum() / (valid_mask.sum() + 1e-6)
        else:
            bce = bce.mean()
        return bce + dice_loss(logits, targets, valid_mask=valid_mask)
    if mode == "dice_focal":
        return dice_loss(logits, targets, valid_mask=valid_mask) + focal_loss(
            logits,
            targets,
            gamma=focal_gamma,
            alpha=focal_alpha,
            valid_mask=valid_mask,
        )
    if mode == "dice_tversky":
        return dice_loss(logits, targets, valid_mask=valid_mask) + tversky_loss(
            logits,
            targets,
            alpha=tversky_alpha,
            beta=tversky_beta,
            valid_mask=valid_mask,
        )
    if mode == "dice_focal_tversky":
        return (
            dice_loss(logits, targets, valid_mask=valid_mask)
            + focal_loss(logits, targets, gamma=focal_gamma, alpha=focal_alpha, valid_mask=valid_mask)
            + tversky_loss(logits, targets, alpha=tversky_alpha, beta=tversky_beta, valid_mask=valid_mask)
        )
    raise ValueError(f"Unsupported segmentation loss mode: {mode}")


def inter_slice_consistency_loss(logits: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    if probs.shape[2] < 2:
        return probs.new_tensor(0.0)
    if valid_mask is not None:
        pair_mask = valid_mask[:, :, 1:] * valid_mask[:, :, :-1]
        diff = (probs[:, :, 1:] - probs[:, :, :-1]) * pair_mask
        return (diff * diff).sum() / (pair_mask.sum() + 1e-6)
    return F.mse_loss(probs[:, :, 1:], probs[:, :, :-1])


def projection_scl_loss(
    features: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 0.1,
    valid_mask: torch.Tensor | None = None,
    foreground_bin_edges: torch.Tensor | None = None,
    second_features: torch.Tensor | None = None,
    batch_stats: dict | None = None,
) -> torch.Tensor:
    pooled_feat = features.flatten(2).mean(dim=-1)
    pooled_feat = F.normalize(pooled_feat, dim=1)

    if valid_mask is not None:
        foreground_fraction = (targets * valid_mask).flatten(2).sum(dim=-1) / (
            valid_mask.flatten(2).sum(dim=-1) + 1e-6
        )
    else:
        foreground_fraction = targets.flatten(2).mean(dim=-1)

    if foreground_bin_edges is not None:
        edges = foreground_bin_edges.to(device=features.device, dtype=foreground_fraction.dtype)
        labels = torch.bucketize(foreground_fraction.squeeze(1), edges)
    else:
        # Backward-compatible binary grouping used by the original configs.
        labels = (foreground_fraction > 0.01).float().squeeze(1)
    if second_features is not None:
        if second_features.shape != features.shape or labels.numel() != features.shape[0]:
            raise ValueError("Expected paired feature maps and one foreground label per sample")
        if temperature <= 0:
            raise ValueError("Temperature must be positive")
        # Both views use the original mask's bin. Exclude self from the denominator.
        with torch.autocast(device_type=features.device.type, enabled=False):
            pooled = [view.float().flatten(2).mean(-1) for view in (features, second_features)]
            z = F.normalize(torch.cat(pooled), dim=1)
            bins = labels.repeat(2)
            same = bins[:, None] == bins[None, :]
            diagonal = torch.eye(len(bins), device=z.device, dtype=torch.bool)
            positive = same & ~diagonal
            valid = positive.any(1) & (~same).any(1)
            if batch_stats is not None:
                batch_stats["has_negatives"] = valid.any().item()
            scores = (z @ z.T) / temperature
            log_p = F.log_softmax(scores.masked_fill(diagonal, -torch.inf), dim=1)
            per_anchor = -log_p.masked_fill(~positive, 0).sum(1) / positive.sum(1)
            # A single occupied bin gives a differentiable zero, including a final singleton.
            return (per_anchor * valid).sum() / valid.sum().clamp_min(1)

    if labels.numel() < 2:
        return pooled_feat.new_tensor(0.0)

    sim = torch.matmul(pooled_feat, pooled_feat.t()) / temperature
    sim = sim - torch.max(sim, dim=1, keepdim=True).values.detach()

    label_matrix = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    identity = torch.eye(label_matrix.shape[0], device=label_matrix.device)
    positives = label_matrix - identity
    exp_sim = torch.exp(sim) * (1.0 - identity)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-6)
    positive_count = positives.sum(dim=1)
    valid = positive_count > 0
    if not valid.any():
        return pooled_feat.new_tensor(0.0)
    mean_log_prob_pos = (positives * log_prob).sum(dim=1) / (positive_count + 1e-6)
    return -mean_log_prob_pos[valid].mean()


def unlabeled_consistency_loss(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(torch.sigmoid(logits_a), torch.sigmoid(logits_b))

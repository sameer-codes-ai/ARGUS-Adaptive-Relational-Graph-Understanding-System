from __future__ import annotations
from typing import Optional
import torch
import torch.nn.functional as F


def _masked_topk_pool(
    scores: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Pool frame-level scores to clip-level using top-k mean over valid frames."""
    if scores.shape[0] == 0:
        return scores.new_zeros((0,))
    t = scores.shape[1]
    if valid_mask is None:
        k = 1 if t <= 3 else max(1, t // 4)
        if k == 1:
            return scores.max(dim=1).values
        return scores.topk(k, dim=1).values.mean(dim=1)

    mask = valid_mask.to(device=scores.device, dtype=torch.bool)
    valid_len = mask.sum(dim=1)
    has_valid = valid_len > 0
    safe_len = valid_len.clamp(min=1)
    k_per_sample = torch.where(
        safe_len <= 3,
        torch.ones_like(safe_len),
        (safe_len // 4).clamp(min=1),
    )
    fill_val = scores.detach().min() - 10.0
    masked_scores = torch.where(mask, scores, fill_val)
    sorted_scores, _ = masked_scores.sort(dim=1, descending=True)
    col_idx = torch.arange(t, device=scores.device).unsqueeze(0)
    topk_mask = col_idx < k_per_sample.unsqueeze(1)
    selected = torch.where(topk_mask, sorted_scores, scores.new_zeros(()))
    pooled = selected.sum(dim=1) / k_per_sample.to(scores.dtype)
    if not has_valid.all():
        pooled = torch.where(has_valid, pooled, scores.mean(dim=1))
    return pooled


def mil_ranking_loss(
    normal_scores: torch.Tensor,
    abnormal_scores: torch.Tensor,
    margin: float = 0.6,
    normal_mask: Optional[torch.Tensor] = None,
    abnormal_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if len(normal_scores) == 0 or len(abnormal_scores) == 0:
        dev = normal_scores.device if len(normal_scores) > 0 else abnormal_scores.device
        return torch.tensor(0.0, device=dev)
    norm_pool = _masked_topk_pool(normal_scores, normal_mask)
    abn_pool = _masked_topk_pool(abnormal_scores, abnormal_mask)
    pairwise = F.relu(margin - (abn_pool[:, None] - norm_pool[None, :]))
    return pairwise.mean()


def anomaly_loss(
    pred_scores: torch.Tensor,
    targets: torch.Tensor,
    smoothness_weight: float = 0.1,
    sparsity_weight: float = 0.01,
    mil_weight: float = 0.5,
    valid_mask: Optional[torch.Tensor] = None,
):
    if valid_mask is not None:
        valid_mask = valid_mask.to(device=pred_scores.device, dtype=torch.bool)

    video_scores = _masked_topk_pool(pred_scores, valid_mask)
    # Affine shrink into [1e-6, 1 - 1e-6] preserves non-zero gradients across all of [0, 1]
    scores_safe = video_scores * (1.0 - 2e-6) + 1e-6
    bce = F.binary_cross_entropy(scores_safe, targets.float())

    if pred_scores.shape[1] > 1:
        diff = pred_scores[:, 1:] - pred_scores[:, :-1]
        if valid_mask is not None:
            pair_mask = valid_mask[:, 1:] & valid_mask[:, :-1]
            if pair_mask.any():
                pair_f = pair_mask.to(dtype=diff.dtype)
                smooth = ((diff ** 2) * pair_f).sum() / pair_f.sum().clamp(min=1.0)
            else:
                smooth = pred_scores.new_tensor(0.0)
        else:
            smooth = (diff ** 2).mean()
    else:
        smooth = pred_scores.new_tensor(0.0)

    if valid_mask is not None:
        if valid_mask.any():
            vm_f = valid_mask.to(dtype=pred_scores.dtype)
            sparse = (pred_scores * vm_f).sum() / vm_f.sum().clamp(min=1.0)
        else:
            sparse = pred_scores.new_tensor(0.0)
    else:
        sparse = pred_scores.mean()

    # MIL Ranking loss if batch contains both normal (0) and abnormal (1) clips
    abnormal_mask = (targets > 0.5)
    normal_mask = ~abnormal_mask
    if abnormal_mask.any() and normal_mask.any() and mil_weight > 0.0:
        norm_idx = torch.nonzero(normal_mask, as_tuple=False).squeeze(-1).contiguous()
        abn_idx = torch.nonzero(abnormal_mask, as_tuple=False).squeeze(-1).contiguous()
        nm = valid_mask.index_select(0, norm_idx) if valid_mask is not None else None
        am = valid_mask.index_select(0, abn_idx) if valid_mask is not None else None
        mil_loss = mil_ranking_loss(
            pred_scores.index_select(0, norm_idx),
            pred_scores.index_select(0, abn_idx),
            normal_mask=nm,
            abnormal_mask=am,
        )
    else:
        mil_loss = pred_scores.new_tensor(0.0)

    total = bce + smoothness_weight * smooth + sparsity_weight * sparse + mil_weight * mil_loss
    return total, {
        'bce': bce.item(),
        'smooth': smooth.item(),
        'sparse': sparse.item(),
        'mil': mil_loss.item(),
        'total': total.item(),
    }


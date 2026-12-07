"""
Adaptive Frame-Sampling Controller.

Implements Module 1 of the ARGUS research design:
  - Dynamically selects informative keyframes from video streams.
  - Combines motion magnitude (velocity), gradient energy, histogram-based temporal entropy,
    and frame differencing.
  - Guarantees minimum temporal coverage via max_frame_gap.
  - Computes dynamic attention modulation factors for the temporal transformer based on
    spatial movement velocity and temporal entropy.
"""

from __future__ import annotations
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveSampler(nn.Module):
    def __init__(self, threshold: float = 0.12, max_gap: int = 4, uniform_sampling: bool = False):
        super().__init__()
        self.threshold = threshold
        self.max_gap = max_gap
        self.uniform_sampling = bool(uniform_sampling)

    def importance_scores(self, frames: torch.Tensor) -> torch.Tensor:
        b, t = frames.shape[:2]
        # Compute in float32 to prevent fp16 overflow/NaN in histogram and entropy terms
        gray = frames.mean(dim=2).float()
        if t <= 1:
            return torch.ones((b, t), device=frames.device, dtype=torch.float32)

        # Spatial movement velocity proxy (inter-frame diff)
        diff = (gray[:, 1:] - gray[:, :-1]).abs().mean(dim=(-1, -2))
        grad_x = (gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs().mean(dim=(-1, -2))
        grad_y = (gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs().mean(dim=(-1, -2))
        spatial_energy = (grad_x + grad_y)[:, 1:]

        # Histogram-based temporal entropy and L1 histogram divergence (32 bins)
        bins = 32
        quantized = (gray * (bins - 1)).long().clamp(0, bins - 1)
        flat_q = quantized.flatten(2)  # (B, T, H*W)
        hist = torch.zeros(b, t, bins, device=frames.device, dtype=torch.float32)
        hist.scatter_add_(2, flat_q, torch.ones_like(flat_q, dtype=torch.float32))
        p = hist / hist.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        p_curr = p[:, 1:]
        p_prev = p[:, :-1]
        entropy = -(p_curr * p_curr.clamp(min=1e-8).log()).sum(dim=-1)  # (B, T-1)

        # Strictly causal prefix standardization so frame t never sees frames > t
        steps = torch.arange(1, t, device=frames.device, dtype=torch.float32).view(1, -1)
        prefix_mean = entropy.cumsum(dim=1) / steps
        prefix_sq_mean = entropy.pow(2).cumsum(dim=1) / steps
        prefix_std = torch.sqrt((prefix_sq_mean - prefix_mean.pow(2)).clamp(min=0.0))
        entropy = (entropy - prefix_mean) / (prefix_std + 1e-6)

        # L1 divergence between consecutive frame intensity histograms (in [0, 1])
        hist_diff = 0.5 * (p_curr - p_prev).abs().sum(dim=-1)

        step_score = diff + 0.3 * spatial_energy + 0.1 * F.relu(entropy) + 0.2 * hist_diff
        # Frame 0 depends solely on frame 0 spatial gradient energy (strictly causal at t=0)
        first = 0.3 * (grad_x[:, :1] + grad_y[:, :1])
        scores = torch.cat([first, step_score], dim=1)
        return scores

    def select(self, frames: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        b, t = frames.shape[:2]
        if t <= 0:
            raise ValueError(f"frames must have T >= 1, got T={t}")
        if self.uniform_sampling:
            selected_batches = [torch.arange(t, device=frames.device, dtype=torch.long) for _ in range(b)]
            scores = torch.ones((b, t), device=frames.device, dtype=torch.float32)
            return selected_batches, scores
        scores = self.importance_scores(frames)
        above_mask = (scores >= self.threshold).cpu().tolist()
        selected_batches = []
        for i in range(b):
            row = above_mask[i]
            chosen = [0]
            last = 0
            for k in range(1, t):
                gap = k - last
                if row[k] or gap >= self.max_gap or k == t - 1:
                    chosen.append(k)
                    last = k
            selected_batches.append(torch.tensor(chosen, device=frames.device, dtype=torch.long))
        return selected_batches, scores

    def compute_attention_modulation(
        self,
        scores: torch.Tensor,
        selected_batches: List[torch.Tensor],
        max_t: int
    ) -> torch.Tensor:
        """
        Dynamically computes causal transformer attention modulation weights (B, max_t)
        based on spatial movement velocity and temporal entropy.
        """
        b = len(selected_batches)
        if self.uniform_sampling:
            return torch.ones((b, max_t), device=scores.device, dtype=scores.dtype)
        mod_weights = torch.full((b, max_t), 0.5, device=scores.device, dtype=scores.dtype)
        for i in range(b):
            chosen = selected_batches[i]
            chosen_idx = torch.as_tensor(chosen, device=scores.device, dtype=torch.long)
            s = scores[i].index_select(0, chosen_idx).float()
            k = s.shape[0]
            if k == 0:
                continue
            # Strictly causal prefix normalization (position j uses only 0..j)
            steps = torch.arange(1, k + 1, device=s.device, dtype=torch.float32)
            prefix_mean = s.cumsum(dim=0) / steps
            prefix_sq_mean = s.pow(2).cumsum(dim=0) / steps
            prefix_std = torch.sqrt((prefix_sq_mean - prefix_mean.pow(2)).clamp(min=0.0))
            s_norm = (s - prefix_mean) / (prefix_std + 1e-6)
            m = torch.sigmoid(s_norm).to(dtype=scores.dtype)
            if k <= max_t:
                mod_weights[i, :k] = m
            else:
                mod_weights[i] = m[:max_t]
        return mod_weights

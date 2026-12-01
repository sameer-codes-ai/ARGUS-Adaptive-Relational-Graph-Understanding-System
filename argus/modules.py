"""
Neural Building Blocks for ARGUS.

Implements Modules 4, 5, 6, 7 of the ARGUS research design:
  - GraphVisualFusion: Cross-attention and gated residual between visual and graph tokens.
  - GraphGuidedPruner: Topology-guided token scoring and retention.
  - TemporalMemory: Bounded FIFO streaming buffer.
  - TemporalEncoder: Causal Multi-Head Transformer Encoder with Dynamic Attention Modulation.
"""

from __future__ import annotations
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphVisualFusion(nn.Module):
    """
    Fuses dense visual patch tokens with structural scene graph embeddings
    via gated cross-attention.
    """
    def __init__(self, visual_dim: int = 192, graph_dim: int = 128, heads: int = 4):
        super().__init__()
        self.g_proj = nn.Linear(graph_dim, visual_dim)
        self.attn = nn.MultiheadAttention(embed_dim=visual_dim, num_heads=heads, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(visual_dim * 2, visual_dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(visual_dim)

    def forward(
        self,
        visual_tokens: torch.Tensor,
        graph_tokens: torch.Tensor,
        return_g_proj: bool = False,
    ):
        if visual_tokens.ndim == 2:
            visual_tokens = visual_tokens.unsqueeze(0)
        if graph_tokens.ndim == 2:
            graph_tokens = graph_tokens.unsqueeze(0)

        g_proj = self.g_proj(graph_tokens)
        if g_proj.shape[1] == 0:
            fused = self.norm(visual_tokens)
        else:
            attended, _ = self.attn(visual_tokens, g_proj, g_proj)
            gate_val = self.gate(torch.cat([visual_tokens, attended], dim=-1))
            fused = self.norm(visual_tokens + gate_val * attended)
        if return_g_proj:
            return fused, g_proj
        return fused


class GraphGuidedPruner(nn.Module):
    """
    Prunes uninformative visual background tokens guided by graph affinity.
    """
    def __init__(self, visual_dim: int = 192, keep_ratio: float = 0.5):
        super().__init__()
        self.score_net = nn.Sequential(
            nn.Linear(visual_dim, visual_dim // 2),
            nn.GELU(),
            nn.Linear(visual_dim // 2, 1)
        )
        self.keep_ratio = keep_ratio

    def forward(
        self,
        tokens: torch.Tensor,
        graph_affinity: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scores = self.score_net(tokens).squeeze(-1)
        if graph_affinity is not None:
            scores = scores + 0.3 * graph_affinity

        p = tokens.shape[1]
        k = max(1, int(p * self.keep_ratio))
        topk_scores, topk_indices = torch.topk(scores, k=k, dim=1)
        topk_indices_exp = topk_indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
        gathered = torch.gather(tokens, dim=1, index=topk_indices_exp)
        weights = F.softmax(topk_scores, dim=-1).unsqueeze(-1)
        pruned_tokens = gathered * weights
        return pruned_tokens, topk_scores, topk_indices


class TemporalMemory(nn.Module):
    """
    Bounded streaming FIFO memory bank for causal video evaluation.
    """
    def __init__(self, dim: int = 192, size: int = 16):
        super().__init__()
        self.dim = dim
        self.size = size
        self.register_buffer('bank', None, persistent=False)
        self.register_buffer('bank_mask', None, persistent=False)

    def reset(self) -> None:
        self.bank = None
        self.bank_mask = None

    def forward(
        self,
        latest: torch.Tensor,
        update: bool = True,
        valid_mask: Optional[torch.Tensor] = None,
        return_mask: bool = False,
    ):
        b, t_cur, d = latest.shape
        if valid_mask is None:
            c_mask = torch.ones((b, t_cur), device=latest.device, dtype=torch.bool)
        else:
            c_mask = valid_mask.to(device=latest.device, dtype=torch.bool)

        # Bypass reading/updating bank when update=False (stream=False) or size <= 0
        if not update or self.size <= 0:
            if return_mask:
                return latest, c_mask
            return latest

        if self.bank is not None and (self.bank.shape[0] != b or self.bank.shape[-1] != d):
            self.bank = None
            self.bank_mask = None

        if self.bank is None:
            enriched = latest
            full_mask = c_mask
            prev_bank = None
            prev_mask = None
        else:
            prev_bank = self.bank.to(device=latest.device, dtype=latest.dtype)
            prev_mask = (
                self.bank_mask.to(device=latest.device, dtype=torch.bool)
                if self.bank_mask is not None
                else torch.ones(prev_bank.shape[:2], device=latest.device, dtype=torch.bool)
            )
            enriched = torch.cat([prev_bank, latest], dim=1)
            full_mask = torch.cat([prev_mask, c_mask], dim=1)

        with torch.no_grad():
            # Exclude padded frames from bank updates per batch item
            per_item = []
            max_len = 0
            for i in range(b):
                parts = []
                if prev_bank is not None and prev_mask is not None:
                    p_idx = torch.nonzero(prev_mask[i], as_tuple=False).squeeze(-1).contiguous()
                    if p_idx.numel() > 0:
                        parts.append(prev_bank[i].index_select(0, p_idx))
                c_idx = torch.nonzero(c_mask[i], as_tuple=False).squeeze(-1).contiguous()
                if c_idx.numel() > 0:
                    parts.append(latest[i].index_select(0, c_idx).detach())
                combined_i = torch.cat(parts, dim=0)[-self.size:] if parts else latest.new_zeros((0, d))
                per_item.append(combined_i)
                if combined_i.shape[0] > max_len:
                    max_len = combined_i.shape[0]

            if max_len == 0:
                self.bank = None
                self.bank_mask = None
            else:
                new_bank = latest.new_zeros((b, max_len, d))
                new_mask = torch.zeros((b, max_len), device=latest.device, dtype=torch.bool)
                for i, seq in enumerate(per_item):
                    l_i = seq.shape[0]
                    if l_i > 0:
                        # Right-align valid memory so most recent tokens stay adjacent to current clip
                        new_bank[i, max_len - l_i:] = seq
                        new_mask[i, max_len - l_i:] = True
                self.bank = new_bank
                self.bank_mask = new_mask

        if return_mask:
            return enriched, full_mask
        return enriched


class _ModulatedTransformerEncoderLayer(nn.TransformerEncoderLayer):
    """
    TransformerEncoderLayer that bypasses PyTorch's C++ MHA fastpath, which
    mishandles non-binary 3D float additive attention masks in eval/no_grad mode.
    """
    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        x = src
        if self.norm_first:
            x = x + self._sa_block(
                self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal
            )
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(
                x + self._sa_block(x, src_mask, src_key_padding_mask, is_causal=is_causal)
            )
            x = self.norm2(x + self._ff_block(x))
        return x


class TemporalEncoder(nn.Module):
    """
    Causal Temporal Transformer with Dynamic Attention Modulation.
    Modulates attention logits based on spatial movement velocity and temporal entropy.
    """
    def __init__(self, dim: int, layers: int, heads: int):
        super().__init__()
        self.heads = heads
        layer = _ModulatedTransformerEncoderLayer(
            dim, heads, dim * 4, dropout=0.1, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(
        self,
        x: torch.Tensor,
        modulation: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t = x.shape[:2]
        # Base causal upper-triangular mask
        causal_mask = torch.triu(torch.full((t, t), float('-inf'), device=x.device, dtype=x.dtype), 1)

        if modulation is not None:
            # Dynamic attention modulation injected as additive attention logit bias
            if modulation.shape[1] < t:
                pad = torch.full((b, t - modulation.shape[1]), 0.5, device=x.device, dtype=x.dtype)
                mod_full = torch.cat([pad, modulation.to(device=x.device, dtype=x.dtype)], dim=1)
            else:
                mod_full = modulation[:, -t:].to(device=x.device, dtype=x.dtype)
            # Bias attended keys in [-1, 1] (0.5 -> 0.0 neutral)
            key_bias = ((mod_full - 0.5) * 2.0).unsqueeze(1).expand(b, t, t)
            attn_mask = (causal_mask.unsqueeze(0) + key_bias).unsqueeze(1).expand(b, self.heads, t, t)
            attn_mask = attn_mask.reshape(b * self.heads, t, t)
        else:
            attn_mask = causal_mask

        pad_mask = None
        if src_key_padding_mask is not None:
            if src_key_padding_mask.dtype == torch.bool:
                pad_mask = torch.zeros_like(src_key_padding_mask, dtype=attn_mask.dtype)
                pad_mask = pad_mask.masked_fill(src_key_padding_mask, float('-inf'))
            else:
                pad_mask = src_key_padding_mask.to(device=x.device, dtype=attn_mask.dtype)

        return self.encoder(x, mask=attn_mask, src_key_padding_mask=pad_mask)

"""
Explainability Engine — Multi-modal anomaly attribution.

Implements Module 9 of the ARGUS research design:
  - Temporal attention map extraction from the causal transformer.
  - GNN gradient-based node importance attribution.
  - Spatial heatmap generation from bounding-box importances.

Usage::

    from argus.explain import ExplainabilityEngine

    engine = ExplainabilityEngine(model)
    engine.register_hooks()
    result = engine.compute_node_attribution(clip_batch)
    heatmap = engine.generate_spatial_heatmap(frame, boxes, importances)
    engine.cleanup()
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import torch


class ExplainabilityEngine:
    """Multi-modal explainability for ARGUS anomaly predictions."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self._hooks: list = []
        self._orig_forwards: list = []
        self._attention_maps: Dict[str, torch.Tensor] = {}

    # ── Hook management ───────────────────────────────────────────────
    def register_hooks(self) -> None:
        """Register forward hooks on the temporal encoder to capture attention weights."""
        self._clear_hooks()
        encoder = self.model.temporal_encoder.encoder
        for idx, layer in enumerate(encoder.layers):
            self_attn = layer.self_attn
            orig_forward = self_attn.forward

            def _wrapped_forward(*args, _orig=orig_forward, **kwargs):
                # nn.TransformerEncoderLayer._sa_block passes need_weights=False;
                # override so MultiheadAttention returns per-head attention weights.
                if len(args) >= 5:
                    args_list = list(args)
                    args_list[4] = True
                    if len(args_list) >= 7:
                        args_list[6] = False
                    else:
                        kwargs["average_attn_weights"] = False
                    args = tuple(args_list)
                else:
                    kwargs["need_weights"] = True
                    kwargs["average_attn_weights"] = False
                return _orig(*args, **kwargs)

            self_attn.forward = _wrapped_forward
            self._orig_forwards.append((self_attn, orig_forward))

            hook = self_attn.register_forward_hook(
                self._make_hook(f"temporal_layer_{idx}")
            )
            self._hooks.append(hook)

    def _make_hook(self, name: str):
        def _hook(_module, _input, output):
            if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                self._attention_maps[name] = output[1].detach()
        return _hook

    def _clear_hooks(self) -> None:
        for self_attn, orig_forward in self._orig_forwards:
            self_attn.forward = orig_forward
        self._orig_forwards.clear()
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._attention_maps.clear()

    def cleanup(self) -> None:
        """Remove all registered hooks."""
        self._clear_hooks()

    # ── Node attribution ──────────────────────────────────────────────
    @torch.enable_grad()
    def compute_node_attribution(
        self, frames: torch.Tensor, target_frame_idx: int = -1
    ) -> Dict:
        """
        Gradient-based importance attribution for graph nodes.

        Args:
            frames: ``(1, T, 3, H, W)`` single-clip input.
            target_frame_idx: index into the predicted score sequence to
                differentiate (``-1`` uses the frame with the highest score).
        Returns:
            dict with ``scores``, ``node_importances``, ``attention_maps``,
            ``sampled_indices``, ``boxes``.
        """
        if frames.ndim != 5 or frames.shape[0] != 1:
            raise ValueError(
                f"compute_node_attribution expects single-clip input of shape (1, T, C, H, W), got {tuple(frames.shape)}"
            )

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        memory = getattr(self.model, "memory", None)
        has_memory = memory is not None and hasattr(memory, "bank")
        has_bank_mask = memory is not None and hasattr(memory, "bank_mask")
        saved_bank = None
        saved_bank_mask = None
        if has_memory:
            saved_bank = memory.bank.detach().clone() if memory.bank is not None else None
            memory.bank = None
        if has_bank_mask:
            saved_bank_mask = memory.bank_mask.detach().clone() if memory.bank_mask is not None else None
            memory.bank_mask = None

        try:
            out = self.model(frames)

            # Retain gradients on non-leaf node embeddings for gradient-based attribution
            if out.node_importance:
                for clip_embs in out.node_importance:
                    if isinstance(clip_embs, list):
                        for emb in clip_embs:
                            if isinstance(emb, torch.Tensor) and emb.requires_grad:
                                emb.retain_grad()
                    elif isinstance(clip_embs, torch.Tensor) and clip_embs.requires_grad:
                        clip_embs.retain_grad()

            scores = out.scores[0]
            if target_frame_idx == -1:
                target = scores.max()
            else:
                target = scores[target_frame_idx]
            target.backward(retain_graph=False)

            node_importances: List[Optional[torch.Tensor]] = []
            if out.node_importance and len(out.node_importance) > 0:
                clip_node_imp = out.node_importance[0]
                if isinstance(clip_node_imp, list):
                    for emb in clip_node_imp:
                        if isinstance(emb, torch.Tensor) and emb.grad is not None:
                            node_importances.append(emb.grad.norm(dim=-1).detach().cpu())
                        else:
                            node_importances.append(None)
                elif isinstance(clip_node_imp, torch.Tensor) and clip_node_imp.grad is not None:
                    node_importances.append(clip_node_imp.grad.norm(dim=-1).detach().cpu())

            sampled = (
                out.sampled_indices[0].cpu().tolist()
                if isinstance(out.sampled_indices[0], torch.Tensor)
                else list(out.sampled_indices[0])
            )

            boxes_list = []
            if out.boxes and len(out.boxes) > 0:
                clip_boxes = out.boxes[0]
                if isinstance(clip_boxes, list):
                    boxes_list = [
                        b.detach().cpu().numpy() if isinstance(b, torch.Tensor) else np.asarray(b)
                        for b in clip_boxes
                    ]

            return {
                "scores": scores.detach().cpu().numpy(),
                "node_importances": node_importances,
                "attention_maps": {
                    k: v.cpu().numpy() for k, v in self._attention_maps.items()
                },
                "sampled_indices": sampled,
                "boxes": boxes_list,
            }
        finally:
            if has_memory:
                memory.bank = saved_bank
            if has_bank_mask:
                memory.bank_mask = saved_bank_mask
            self.model.zero_grad(set_to_none=True)

    # ── Temporal attention ────────────────────────────────────────────
    def get_temporal_attention_map(self) -> Optional[np.ndarray]:
        """
        Return the ``(T, T)`` average temporal attention matrix from the
        last forward pass, or ``None`` if no hooks were active.
        """
        if not self._attention_maps:
            return None

        layers = []
        for attn in self._attention_maps.values():
            if attn.ndim == 4:          # (B, heads, T, T)
                layers.append(attn[0].mean(dim=0).cpu().numpy())
            elif attn.ndim == 3:        # (B*heads, T, T)
                layers.append(attn.mean(dim=0).cpu().numpy())
            elif attn.ndim == 2:
                layers.append(attn.cpu().numpy())
        return np.mean(layers, axis=0) if layers else None

    # ── Spatial heatmap ───────────────────────────────────────────────
    @staticmethod
    def generate_spatial_heatmap(
        frame: torch.Tensor,
        boxes: torch.Tensor,
        importances: torch.Tensor,
    ) -> np.ndarray:
        """
        Paint a ``(H, W)`` saliency heatmap from bounding-box importances.

        Args:
            frame: ``(3, H, W)`` reference frame (used only for its size).
            boxes: ``(N, 4)`` normalised ``xyxy`` boxes.
            importances: ``(N,)`` importance scores.
        Returns:
            ``(H, W)`` heatmap normalised to ``[0, 1]``.
        """
        h, w = frame.shape[-2:]
        heatmap = np.zeros((h, w), dtype=np.float32)
        if len(boxes) == 0 or len(importances) == 0:
            return heatmap

        imp = importances.detach().cpu().numpy() if isinstance(importances, torch.Tensor) else np.asarray(importances)
        imp = np.asarray(imp, dtype=np.float32)
        imp = np.nan_to_num(imp, nan=0.0, posinf=1.0, neginf=0.0)
        imp = np.clip(imp, 0.0, None)
        max_imp = float(imp.max()) if imp.size > 0 else 0.0
        if max_imp > 0.0:
            imp = imp / max_imp
        imp = np.clip(imp, 0.0, 1.0)

        bx = boxes.detach().cpu().numpy() if isinstance(boxes, torch.Tensor) else np.asarray(boxes)
        for box, score in zip(bx, imp):
            x1 = max(0, min(w, int(math.floor(float(box[0]) * w))))
            y1 = max(0, min(h, int(math.floor(float(box[1]) * h))))
            x2 = max(0, min(w, int(math.ceil(float(box[2]) * w))))
            y2 = max(0, min(h, int(math.ceil(float(box[3]) * h))))
            if x2 > x1 and y2 > y1:
                heatmap[y1:y2, x1:x2] = np.maximum(heatmap[y1:y2, x1:x2], float(score))
        return heatmap

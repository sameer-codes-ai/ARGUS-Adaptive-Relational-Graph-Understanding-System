"""
Dynamic Scene Graph Generation & Relational Edge-Conditioned Graph Attention (EdgeGAT).

Implements Modules 3 & 4 of the ARGUS research design:
  - Bounding box detection and dynamic interaction scene graph construction.
  - Models Person-to-Person and Person-to-Object relationships explicitly in edge attributes.
  - Vectorized Multi-Head Edge-Conditioned Graph Attention Network (EdgeGAT).
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class GridDetector:
    """Fast non-learned heuristic detector using spatial gradient and variance."""
    def __init__(self, max_objects: int = 12):
        self.max_objects = max_objects

    @torch.no_grad()
    def _detect_batch_tensor(self, frames: torch.Tensor) -> torch.Tensor:
        """Vectorized grid detection on (B, 3, H, W) returning (B, K, 4) normalized xyxy boxes."""
        b, _, h, w = frames.shape
        device = frames.device
        gray = frames.mean(dim=1)  # (B, H, W)
        gx = torch.zeros_like(gray)
        gy = torch.zeros_like(gray)
        gx[:, :, :-1] = torch.abs(gray[:, :, 1:] - gray[:, :, :-1])
        gy[:, :-1, :] = torch.abs(gray[:, 1:, :] - gray[:, :-1, :])
        energy = gx + gy

        cell = max(8, min(h, w) // 6)
        if h < cell or w < cell:
            fallback = torch.tensor([0.0, 0.0, 1.0, 1.0], device=device, dtype=torch.float32)
            return fallback.view(1, 1, 4).expand(b, 1, 4).clone()

        gray_patches = F.unfold(gray.unsqueeze(1), kernel_size=cell, stride=cell).transpose(1, 2)
        energy_patches = F.unfold(energy.unsqueeze(1), kernel_size=cell, stride=cell).transpose(1, 2)
        scores = energy_patches.sum(dim=-1) + gray_patches.var(dim=-1, unbiased=False)  # (B, L)

        ys = torch.arange(0, h - cell + 1, cell, device=device, dtype=torch.float32)
        xs = torch.arange(0, w - cell + 1, cell, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        gy_flat = grid_y.reshape(-1)
        gx_flat = grid_x.reshape(-1)
        all_boxes = torch.stack(
            [gx_flat / w, gy_flat / h, (gx_flat + cell) / w, (gy_flat + cell) / h],
            dim=-1,
        )  # (L, 4)

        k = min(self.max_objects, all_boxes.shape[0])
        _, topk_idx = torch.topk(scores, k=k, dim=1)  # (B, k)
        return all_boxes.index_select(0, topk_idx.reshape(-1).contiguous()).view(b, k, 4).to(dtype=torch.float32)

    @torch.no_grad()
    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        return self._detect_batch_tensor(frame.unsqueeze(0))[0]

    @torch.no_grad()
    def detect_batch(self, frames: torch.Tensor) -> List[torch.Tensor]:
        return list(self._detect_batch_tensor(frames).unbind(0))


class DynamicSceneGraphBuilder:
    """
    Constructs an interaction scene graph for a video frame.
    Supports Person-to-Person (P2P), Person-to-Object (P2O), and Object-to-Object (O2O)
    relational conditioning.
    """
    def __init__(
        self,
        max_objects: int = 12,
        dist_threshold: float = 0.6,
        detector=None,
        use_semantic: bool = False
    ):
        self.max_objects = max_objects
        self.dist_threshold = dist_threshold
        self.use_semantic = use_semantic
        if detector is not None:
            self.detector = detector
        elif use_semantic:
            from .detector import SemanticDetector
            self.detector = SemanticDetector(max_objects=max_objects)
        else:
            self.detector = GridDetector(max_objects)

    def _match_boxes(
        self,
        boxes: torch.Tensor,
        prev_boxes: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Greedy 1-to-1 IoU / center-distance assignment from boxes to prev_boxes."""
        n = boxes.shape[0]
        device = boxes.device
        if prev_boxes is None or prev_boxes.shape[0] == 0 or n == 0:
            return torch.full((n,), -1, device=device, dtype=torch.long)

        prev_b = prev_boxes.to(device=device, dtype=boxes.dtype)
        n_prev = prev_b.shape[0]
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2.0
        prev_centers = (prev_b[:, :2] + prev_b[:, 2:]) / 2.0
        dist = torch.linalg.norm(centers.unsqueeze(1) - prev_centers.unsqueeze(0), dim=-1)

        ix1 = torch.maximum(boxes[:, None, 0], prev_b[None, :, 0])
        iy1 = torch.maximum(boxes[:, None, 1], prev_b[None, :, 1])
        ix2 = torch.minimum(boxes[:, None, 2], prev_b[None, :, 2])
        iy2 = torch.minimum(boxes[:, None, 3], prev_b[None, :, 3])
        inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
        area_cur = (boxes[:, 2] - boxes[:, 0]).clamp(min=0.0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0.0)
        area_prv = (prev_b[:, 2] - prev_b[:, 0]).clamp(min=0.0) * (prev_b[:, 3] - prev_b[:, 1]).clamp(min=0.0)
        iou = inter / (area_cur[:, None] + area_prv[None, :] - inter + 1e-6)

        prox = (1.0 - dist / max(self.dist_threshold, 1e-6)).clamp(min=0.0)
        eligible = (iou > 0.05) | (dist <= self.dist_threshold)
        score_mat = torch.where(eligible, iou + 0.5 * prox, torch.full_like(iou, -1.0))

        # Single transfer for tiny (N, N_prev) assignment matrix
        score_rows = score_mat.detach().cpu().tolist()
        used_rows = set()
        used_cols = set()
        candidates = []
        for i in range(n):
            row = score_rows[i]
            for j in range(n_prev):
                if row[j] >= 0.0:
                    candidates.append((row[j], i, j))
        candidates.sort(reverse=True)
        matched_cpu = [-1] * n
        for _, i, j in candidates:
            if i not in used_rows and j not in used_cols:
                matched_cpu[i] = j
                used_rows.add(i)
                used_cols.add(j)
                if len(used_rows) == min(n, n_prev):
                    break
        return torch.tensor(matched_cpu, device=device, dtype=torch.long)

    def _infer_prev_persist_matrix(
        self,
        prev_boxes: Optional[torch.Tensor],
        prev_state: Optional[Dict[str, object]],
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if prev_state is not None:
            n_prev = int(prev_state["n_nodes"])
            if n_prev == 0:
                return None
            p_src, p_dst = prev_state["edges"]  # type: ignore[misc]
            p_val = prev_state["persist"]  # type: ignore[assignment]
            mat = torch.zeros((n_prev, n_prev), device=device, dtype=torch.float32)
            if p_src.numel() > 0:
                flat_idx = p_src.to(device).contiguous() * n_prev + p_dst.to(device).contiguous()
                mat.view(-1).scatter_(0, flat_idx, p_val.to(device=device, dtype=torch.float32))
            return mat

        if prev_boxes is not None and prev_boxes.shape[0] > 0:
            prev_b = prev_boxes.to(device=device)
            n_prev = prev_b.shape[0]
            prev_c = (prev_b[:, :2] + prev_b[:, 2:]) / 2.0
            dist_prev = torch.linalg.norm(prev_c.unsqueeze(1) - prev_c.unsqueeze(0), dim=-1)
            eye_prev = torch.eye(n_prev, device=device, dtype=torch.bool)
            adj_prev = (dist_prev <= self.dist_threshold) & (~eye_prev)
            if not adj_prev.any():
                adj_prev = eye_prev
            return adj_prev.float()
        return None

    def build(
        self,
        frame: torch.Tensor,
        prev_boxes: Optional[torch.Tensor] = None,
        visual_features: Optional[torch.Tensor] = None,
        detection_result=None,
        dt: int = 1,
        prev_state: Optional[Dict[str, object]] = None,
        return_state: bool = False,
    ):
        """
        Build scene graph for a single frame.

        Args:
            frame: (3, H, W) normalized image.
            prev_boxes: (N_prev, 4) boxes from prior frame for velocity estimation.
            visual_features: (N, D_vis) optional RoI visual features.
            detection_result: Pre-computed detection result to avoid re-running detector.
            dt: Frame index delta from previous processed frame (>= 1).
            prev_state: Optional tracking state returned by a previous build(..., return_state=True).
            return_state: If True, also return tracking state dict as 5th tuple item.
        Returns:
            node_feats: (N, D_node)
            edges: (src, dst) long tensors
            edge_attr: (E, D_edge)
            boxes: (N, 4) bounding boxes
            state (optional): dict when return_state=True
        """
        device = frame.device
        # Detection step — use pre-computed result if available
        sem_types = None
        scores = None
        if detection_result is not None:
            if hasattr(detection_result, 'boxes'):
                boxes = detection_result.boxes
                sem_types = detection_result.semantic_types
                scores = detection_result.scores
            else:
                boxes = detection_result
        elif hasattr(self.detector, 'forward') and callable(getattr(self.detector, 'forward', None)):
            det_result = self.detector(frame)
            if hasattr(det_result, 'boxes'):
                boxes = det_result.boxes
                sem_types = det_result.semantic_types
                scores = det_result.scores
            else:
                boxes = det_result
        else:
            boxes = self.detector(frame)

        boxes = boxes.to(device=device, dtype=torch.float32)
        n = boxes.shape[0]
        use_sem_attrs = self.use_semantic and (sem_types is not None or n == 0)

        # Clean N == 0 guard
        if n == 0:
            vis_dim = visual_features.shape[-1] if visual_features is not None else 0
            node_dim = (10 if use_sem_attrs else 6) + vis_dim
            edge_dim = 7 if use_sem_attrs else 4
            node_feats = torch.zeros((0, node_dim), device=device, dtype=torch.float32)
            src = torch.empty((0,), device=device, dtype=torch.long)
            dst = torch.empty((0,), device=device, dtype=torch.long)
            edge_attr = torch.zeros((0, edge_dim), device=device, dtype=torch.float32)
            if return_state:
                state = {"n_nodes": 0, "edges": (src, dst), "persist": torch.empty((0,), device=device)}
                return node_feats, (src, dst), edge_attr, boxes, state
            return node_feats, (src, dst), edge_attr, boxes

        centers = (boxes[:, :2] + boxes[:, 2:]) / 2.0
        sizes = (boxes[:, 2:] - boxes[:, :2]).clamp(min=1e-4)

        # Matched velocity scaled by dt
        matched_prev = self._match_boxes(boxes, prev_boxes)
        velocity = torch.zeros_like(centers)
        valid_match = matched_prev >= 0
        if valid_match.any() and prev_boxes is not None:
            prev_b = prev_boxes.to(device=device, dtype=torch.float32)
            prev_centers = (prev_b[:, :2] + prev_b[:, 2:]) / 2.0
            dt_scale = float(max(1, int(dt)))
            safe_idx = matched_prev.clamp(min=0).contiguous()
            matched_centers = prev_centers.index_select(0, safe_idx)
            velocity = torch.where(
                valid_match.unsqueeze(-1),
                (centers - matched_centers) / dt_scale,
                velocity,
            )

        # Build node features
        if use_sem_attrs and sem_types is not None:
            sem_t = sem_types.to(device=device).long()
            sem_one_hot = F.one_hot(sem_t.clamp(0, 2), num_classes=3).float()
            conf = scores.to(device=device, dtype=torch.float32).unsqueeze(-1) if scores is not None else torch.ones((n, 1), device=device)
            node_parts = [centers, sizes, velocity, sem_one_hot, conf]
        else:
            node_parts = [centers, sizes, velocity]
        if visual_features is not None and visual_features.shape[0] == n:
            node_parts.append(visual_features.to(device=device, dtype=torch.float32))
        node_feats = torch.cat(node_parts, dim=-1)

        # Vectorized pairwise interaction edges & attributes
        dist_mat = torch.linalg.norm(centers.unsqueeze(1) - centers.unsqueeze(0), dim=-1)
        eye = torch.eye(n, device=device, dtype=torch.bool)
        adj = (dist_mat <= self.dist_threshold) & (~eye)
        edge_idx = torch.nonzero(adj, as_tuple=False)  # (E, 2)

        prev_persist_mat = self._infer_prev_persist_matrix(prev_boxes, prev_state, device)

        if edge_idx.shape[0] > 0:
            src = edge_idx[:, 0].contiguous()
            dst = edge_idx[:, 1].contiguous()
            d = dist_mat.reshape(-1).index_select(0, src * n + dst)
            bi = boxes.index_select(0, src)
            bj = boxes.index_select(0, dst)
            ix1 = torch.maximum(bi[:, 0], bj[:, 0])
            iy1 = torch.maximum(bi[:, 1], bj[:, 1])
            ix2 = torch.minimum(bi[:, 2], bj[:, 2])
            iy2 = torch.minimum(bi[:, 3], bj[:, 3])
            inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
            area_i = (bi[:, 2] - bi[:, 0]).clamp(min=0.0) * (bi[:, 3] - bi[:, 1]).clamp(min=0.0)
            area_j = (bj[:, 2] - bj[:, 0]).clamp(min=0.0) * (bj[:, 3] - bj[:, 1]).clamp(min=0.0)
            union = area_i + area_j - inter + 1e-6
            iou = inter / union
            rel_vel = torch.linalg.norm(velocity.index_select(0, src) - velocity.index_select(0, dst), dim=-1)

            persist = torch.ones(src.shape[0], device=device, dtype=torch.float32)
            if prev_persist_mat is not None:
                ps = matched_prev.index_select(0, src)
                pd = matched_prev.index_select(0, dst)
                both = (ps >= 0) & (pd >= 0)
                if both.any():
                    n_prev = prev_persist_mat.shape[0]
                    prev_p = prev_persist_mat.reshape(-1).index_select(
                        0, ps.clamp(min=0) * n_prev + pd.clamp(min=0)
                    )
                    persist = torch.where(both, (prev_p + 1.0).clamp(max=16.0), persist)

            if use_sem_attrs and sem_types is not None:
                sem_t = sem_types.to(device=device).long()
                ti = sem_t.index_select(0, src)
                tj = sem_t.index_select(0, dst)
                is_p2p = ((ti == 0) & (tj == 0)).float()
                is_p2o = (((ti == 0) & (tj != 0)) | ((ti != 0) & (tj == 0))).float()
                is_o2o = ((ti != 0) & (tj != 0)).float()
                edge_attr = torch.stack([d, iou, rel_vel, persist, is_p2p, is_p2o, is_o2o], dim=-1).float()
            else:
                edge_attr = torch.stack([d, iou, rel_vel, persist], dim=-1).float()
        else:
            # Self-loops when nodes exist but no pairwise edge passes dist_threshold
            src = torch.arange(n, device=device, dtype=torch.long)
            dst = src
            zeros = torch.zeros(n, device=device, dtype=torch.float32)
            ones = torch.ones(n, device=device, dtype=torch.float32)
            persist = torch.ones(n, device=device, dtype=torch.float32)
            if prev_persist_mat is not None:
                ps = matched_prev
                valid_self = ps >= 0
                if valid_self.any():
                    n_prev = prev_persist_mat.shape[0]
                    diag_idx = ps.clamp(min=0) * n_prev + ps.clamp(min=0)
                    prev_p = prev_persist_mat.reshape(-1).index_select(0, diag_idx)
                    persist = torch.where(valid_self, (prev_p + 1.0).clamp(max=16.0), persist)

            if use_sem_attrs and sem_types is not None:
                sem_t = sem_types.to(device=device).long()
                is_p = (sem_t == 0).float()
                edge_attr = torch.stack([zeros, ones, zeros, persist, is_p, zeros, 1.0 - is_p], dim=-1).float()
            else:
                edge_attr = torch.stack([zeros, ones, zeros, persist], dim=-1).float()

        if return_state:
            state = {
                "n_nodes": n,
                "edges": (src.detach(), dst.detach()),
                "persist": persist.detach(),
            }
            return node_feats, (src, dst), edge_attr, boxes, state
        return node_feats, (src, dst), edge_attr, boxes


class EdgeGAT(nn.Module):
    """
    Edge-Conditioned Multi-Head Graph Attention Network.
    Fully vectorized with PyTorch scatter operations for fast training and inference.
    """
    def __init__(
        self,
        in_dim: int = 6,
        edge_dim: int = 4,
        out_dim: int = 128,
        heads: int = 4,
        use_edge_attrs: bool = True,
    ):
        super().__init__()
        if out_dim <= 0 or heads <= 0 or out_dim % heads != 0:
            raise ValueError(f"out_dim ({out_dim}) must be > 0 and divisible by heads ({heads})")
        self.heads = heads
        self.head_dim = out_dim // heads
        self.use_edge_attrs = bool(use_edge_attrs)
        self.proj = nn.Linear(in_dim, out_dim)
        if self.use_edge_attrs:
            self.edge_proj = nn.Linear(edge_dim, out_dim)
            self.attn = nn.Parameter(torch.randn(heads, self.head_dim * 3))
        else:
            self.edge_proj = None
            self.attn = nn.Parameter(torch.randn(heads, self.head_dim * 2))
        nn.init.xavier_uniform_(self.attn)
        self.out_proj = nn.Linear(out_dim, out_dim)

    def forward(self, x: torch.Tensor, edges: Tuple[torch.Tensor, torch.Tensor], edge_attr: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        out_dim = self.heads * self.head_dim
        h = self.proj(x).view(n, self.heads, self.head_dim)
        h_res = h.reshape(n, out_dim)
        if n == 0:
            proj_out = self.out_proj(h_res)
            return proj_out + h_res.to(dtype=proj_out.dtype)

        src, dst = edges
        src = src.contiguous()
        dst = dst.contiguous()
        num_edges = src.shape[0]
        if num_edges == 0:
            proj_out = self.out_proj(h_res)
            return proj_out + h_res.to(dtype=proj_out.dtype)

        h_src = h.index_select(0, src)
        h_dst = h.index_select(0, dst)
        if self.use_edge_attrs and self.edge_proj is not None:
            e_feat = self.edge_proj(edge_attr.to(dtype=h.dtype)).view(-1, self.heads, self.head_dim)
            combined = torch.cat([h_src, h_dst, e_feat], dim=-1)
        else:
            e_feat = None
            combined = torch.cat([h_src, h_dst], dim=-1)
        logits = (combined * self.attn.unsqueeze(0).to(dtype=combined.dtype)).sum(dim=-1)
        logits = F.leaky_relu(logits, 0.2)

        # Compute softmax in float32 with fp16-safe clamps for AMP stability
        logits_f32 = logits.float()
        max_logits = logits_f32.new_full((n, self.heads), float('-inf'))
        max_logits.scatter_reduce_(0, dst.unsqueeze(-1).expand_as(logits_f32), logits_f32, reduce='amax', include_self=True)
        max_logits = max_logits.clamp(min=-1e4)

        exp_logits = torch.exp((logits_f32 - max_logits.index_select(0, dst)).clamp(max=80.0))

        sum_exp = torch.zeros(n, self.heads, device=x.device, dtype=torch.float32)
        sum_exp.scatter_add_(0, dst.unsqueeze(-1).expand_as(exp_logits), exp_logits)
        sum_exp = sum_exp.clamp(min=1e-6)

        alpha = (exp_logits / sum_exp.index_select(0, dst)).to(dtype=h.dtype).unsqueeze(-1)

        msg = ((h_src + e_feat) if e_feat is not None else h_src) * alpha
        out = torch.zeros_like(h, dtype=msg.dtype)
        out.scatter_add_(0, dst.unsqueeze(-1).unsqueeze(-1).expand_as(msg), msg)

        # Self-loop for isolated nodes (no incoming edges)
        incoming_count = torch.zeros(n, device=x.device, dtype=torch.float32)
        incoming_count.scatter_add_(0, dst, torch.ones(num_edges, device=x.device, dtype=torch.float32))
        isolated = (incoming_count == 0)
        if isolated.any():
            out = torch.where(isolated.view(n, 1, 1), h.to(dtype=out.dtype), out)

        out_flat = out.reshape(n, out_dim)
        proj_out = self.out_proj(out_flat)
        return proj_out + h_res.to(dtype=proj_out.dtype)

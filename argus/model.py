"""
ARGUS: Adaptive Relational Graph Understanding System for Surveillance.

End-to-end architecture unifying:
  - Adaptive Frame-Sampling Controller with Attention Modulation (Module 1)
  - Pre-trained / Native ConvNeXt Spatial Feature Backbone (Module 2)
  - Semantic Scene Graph Builder with Person-to-Person / Person-to-Object Relations (Module 3)
  - Relational Edge-Conditioned Graph Attention (EdgeGAT) (Module 4)
  - Topology-Aware Graph-Visual Fusion & Pruning (Modules 5 & 6)
  - Causal Temporal Transformer with Streaming FIFO Memory (Module 7)
  - Real-Time Anomaly Scoring Engine (Module 8)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ARGUSConfig
from .sampling import AdaptiveSampler
from .backbone import SpatialBackbone
from .detector import SemanticDetector, RoIFeatureExtractor
from .graph import DynamicSceneGraphBuilder, EdgeGAT
from .modules import GraphVisualFusion, GraphGuidedPruner, TemporalMemory, TemporalEncoder


@dataclass
class ARGUSOutput:
    scores: torch.Tensor
    sampled_indices: List[torch.Tensor]
    boxes: List[List[torch.Tensor]]
    saliency: Optional[List[List[torch.Tensor]]] = None
    node_importance: Optional[List[List[torch.Tensor]]] = None
    valid_mask: Optional[torch.Tensor] = None
    topk_indices: Optional[List[List[torch.Tensor]]] = None
    graph_stats: Optional[List[List[Dict[str, object]]]] = None


class ARGUS(nn.Module):
    def __init__(self, config: Optional[ARGUSConfig] = None):
        super().__init__()
        self.cfg = config or ARGUSConfig()

        # ── Module 1: Adaptive Frame Sampling Controller ─────────────────
        self.sampler = AdaptiveSampler(
            threshold=self.cfg.sampling_threshold,
            max_gap=self.cfg.max_frame_gap,
            uniform_sampling=self.cfg.uniform_sampling,
        )

        # ── Module 2: Spatial Feature Backbone ───────────────────────────
        if self.cfg.use_pretrained_backbone:
            self.backbone = SpatialBackbone(
                name=self.cfg.backbone_name,
                out_dim=self.cfg.dim,
                frozen=self.cfg.backbone_frozen
            )
            self.patch_proj = None
        else:
            self.backbone = None
            self.patch_proj = nn.Conv2d(
                in_channels=3,
                out_channels=self.cfg.dim,
                kernel_size=self.cfg.patch_size,
                stride=self.cfg.patch_size
            )

        # ── Modules 3–5: Semantic Scene Graph, EdgeGAT & Cross-Attention ─
        if not self.cfg.use_graph:
            self.detector = None
            self.graph_builder = None
            self.roi_extractor = None
            self.edge_gat = None
            self.fusion = None
        else:
            if self.cfg.use_semantic_detector:
                self.detector = SemanticDetector(
                    confidence=self.cfg.detector_confidence,
                    max_objects=self.cfg.max_objects
                )
                in_node_dim = 10  # 6 kinematic + 3 semantic one-hot + 1 conf
                edge_attr_dim = 7  # 4 kinematic + 3 relational (P2P, P2O, O2O)
                self.graph_builder = DynamicSceneGraphBuilder(
                    max_objects=self.cfg.max_objects,
                    detector=self.detector,
                    use_semantic=True
                )
            else:
                self.detector = None
                in_node_dim = 6   # 6 kinematic (center, size, velocity)
                edge_attr_dim = 4  # 4 kinematic (dist, iou, rel_vel, persist)
                self.graph_builder = DynamicSceneGraphBuilder(
                    max_objects=self.cfg.max_objects,
                    use_semantic=False
                )

            # Optional RoI visual feature extractor for graph nodes
            if self.cfg.node_visual_dim > 0:
                feat_chans = self.backbone.feat_dim if self.backbone is not None else self.cfg.dim
                self.roi_extractor = RoIFeatureExtractor(
                    in_channels=feat_chans,
                    out_dim=self.cfg.node_visual_dim
                )
                in_node_dim += self.cfg.node_visual_dim
            else:
                self.roi_extractor = None

            # ── Module 4: Relational Edge-Conditioned Graph Attention ─────
            self.edge_gat = EdgeGAT(
                in_dim=in_node_dim,
                edge_dim=edge_attr_dim,
                out_dim=self.cfg.graph_dim,
                heads=self.cfg.heads,
                use_edge_attrs=self.cfg.use_edge_attrs,
            )

            # ── Module 5: Graph-Visual Cross-Attention Fusion ────────────
            self.fusion = GraphVisualFusion(
                visual_dim=self.cfg.dim,
                graph_dim=self.cfg.graph_dim,
                heads=self.cfg.heads,
            )

        # ── Module 6: Graph-Guided Visual Token Pruning ──────────────────
        self.pruner = GraphGuidedPruner(
            visual_dim=self.cfg.dim,
            keep_ratio=self.cfg.keep_ratio
        )

        # ── Module 7: Causal Temporal Transformer with Modulation ────────
        self.temporal_encoder = TemporalEncoder(
            dim=self.cfg.dim,
            layers=self.cfg.temporal_layers,
            heads=self.cfg.heads
        )
        self.memory = TemporalMemory(dim=self.cfg.dim, size=self.cfg.memory_size)

        # ── Module 8: Anomaly Scoring Head ──────────────────────────────
        self.head = nn.Sequential(
            nn.Linear(self.cfg.dim, self.cfg.dim // 2),
            nn.GELU(),
            nn.Linear(self.cfg.dim // 2, 1),
            nn.Sigmoid()
        )

    def reset_memory(self) -> None:
        """Clear the streaming temporal memory bank."""
        self.memory.reset()

    @staticmethod
    def _compute_graph_stats(
        boxes: torch.Tensor,
        edges: Tuple[torch.Tensor, torch.Tensor],
        det_result,
    ) -> Dict[str, object]:
        num_nodes = int(boxes.shape[0])
        num_edges = int(edges[0].shape[0]) // 2
        if num_nodes == 0:
            return {
                "num_nodes": 0,
                "num_edges": num_edges,
                "num_persons": 0,
                "num_vehicles": 0,
                "num_objects": 0,
                "semantic_types": [],
            }
        sem_types = getattr(det_result, "semantic_types", None)
        if sem_types is not None and sem_types.numel() == num_nodes:
            sem_list = [int(v) for v in sem_types.clamp(0, 2).long().cpu().tolist()]
            num_persons = sum(1 for v in sem_list if v == 0)
            num_vehicles = sum(1 for v in sem_list if v == 1)
            num_objects = sum(1 for v in sem_list if v == 2)
        else:
            sem_list = [2] * num_nodes
            num_persons, num_vehicles, num_objects = 0, 0, num_nodes
        return {
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "num_persons": num_persons,
            "num_vehicles": num_vehicles,
            "num_objects": num_objects,
            "semantic_types": sem_list,
        }

    def _encode_frame_from_features(
        self,
        frame: torch.Tensor,
        patches: torch.Tensor,
        active_feat_map: torch.Tensor,
        det_result,
        prev_boxes: Optional[torch.Tensor] = None,
        dt: int = 1,
        prev_graph_state: Optional[Dict[str, object]] = None,
    ):
        if not self.cfg.use_graph or self.graph_builder is None or self.edge_gat is None or self.fusion is None:
            pruned, topk_scores, topk_idx = self.pruner(patches, graph_affinity=None)
            frame_token = pruned.sum(dim=1)
            empty_boxes = torch.empty((0, 4), device=frame.device, dtype=torch.float32)
            empty_edges = (
                torch.empty((0,), device=frame.device, dtype=torch.long),
                torch.empty((0,), device=frame.device, dtype=torch.long),
            )
            stats = self._compute_graph_stats(empty_boxes, empty_edges, None)
            return frame_token, empty_boxes, topk_scores, topk_idx, None, None, stats

        det_boxes = det_result.boxes if hasattr(det_result, 'boxes') else det_result

        vis_features = None
        if self.roi_extractor is not None:
            vis_features = self.roi_extractor(active_feat_map, det_boxes)

        nodes, edges, edge_attr, boxes, graph_state = self.graph_builder.build(
            frame,
            prev_boxes=prev_boxes,
            visual_features=vis_features,
            detection_result=det_result,
            dt=dt,
            prev_state=prev_graph_state,
            return_state=True,
        )
        g_embed = self.edge_gat(nodes, edges, edge_attr)

        # Reuse g_proj from GraphVisualFusion instead of recomputing it
        fused, g_proj = self.fusion(patches, g_embed, return_g_proj=True)

        if g_proj.shape[1] == 0:
            graph_affinity = None
        else:
            fused_norm = F.normalize(fused, dim=-1)
            g_norm = F.normalize(g_proj, dim=-1)
            sim = torch.bmm(fused_norm, g_norm.transpose(1, 2))
            graph_affinity = sim.max(dim=-1).values

        pruned, topk_scores, topk_idx = self.pruner(fused, graph_affinity=graph_affinity)
        frame_token = pruned.sum(dim=1)
        stats = self._compute_graph_stats(boxes, edges, det_result)
        return frame_token, boxes, topk_scores, topk_idx, g_embed, graph_state, stats

    def _validate_input(self, frames: torch.Tensor) -> Tuple[int, int]:
        if frames.ndim != 5:
            raise ValueError(
                f"Expected 5D input tensor (B, T, C, H, W), got shape {tuple(frames.shape)}"
            )
        b, t, c, h, w = frames.shape
        if b < 1 or t < 1:
            raise ValueError(
                f"Expected B >= 1 and T >= 1, got B={b}, T={t}"
            )
        if t > self.cfg.max_frames:
            raise ValueError(
                f"Input clip length T={t} exceeds max_frames={self.cfg.max_frames}"
            )
        if c != 3:
            raise ValueError(f"Expected 3 channels (C=3), got C={c}")
        min_size = 32 if self.backbone is not None else self.cfg.patch_size
        if h < min_size or w < min_size:
            raise ValueError(
                f"Frame spatial size ({h}, {w}) is smaller than minimum ({min_size}, {min_size})"
            )
        return b, t

    def forward(self, frames: torch.Tensor, stream: bool = False) -> ARGUSOutput:
        b, _ = self._validate_input(frames)
        selected_batches, raw_scores = self.sampler.select(frames)

        # Gather all selected frames into one batch (sum_k, 3, H, W)
        selected_frame_list = []
        clip_frame_indices: List[List[int]] = []
        for i in range(b):
            idx = selected_batches[i]
            idx_list = idx.cpu().tolist()
            clip_frame_indices.append(idx_list)
            selected_frame_list.append(frames[i, idx])
        all_selected_frames = torch.cat(selected_frame_list, dim=0)

        # Single batched spatial feature extraction pass
        if self.backbone is not None:
            all_patches, feat_maps = self.backbone(all_selected_frames)
            all_feat_maps = feat_maps[self.backbone.token_stage_idx]
        else:
            p = self.patch_proj(all_selected_frames)
            all_patches = p.flatten(2).transpose(1, 2)
            all_feat_maps = p

        # Single batched detection pass if supported, otherwise per-frame fallback
        if self.cfg.use_graph and self.graph_builder is not None:
            detector = self.graph_builder.detector
            if hasattr(detector, "detect_batch"):
                all_det_results = detector.detect_batch(all_selected_frames)
            else:
                all_det_results = [detector(f) for f in all_selected_frames]
        else:
            all_det_results = [None] * all_selected_frames.shape[0]

        batch_tokens = []
        batch_boxes = []
        batch_saliencies = []
        batch_topk_indices = []
        batch_node_imp = []
        batch_graph_stats = []

        g_offset = 0
        for i in range(b):
            idx_list = clip_frame_indices[i]
            prev_boxes = None
            prev_frame_idx = None
            prev_graph_state = None
            clip_tokens = []
            clip_boxes = []
            clip_saliencies = []
            clip_topk_idx = []
            clip_node_imp = []
            clip_stats = []

            for frame_idx in idx_list:
                dt = 1 if prev_frame_idx is None else max(1, frame_idx - prev_frame_idx)
                f_token, boxes, saliency, topk_idx, node_emb, graph_state, stats = (
                    self._encode_frame_from_features(
                        frame=frames[i, frame_idx],
                        patches=all_patches[g_offset:g_offset + 1],
                        active_feat_map=all_feat_maps[g_offset],
                        det_result=all_det_results[g_offset],
                        prev_boxes=prev_boxes,
                        dt=dt,
                        prev_graph_state=prev_graph_state,
                    )
                )
                g_offset += 1
                prev_boxes = boxes.detach()
                prev_frame_idx = frame_idx
                prev_graph_state = graph_state

                clip_tokens.append(f_token)
                clip_boxes.append(boxes)
                clip_saliencies.append(saliency)
                clip_topk_idx.append(topk_idx)
                clip_node_imp.append(node_emb)
                clip_stats.append(stats)

            batch_tokens.append(torch.cat(clip_tokens, dim=0).unsqueeze(0))
            batch_boxes.append(clip_boxes)
            batch_saliencies.append(clip_saliencies)
            batch_topk_indices.append(clip_topk_idx)
            batch_node_imp.append(clip_node_imp)
            batch_graph_stats.append(clip_stats)

        max_t = max(bt.shape[1] for bt in batch_tokens)
        valid_mask = torch.zeros((b, max_t), device=frames.device, dtype=torch.bool)
        padded_tokens = []
        for i, bt in enumerate(batch_tokens):
            k_i = bt.shape[1]
            valid_mask[i, :k_i] = True
            if k_i < max_t:
                pad = bt[:, -1:].expand(-1, max_t - k_i, -1)
                padded = torch.cat([bt, pad], dim=1)
            else:
                padded = bt
            padded_tokens.append(padded)
        batch_tokens_t = torch.cat(padded_tokens, dim=0)

        # Dynamic Attention Modulation from spatial velocity & temporal entropy
        mod_weights = self.sampler.compute_attention_modulation(raw_scores, selected_batches, max_t)

        if self.cfg.use_memory and self.cfg.memory_size > 0:
            enriched, full_valid_mask = self.memory(
                batch_tokens_t,
                update=stream,
                valid_mask=valid_mask,
                return_mask=True,
            )
        else:
            enriched = batch_tokens_t
            full_valid_mask = valid_mask
        encoded = self.temporal_encoder(
            enriched,
            modulation=mod_weights,
            src_key_padding_mask=~full_valid_mask,
        )
        current_encoded = encoded[:, -max_t:]
        pred_scores = self.head(current_encoded).squeeze(-1)

        return ARGUSOutput(
            scores=pred_scores,
            sampled_indices=selected_batches,
            boxes=batch_boxes,
            saliency=batch_saliencies,
            node_importance=batch_node_imp,
            valid_mask=valid_mask,
            topk_indices=batch_topk_indices,
            graph_stats=batch_graph_stats,
        )

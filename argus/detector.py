"""
Semantic Object Detector & RoI Feature Extractor.

Implements Module 3 of the ARGUS research design:
  - Detects bounding boxes with semantic classes (Person, Vehicle, Object).
  - Extracts RoI-aligned visual appearance features for every graph entity
    from backbone feature maps using bilinear grid sampling.
"""

from __future__ import annotations
import logging
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .device import is_any_autocast_enabled

logger = logging.getLogger(__name__)


# ── COCO Class to ARGUS Semantic Type Mapping ──────────────────────────
PERSON_CLASSES = {0}
VEHICLE_CLASSES = {2, 3, 5, 7}          # car, motorcycle, bus, truck


class DetectionResult:
    """Container for per-frame detection outputs."""
    __slots__ = ("boxes", "scores", "class_ids", "semantic_types")

    def __init__(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
        class_ids: torch.Tensor,
        semantic_types: torch.Tensor
    ):
        self.boxes = boxes                      # (N, 4) normalised xyxy in [0, 1]
        self.scores = scores                    # (N,) confidence
        self.class_ids = class_ids              # (N,) class index
        self.semantic_types = semantic_types    # (N,) 0=person, 1=vehicle, 2=object


class RoIFeatureExtractor(nn.Module):
    """
    Extracts fixed-dimensional appearance features for bounding boxes from
    a feature map using pure-PyTorch bilinear grid sampling.
    """
    def __init__(self, in_channels: int, out_dim: int = 64, pool_size: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.out_dim = out_dim
        self.pool_size = pool_size
        self.proj = nn.Sequential(
            nn.Linear(in_channels, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU()
        )

    def forward(self, feature_map: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feature_map: (C, H, W) or (1, C, H, W)
            boxes: (N, 4) in normalised [0, 1] (x1, y1, x2, y2)
        Returns:
            roi_features: (N, out_dim)
        """
        if feature_map.ndim == 3:
            feature_map = feature_map.unsqueeze(0)  # (1, C, H, W)

        n = boxes.shape[0]
        if n == 0:
            return torch.zeros((0, self.out_dim), device=feature_map.device, dtype=feature_map.dtype)

        target_dtype = feature_map.dtype
        boxes_t = boxes.to(device=feature_map.device, dtype=target_dtype)

        # Build grid for each box: map [x1, y1, x2, y2] in [0, 1] to [-1, 1]
        # x_norm = 2 * x - 1
        x1, y1, x2, y2 = boxes_t[:, 0], boxes_t[:, 1], boxes_t[:, 2], boxes_t[:, 3]

        # Generate sample points for (pool_size, pool_size)
        steps = torch.linspace(0, 1, self.pool_size, device=feature_map.device, dtype=target_dtype)
        # grid shape: (N, pool_size, pool_size, 2)
        gx = x1[:, None, None] + (x2 - x1)[:, None, None] * steps[None, None, :]
        gy = y1[:, None, None] + (y2 - y1)[:, None, None] * steps[None, :, None]
        gx = gx.expand(n, self.pool_size, self.pool_size)
        gy = gy.expand(n, self.pool_size, self.pool_size)

        grid = torch.stack([gx * 2.0 - 1.0, gy * 2.0 - 1.0], dim=-1).to(dtype=target_dtype)  # (N, P, P, 2)

        # Expand feature_map to (N, C, H, W)
        f_expanded = feature_map.expand(n, -1, -1, -1)
        sampled = F.grid_sample(f_expanded, grid, mode='bilinear', padding_mode='border', align_corners=False)
        # sampled: (N, C, P, P)
        pooled = sampled.mean(dim=[-2, -1])  # (N, C)

        # Align dtype if called outside autocast with half/bf16 feature maps
        proj_dtype = self.proj[0].weight.dtype
        if pooled.dtype != proj_dtype and not is_any_autocast_enabled():
            pooled = pooled.to(dtype=proj_dtype)

        return self.proj(pooled)  # (N, out_dim)


class SemanticDetector(nn.Module):
    """
    Semantic Object Detector with YOLOv11 and heuristic GridDetector fallback.
    """
    def __init__(
        self,
        confidence: float = 0.3,
        max_objects: int = 16,
        model_name: str = "yolo11n.pt"
    ):
        super().__init__()
        self.confidence = confidence
        self.max_objects = max_objects

        # Store YOLO outside nn.Module._modules so model.train()/eval() never invokes YOLO.train() CLI
        object.__setattr__(self, "_yolo_wrapper", None)

        from .graph import GridDetector
        self._fallback = GridDetector(max_objects)

        lut = torch.full((256,), 2, dtype=torch.long)
        for cid in PERSON_CLASSES:
            lut[cid] = 0
        for cid in VEHICLE_CLASSES:
            lut[cid] = 1
        self.register_buffer("_semantic_lut", lut, persistent=False)

        try:
            from ultralytics import YOLO
            yolo_obj = YOLO(model_name)
            yolo_obj.fuse()
            if hasattr(yolo_obj, "model") and isinstance(yolo_obj.model, nn.Module):
                yolo_obj.model.train(False)
            object.__setattr__(self, "_yolo_wrapper", yolo_obj)
        except Exception as exc:
            logger.warning("YOLO init failed for '%s'; using GridDetector fallback: %s", model_name, exc)

    def __setattr__(self, name: str, value) -> None:
        if name == "yolo":
            object.__setattr__(self, "_yolo_wrapper", value)
            return
        super().__setattr__(name, value)

    @property
    def yolo(self):
        return getattr(self, "_yolo_wrapper", None)

    @yolo.setter
    def yolo(self, value):
        object.__setattr__(self, "_yolo_wrapper", value)

    def train(self, mode: bool = True):
        super().train(mode)
        yolo_wrapper = self.yolo
        if yolo_wrapper is not None and hasattr(yolo_wrapper, "model") and isinstance(yolo_wrapper.model, nn.Module):
            yolo_wrapper.model.train(False)
        return self

    @property
    def has_yolo(self) -> bool:
        return self.yolo is not None

    def _map_semantic_types(self, cids: torch.Tensor) -> torch.Tensor:
        lut = self._semantic_lut.to(device=cids.device)
        valid = (cids >= 0) & (cids < lut.numel())
        safe_cids = cids.clamp(0, lut.numel() - 1).contiguous()
        fallback = torch.full_like(cids, 2, dtype=torch.long)
        return torch.where(valid, lut.index_select(0, safe_cids), fallback)

    @torch.no_grad()
    def forward(self, frame: torch.Tensor) -> DetectionResult:
        """
        Args:
            frame: (3, H, W) normalized [0, 1] tensor.
        Returns:
            DetectionResult
        """
        h, w = frame.shape[-2:]
        if self.yolo is not None:
            return self._yolo_detect(frame, h, w)
        return self._fallback_detect(frame, h, w)

    @torch.no_grad()
    def detect_batch(self, frames: torch.Tensor) -> List[DetectionResult]:
        """Run batched detection across (N, 3, H, W) normalized [0, 1] frames."""
        if frames.ndim == 3:
            frames = frames.unsqueeze(0)
        n, _, h, w = frames.shape
        if n == 0:
            return []

        if self.yolo is None:
            return [self._fallback_detect(frames[i], h, w) for i in range(n)]

        imgs = frames.float().clamp(0.0, 1.0)
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        if pad_h > 0 or pad_w > 0:
            imgs = F.pad(imgs, (0, pad_w, 0, pad_h), value=0.0)

        if frames.device.type == "xpu":
            # Ultralytics NMS/postprocessing triggers Level-Zero context loss on XPU;
            # run YOLO on CPU and move the tiny box tensors back to XPU.
            results = self.yolo(imgs.detach().cpu(), verbose=False, conf=self.confidence, device="cpu")
        else:
            results = self.yolo(imgs, verbose=False, conf=self.confidence)
        outputs: List[DetectionResult] = []

        for i in range(n):
            if i >= len(results) or results[i].boxes is None or len(results[i].boxes) == 0:
                outputs.append(self._empty(frames.device))
                continue

            det = results[i].boxes
            work_device = torch.device("cpu") if frames.device.type == "xpu" else frames.device
            boxes_px = det.xyxy.float().to(work_device)
            scores = det.conf.float().to(work_device)
            cids = det.cls.long().to(work_device)

            scale = torch.tensor(
                [float(max(w, 1)), float(max(h, 1)), float(max(w, 1)), float(max(h, 1))],
                device=work_device,
                dtype=torch.float32,
            )
            boxes_norm = (boxes_px / scale).clamp(0.0, 1.0)

            valid_box = (boxes_norm[:, 2] > boxes_norm[:, 0] + 1e-4) & (
                boxes_norm[:, 3] > boxes_norm[:, 1] + 1e-4
            )
            if not valid_box.any():
                outputs.append(self._empty(frames.device))
                continue

            valid_idx = torch.nonzero(valid_box, as_tuple=False).squeeze(-1).contiguous()
            boxes_norm = boxes_norm.index_select(0, valid_idx)
            scores = scores.index_select(0, valid_idx)
            cids = cids.index_select(0, valid_idx)
            sem = self._map_semantic_types(cids)

            if len(boxes_norm) > self.max_objects:
                topk = scores.topk(self.max_objects).indices.contiguous()
                boxes_norm = boxes_norm.index_select(0, topk)
                scores = scores.index_select(0, topk)
                cids = cids.index_select(0, topk)
                sem = sem.index_select(0, topk)

            outputs.append(DetectionResult(
                boxes=boxes_norm.to(frames.device),
                scores=scores.to(frames.device),
                class_ids=cids.to(frames.device),
                semantic_types=sem.to(frames.device),
            ))

        return outputs

    def _yolo_detect(self, frame: torch.Tensor, h: int, w: int) -> DetectionResult:
        return self.detect_batch(frame.unsqueeze(0))[0]

    def _fallback_detect(self, frame: torch.Tensor, h: int, w: int) -> DetectionResult:
        if self._fallback is None:
            from .graph import GridDetector
            self._fallback = GridDetector(self.max_objects)

        boxes = self._fallback(frame).clamp(0.0, 1.0)
        n = len(boxes)

        # Heuristic semantic type tagging:
        # Tall boxes (height > 1.3 * width) -> likely Person (0)
        # Broad or very large boxes -> Vehicle/Object (1 or 2)
        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        aspect_ratio = heights / (widths + 1e-6)

        sem = torch.full((n,), 2, device=frame.device, dtype=torch.long)  # default: Generic object
        sem = torch.where(widths * heights > 0.25, torch.ones_like(sem), sem)   # Large vehicle / boundary
        sem = torch.where(aspect_ratio > 1.3, torch.zeros_like(sem), sem)       # Person (tall boxes override)

        return DetectionResult(
            boxes=boxes,
            scores=torch.ones(n, device=frame.device, dtype=torch.float32),
            class_ids=sem,
            semantic_types=sem,
        )

    def _empty(self, device: torch.device) -> DetectionResult:
        return DetectionResult(
            boxes=torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device, dtype=torch.float32),
            scores=torch.ones(1, device=device, dtype=torch.float32),
            class_ids=torch.full((1,), -1, device=device, dtype=torch.long),
            semantic_types=torch.full((1,), 2, device=device, dtype=torch.long),
        )

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import warnings

@dataclass
class ARGUSConfig:
    # ── Spatial dimensions ──
    image_size: int = 96
    patch_size: int = 16
    dim: int = 192
    graph_dim: int = 128
    max_objects: int = 12
    # ── Temporal transformer ──
    temporal_layers: int = 3
    heads: int = 4
    keep_ratio: float = 0.5
    memory_size: int = 16
    max_frames: int = 2048
    # ── Adaptive sampling ──
    sampling_threshold: float = 0.12
    max_frame_gap: int = 4
    # ── Outer layer: Spatial Backbone ──
    use_pretrained_backbone: bool = False
    backbone_name: str = 'convnext_tiny'
    backbone_frozen: bool = True
    # ── Outer layer: Semantic Detection ──
    use_semantic_detector: bool = False
    detector_confidence: float = 0.3
    # ── Outer layer: RoI node features ──
    node_visual_dim: int = 0  # Set > 0 to append RoI features to graph nodes
    # ── Ablation / component toggles ──
    use_graph: bool = True
    use_edge_attrs: bool = True
    uniform_sampling: bool = False
    use_memory: bool = True

    def __post_init__(self) -> None:
        if self.image_size <= 0:
            raise ValueError(f"image_size must be > 0, got {self.image_size}")
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be > 0, got {self.patch_size}")
        if self.heads <= 0:
            raise ValueError(f"heads must be > 0, got {self.heads}")
        if self.dim <= 0 or self.dim % self.heads != 0:
            raise ValueError(
                f"dim ({self.dim}) must be > 0 and divisible by heads ({self.heads})"
            )
        if self.graph_dim <= 0 or self.graph_dim % self.heads != 0:
            raise ValueError(
                f"graph_dim ({self.graph_dim}) must be > 0 and divisible by heads ({self.heads})"
            )
        if not (0.0 < self.keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {self.keep_ratio}")
        if self.memory_size < 0:
            raise ValueError(f"memory_size must be >= 0, got {self.memory_size}")
        if self.max_frame_gap < 1:
            raise ValueError(f"max_frame_gap must be >= 1, got {self.max_frame_gap}")
        if self.max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {self.max_frames}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'ARGUSConfig':
        valid_keys = cls.__dataclass_fields__.keys()
        unknown_keys = [k for k in d.keys() if k not in valid_keys]
        if unknown_keys:
            warnings.warn(
                f"Unknown ARGUSConfig keys ignored: {unknown_keys}",
                UserWarning,
                stacklevel=2,
            )
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> 'ARGUSConfig':
        import yaml
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
        model_cfg = data.get('model', data)
        return cls.from_dict(model_cfg)

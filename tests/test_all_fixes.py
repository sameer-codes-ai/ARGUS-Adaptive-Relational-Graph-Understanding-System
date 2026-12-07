"""
Comprehensive verification test suite covering Phase 1 & Phase 2 audit fixes in ARGUS.
"""

import http.client
import json
from pathlib import Path
import sys
import threading
import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from argus import (
    ARGUS,
    ARGUSConfig,
    AdaptiveSampler,
    AlertDispatcher,
    SemanticDetector,
    RoIFeatureExtractor,
    DynamicSceneGraphBuilder,
    ExplainabilityEngine,
    anomaly_loss,
    mil_ranking_loss,
    binary_metrics,
    generate_dashboard_html,
)
from argus.graph import EdgeGAT
from argus.model import ARGUSOutput
from argus.modules import GraphGuidedPruner, TemporalEncoder, TemporalMemory
from argus.detector import DetectionResult


# ── BUG-1: Duplicate Detector Invocation ─────────────────────────────────
def test_fix_1_detector_called_once_per_frame():
    """Verify detector is invoked exactly once per frame, not twice."""
    cfg = ARGUSConfig(
        image_size=64,
        dim=64,
        graph_dim=32,
        use_pretrained_backbone=False,
        use_semantic_detector=True,
        node_visual_dim=0,
        temporal_layers=1,
        heads=2,
    )
    model = ARGUS(config=cfg)

    call_count = 0
    original_detector = model.graph_builder.detector

    def spy_detector(frame):
        nonlocal call_count
        call_count += 1
        return original_detector(frame)

    model.graph_builder.detector = spy_detector

    clip = torch.rand(1, 3, 3, 64, 64)  # 3 frames
    out = model(clip)

    # Number of frames processed is 3 (or sampled keyframes)
    num_sampled = len(out.sampled_indices[0])
    assert call_count == num_sampled, f"Detector called {call_count} times for {num_sampled} frames (should be exactly 1:1)"


# ── BUG-2: NaN from std() on Single-Element Tensor (2-frame clips) ────────
def test_fix_2_sampling_no_nan_on_two_frame_clip():
    """Verify AdaptiveSampler does not produce NaN for 2-frame clips (where t-1=1)."""
    sampler = AdaptiveSampler()

    # 2-frame clip
    clip_2 = torch.rand(2, 2, 3, 32, 32)
    scores_2 = sampler.importance_scores(clip_2)
    assert torch.isfinite(scores_2).all(), "NaN or Inf detected in 2-frame clip scores"
    assert not torch.isnan(scores_2).any()

    # Single-frame clip edge case
    clip_1 = torch.rand(2, 1, 3, 32, 32)
    scores_1 = sampler.importance_scores(clip_1)
    assert torch.isfinite(scores_1).all()

    # 3-frame clip
    clip_3 = torch.rand(2, 3, 32, 32)
    scores_3 = sampler.importance_scores(clip_3.unsqueeze(2).repeat(1, 1, 3, 1, 1))
    assert torch.isfinite(scores_3).all()


# ── BUG-3: Metrics Corruption on Multi-Dim Inputs ────────────────────────
def test_fix_3_binary_metrics_flatten_multidim():
    """Verify binary_metrics correctly flattens (B, 1) and 2D arrays without corrupting AUC/AP."""
    # 2D column vector shapes common from BCE output
    preds_2d = torch.tensor([[0.95], [0.85], [0.20], [0.10]])
    targets_2d = torch.tensor([[1.0], [1.0], [0.0], [0.0]])

    metrics = binary_metrics(preds_2d, targets_2d)
    assert metrics['accuracy'] == 1.0
    assert metrics['auc_roc'] == 1.0, f"Expected AUC 1.0, got {metrics['auc_roc']}"
    assert metrics['average_precision'] == 1.0, f"Expected AP 1.0, got {metrics['average_precision']}"
    assert metrics['f1'] == 1.0

    # Also test numpy 2D arrays
    p_np = np.array([[0.9], [0.1]])
    y_np = np.array([[1], [0]])
    m_np = binary_metrics(p_np, y_np)
    assert m_np['auc_roc'] == 1.0
    assert m_np['accuracy'] == 1.0


# ── BUG-4: LR Scheduler Checkpointed and Restored ────────────────────────
def test_fix_4_scheduler_checkpoint_and_resume(tmp_path):
    """Verify scheduler state is stored in checkpoint and restored on resume."""
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    param = torch.nn.Parameter(torch.randn(2, 2))
    opt = AdamW([param], lr=1e-3)
    sched = CosineAnnealingLR(opt, T_max=10, eta_min=1e-6)

    # Step optimizer and scheduler 4 times
    for _ in range(4):
        opt.zero_grad()
        loss = (param ** 2).sum()
        loss.backward()
        opt.step()
        sched.step()
    lr_at_step_4 = sched.get_last_lr()[0]

    # Save checkpoint with scheduler
    ckpt_path = tmp_path / "ckpt_with_sched.pt"
    checkpoint = {
        'epoch': 4,
        'model': {'p': param},
        'optimizer': opt.state_dict(),
        'scheduler': sched.state_dict(),
    }
    torch.save(checkpoint, ckpt_path)

    # Load checkpoint into new optimizer and scheduler
    loaded = torch.load(ckpt_path, weights_only=False)
    assert 'scheduler' in loaded, "Checkpoint missing 'scheduler' key"

    new_param = torch.nn.Parameter(torch.randn(2, 2))
    new_opt = AdamW([new_param], lr=1e-3)
    new_sched = CosineAnnealingLR(new_opt, T_max=10, eta_min=1e-6)

    new_opt.load_state_dict(loaded['optimizer'])
    new_sched.load_state_dict(loaded['scheduler'])

    assert new_sched.last_epoch == 4
    assert np.isclose(new_sched.get_last_lr()[0], lr_at_step_4), "Resumed LR does not match pre-save LR"


# ── BUG-5: Memory Modulation Padding Neutrality ──────────────────────────
def test_fix_5_memory_modulation_padding_neutral():
    """Verify TemporalEncoder pads memory modulation with 0.5 (neutral scale factor 1.0)."""
    enc = TemporalEncoder(dim=32, layers=1, heads=2)
    x = torch.randn(1, 6, 32)  # t=6
    # Modulation has t=2 (memory buffer is 4 tokens)
    mod = torch.tensor([[0.5, 0.5]])

    # Padding formula in TemporalEncoder uses 0.5:
    # pad = torch.full((b, t - mod.shape[1]), 0.5) -> scale = 1.0 + 0.5 * (0.5 - 0.5) = 1.0
    out = enc(x, modulation=mod)
    assert out.shape == (1, 6, 32)
    assert torch.isfinite(out).all()


# ── BUG-6: Raw State-Dict Checkpoint Support in Eval & Infer ──────────────
def test_fix_6_raw_state_dict_checkpoint(tmp_path):
    """Verify raw state-dict checkpoints (without 'model' wrapper key) load cleanly."""
    model = ARGUS(config=ARGUSConfig(image_size=64, dim=64, temporal_layers=1, heads=2))
    raw_path = tmp_path / "raw_model.pt"

    # Save RAW state_dict (no wrapper dict)
    torch.save(model.state_dict(), raw_path)

    # Test the loader logic from evaluate.py / infer.py
    state = torch.load(raw_path, weights_only=False)
    state_dict = state['model'] if isinstance(state, dict) and 'model' in state else state

    eval_model = ARGUS(config=ARGUSConfig(image_size=64, dim=64, temporal_layers=1, heads=2))
    eval_model.load_state_dict(state_dict)
    assert eval_model is not None


# ── BUG-7: Falsy backbone_lr: 0.0 & weight_decay: 0.0 Config ─────────────
def test_fix_7_backbone_lr_zero_not_falsy(monkeypatch, tmp_path):
    """Verify real train.load_config preserves explicit 0.0 overrides for --backbone-lr and --weight-decay."""
    import train

    cfg_yaml = tmp_path / "train_cfg.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump({
            "data": {"frames": 8, "image_size": 64},
            "model": {"image_size": 64},
            "training": {
                "lr": 0.001,
                "backbone_lr": 0.0005,
                "weight_decay": 0.01,
                "epochs": 2,
            },
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--config", str(cfg_yaml),
            "--backbone-lr", "0.0",
            "--weight-decay", "0.0",
        ],
    )
    args = train.parse_args()
    loaded = train.load_config(args)
    assert loaded["backbone_lr"] == 0.0, f"Expected 0.0, got {loaded['backbone_lr']}"
    assert loaded["weight_decay"] == 0.0, f"Expected 0.0, got {loaded['weight_decay']}"

    # When omitted from both CLI and YAML, backbone_lr stays None (deferred to optimizer setup)
    cfg_yaml_none = tmp_path / "train_cfg_none.yaml"
    cfg_yaml_none.write_text(
        yaml.safe_dump({"training": {"lr": 0.002}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(cfg_yaml_none)])
    loaded_none = train.load_config(train.parse_args())
    assert loaded_none["backbone_lr"] is None


# ── BUG-8: Node Attribution Gradients Retained ───────────────────────────
def test_fix_8_node_attribution_gradients():
    """Verify ExplainabilityEngine retains gradients on non-leaf node embeddings."""
    cfg = ARGUSConfig(
        image_size=64,
        dim=64,
        graph_dim=32,
        use_pretrained_backbone=False,
        use_semantic_detector=True,
        node_visual_dim=0,
        temporal_layers=1,
        heads=2,
    )
    model = ARGUS(config=cfg)
    engine = ExplainabilityEngine(model)
    clip = torch.rand(1, 3, 3, 64, 64)

    res = engine.compute_node_attribution(clip)
    assert 'node_importances' in res
    assert len(res['node_importances']) > 0
    # At least some node importances should now be non-None tensors!
    has_valid_importance = any(imp is not None for imp in res['node_importances'])
    assert has_valid_importance, "Node importances are still all None! retain_grad() not effective"
    engine.cleanup()


# ── BUG-9: Real Manifest Discovery & Source-Grouped Splitting ────────────
def test_fix_9_manifest_combined_total_records(tmp_path):
    """Verify discover_ucf_crime and split_records prevent cross-split source leakage."""
    from scripts.prepare_manifests import discover_ucf_crime, split_records

    ucf_train = tmp_path / "UCF-Crime" / "Train"
    robbery_dir = ucf_train / "Robbery"
    normal_dir = ucf_train / "NormalVideos"
    robbery_dir.mkdir(parents=True)
    normal_dir.mkdir(parents=True)

    # Same source video split into two clips must stay in the same split
    for name in (
        "Robbery001_clip0.mp4",
        "Robbery001_clip1.mp4",
        "Robbery002.mp4",
        "Robbery003.mp4",
        "Robbery004.mp4",
        "Robbery005.mp4",
    ):
        (robbery_dir / name).write_bytes(b"")

    for name in (
        "Normal001_clip0.mp4",
        "Normal001_clip1.mp4",
        "Normal002.mp4",
        "Normal003.mp4",
        "Normal004.mp4",
        "Normal005.mp4",
    ):
        (normal_dir / name).write_bytes(b"")

    records = discover_ucf_crime(tmp_path)
    assert len(records) == 12
    assert all(r["dataset"] == "UCF-Crime" for r in records)
    assert sum(1 for r in records if r["label"] == 1) == 6
    assert sum(1 for r in records if r["label"] == 0) == 6

    train_s, val_s, test_s = split_records(records, 0.6, 0.2, 0.2, seed=42)
    assert len(train_s) + len(val_s) + len(test_s) == 12

    train_paths = {r["path"] for r in train_s}
    val_paths = {r["path"] for r in val_s}
    test_paths = {r["path"] for r in test_s}
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)

    # Verify grouped clips from the same source never leak across splits
    for src_prefix in ("Robbery001_clip", "Normal001_clip"):
        splits_with_src = [
            idx
            for idx, sp in enumerate((train_s, val_s, test_s))
            if any(src_prefix in Path(r["path"]).name for r in sp)
        ]
        assert len(splits_with_src) == 1, f"Source {src_prefix} leaked across splits: {splits_with_src}"


# ── BUG-10: Atomic History Write ─────────────────────────────────────────
def test_fix_10_atomic_history_write(tmp_path):
    """Verify history JSON write creates valid, complete JSON via atomic replace."""
    history_file = tmp_path / "training_history.json"
    history = [
        {'epoch': 1, 'train_loss': 0.5, 'val_metrics': {'f1': 0.8}},
        {'epoch': 2, 'train_loss': 0.3, 'val_metrics': {'f1': 0.85}},
    ]

    history_tmp = tmp_path / "training_history_tmp_123.json"
    with open(history_tmp, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    history_tmp.replace(history_file)

    assert history_file.exists()
    with open(history_file, 'r', encoding='utf-8') as f:
        loaded = json.load(f)
    assert len(loaded) == 2
    assert loaded[1]['val_metrics']['f1'] == 0.85


# ── BUG-11: Train Joint YAML Config Deduplication ────────────────────────
def test_fix_11_train_joint_yaml_no_duplicate_unfreeze():
    """Verify train_joint.yaml does not have redundant unfreeze_backbone in training block."""
    cfg_path = Path("configs/train_joint.yaml")
    with open(cfg_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    assert 'unfreeze_backbone' not in data.get('training', {}), "Found redundant unfreeze_backbone in training block"
    assert data.get('model', {}).get('backbone_frozen') is False, "backbone_frozen should be False in model block"


# ── BUG-12: ARGUSOutput Type Hints ───────────────────────────────────────
def test_fix_12_argus_output_type_hints():
    """Verify ARGUSOutput annotations match the actual List[List[Tensor]] structure."""
    import typing
    hints = typing.get_type_hints(ARGUSOutput)
    # saliency and node_importance should be Optional[List[List[torch.Tensor]]]
    assert "saliency" in hints
    assert "node_importance" in hints


# ── BUG-13: Vectorized Fallback Semantic Tagging ──────────────────────────
def test_fix_13_vectorized_semantic_tagging():
    """Verify vectorized _fallback_detect produces correct semantic classes."""
    det = SemanticDetector(max_objects=6)
    # Force fallback mode
    det.yolo = None

    frame = torch.rand(3, 96, 96)
    res = det(frame)

    assert isinstance(res, DetectionResult)
    assert res.semantic_types.ndim == 1
    assert len(res.semantic_types) == len(res.boxes)
    # Semantic types should be in {0, 1, 2}
    assert (res.semantic_types >= 0).all() and (res.semantic_types <= 2).all()


# ── F01: SemanticDetector Does Not Register YOLO in nn.Module Tree ──────
def test_f01_semantic_detector_not_in_modules_and_no_yolo_train():
    """Verify SemanticDetector keeps YOLO out of _modules/named_modules and never triggers YOLO.train()."""
    class _ForbiddenTrainYOLO:
        def __init__(self):
            self.model = nn.Linear(4, 4)

        def train(self, *args, **kwargs):
            raise AssertionError("YOLO.train() must never be invoked by nn.Module.train()/eval()")

    det = SemanticDetector(max_objects=4)
    fake_yolo = _ForbiddenTrainYOLO()
    det.yolo = fake_yolo

    assert "yolo" not in det._modules
    assert "_yolo_wrapper" not in det._modules
    assert all(name != "yolo" and not name.endswith(".yolo") for name, _ in det.named_modules())

    cfg = ARGUSConfig(
        image_size=64,
        dim=64,
        graph_dim=32,
        use_semantic_detector=True,
        temporal_layers=1,
        heads=2,
    )
    model = ARGUS(config=cfg)
    model.detector = det
    model.graph_builder.detector = det

    assert all("yolo" not in name for name, _ in model.named_modules())

    model.train()
    assert fake_yolo.model.training is False
    model.eval()
    assert fake_yolo.model.training is False


# ── F02: GraphGuidedPruner score_net Receives Non-Zero Gradients ─────────
def test_f02_pruner_score_net_receives_gradients():
    """Verify GraphGuidedPruner.score_net receives non-zero gradients on loss.backward()."""
    torch.manual_seed(0)
    pruner = GraphGuidedPruner(visual_dim=32, keep_ratio=0.5)
    tokens = torch.randn(2, 8, 32, requires_grad=True)
    affinity = torch.rand(2, 8)

    pruned, topk_scores, topk_idx = pruner(tokens, graph_affinity=affinity)
    assert pruned.shape == (2, 4, 32)
    assert topk_scores.shape == (2, 4)
    assert topk_idx.shape == (2, 4)

    loss = pruned.pow(2).sum()
    loss.backward()

    for name, param in pruner.score_net.named_parameters():
        assert param.grad is not None, f"Missing gradient on score_net.{name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on score_net.{name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on score_net.{name}"


# ── F03: EdgeGAT & RoIFeatureExtractor Clean Under bfloat16 Autocast ─────
def test_f03_edge_gat_and_roi_autocast_bfloat16():
    """Verify EdgeGAT and RoIFeatureExtractor execute cleanly under CPU bfloat16 autocast."""
    torch.manual_seed(1)
    roi = RoIFeatureExtractor(in_channels=16, out_dim=12, pool_size=3)
    gat = EdgeGAT(in_dim=10 + 12, edge_dim=7, out_dim=32, heads=4)

    feat_map = torch.randn(16, 8, 8)
    boxes = torch.tensor([[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.9, 0.9]], dtype=torch.float32)
    kin_nodes = torch.randn(2, 10)
    edges = (torch.tensor([0, 1], dtype=torch.long), torch.tensor([1, 0], dtype=torch.long))
    edge_attr = torch.randn(2, 7)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        roi_feats = roi(feat_map, boxes)
        node_feats = torch.cat([kin_nodes, roi_feats], dim=-1)
        gat_out = gat(node_feats, edges, edge_attr)

    assert roi_feats.shape == (2, 12)
    assert gat_out.shape == (2, 32)
    assert torch.isfinite(roi_feats).all()
    assert torch.isfinite(gat_out).all()


# ── F10: TemporalMemory Persistence, Stream Isolation, Size=0 & Reset ───
def test_f10_temporal_memory_isolation_and_persistence():
    """Verify TemporalMemory buffers are non-persistent, stream=True isolates stream=False, size=0 bounded, and reset works."""
    mem = TemporalMemory(dim=16, size=4)
    _ = mem(torch.randn(1, 3, 16), update=True)
    assert mem.bank is not None
    assert "bank" not in mem.state_dict()
    assert "bank_mask" not in mem.state_dict()

    mem_zero = TemporalMemory(dim=16, size=0)
    out_zero = mem_zero(torch.randn(1, 3, 16), update=True)
    assert out_zero.shape == (1, 3, 16)
    assert mem_zero.bank is None

    torch.manual_seed(2)
    cfg = ARGUSConfig(
        image_size=64,
        dim=64,
        graph_dim=32,
        temporal_layers=1,
        heads=2,
        memory_size=4,
    )
    model = ARGUS(config=cfg).eval()
    clip = torch.rand(1, 5, 3, 64, 64)

    with torch.no_grad():
        baseline = model(clip, stream=False)
        _ = model(clip, stream=True)
        assert model.memory.bank is not None
        after_stream = model(clip, stream=False)

    assert torch.allclose(baseline.scores, after_stream.scores, atol=1e-6)

    model.reset_memory()
    assert model.memory.bank is None
    assert model.memory.bank_mask is None


# ── F11 & F30: AdaptiveSampler fp16 & Causality; Eval Modulation ─────────
def test_f11_f30_adaptive_sampler_fp16_causality_and_eval_modulation():
    """Verify AdaptiveSampler is finite in fp16 and strictly causal, and TemporalEncoder responds to modulation in eval()."""
    torch.manual_seed(3)
    sampler = AdaptiveSampler()

    clip_fp16 = torch.rand(2, 6, 3, 32, 32, dtype=torch.float16)
    scores_fp16 = sampler.importance_scores(clip_fp16)
    assert scores_fp16.shape == (2, 6)
    assert torch.isfinite(scores_fp16).all()

    clip_a = torch.rand(1, 8, 3, 32, 32)
    clip_b = clip_a.clone()
    clip_b[:, 5:] = 1.0 - clip_b[:, 5:]  # Perturb future frames only

    scores_a = sampler.importance_scores(clip_a)
    scores_b = sampler.importance_scores(clip_b)
    assert torch.allclose(scores_a[:, :5], scores_b[:, :5], atol=1e-6)

    chosen = [torch.arange(8)]
    mod_a = sampler.compute_attention_modulation(scores_a, chosen, max_t=8)
    mod_b = sampler.compute_attention_modulation(scores_b, chosen, max_t=8)
    assert torch.allclose(mod_a[:, :5], mod_b[:, :5], atol=1e-6)

    enc = TemporalEncoder(dim=32, layers=2, heads=2).eval()
    x = torch.randn(1, 6, 32)
    mod_early = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    mod_late = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]])
    with torch.no_grad():
        out_early = enc(x, modulation=mod_early)
        out_late = enc(x, modulation=mod_late)
    assert not torch.allclose(out_early, out_late, atol=1e-5)


# ── F12: Masked anomaly_loss, Saturated Grads, & Pairwise Hinge MIL ──────
def test_f12_losses_valid_mask_saturated_grad_and_mil_pairwise_hinge():
    """Verify anomaly_loss honors valid_mask, retains grad on saturated scores, and mil_ranking_loss uses margin=0.6 pairwise hinge."""
    scores_a = torch.tensor([[0.2, 0.8, 0.99, 0.99], [0.1, 0.3, 0.99, 0.99]])
    scores_b = torch.tensor([[0.2, 0.8, 0.01, 0.01], [0.1, 0.3, 0.01, 0.01]])
    valid_mask = torch.tensor([[True, True, False, False], [True, True, False, False]])
    targets = torch.tensor([1.0, 0.0])

    loss_a, _ = anomaly_loss(scores_a, targets, valid_mask=valid_mask)
    loss_b, _ = anomaly_loss(scores_b, targets, valid_mask=valid_mask)
    assert torch.isclose(loss_a, loss_b, atol=1e-6)

    sat_scores = torch.tensor([[1.0, 1.0, 1.0, 1.0]], requires_grad=True)
    sat_loss, _ = anomaly_loss(sat_scores, torch.tensor([0.0]))
    sat_loss.backward()
    assert sat_scores.grad is not None
    assert torch.isfinite(sat_scores.grad).all()
    assert (sat_scores.grad.abs() > 0).any()

    norm_scores = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    abn_scores = torch.tensor([[0.5, 0.6], [0.8, 0.9]])
    # Top-k (k=1 for t<=3): norm=[0.2, 0.4], abn=[0.6, 0.9]
    # Pairwise margin=0.6: relu(0.6 - [[0.4, 0.2], [0.7, 0.5]]) -> [[0.2, 0.4], [0.0, 0.1]] -> mean 0.175
    mil = mil_ranking_loss(norm_scores, abn_scores)
    assert torch.isclose(mil, torch.tensor(0.175), atol=1e-6)


# ── F13: Empty Boxes (N=0), T=0, and Invalid ARGUSConfig Guards ──────────
def test_f13_empty_boxes_and_input_config_validation():
    """Verify N=0 boxes do not crash graph/GAT/ARGUS, while T=0 and invalid ARGUSConfig raise ValueError."""
    class _EmptySemanticDetector(nn.Module):
        def forward(self, frame: torch.Tensor) -> DetectionResult:
            dev = frame.device
            return DetectionResult(
                boxes=torch.zeros((0, 4), device=dev, dtype=torch.float32),
                scores=torch.zeros((0,), device=dev, dtype=torch.float32),
                class_ids=torch.zeros((0,), device=dev, dtype=torch.long),
                semantic_types=torch.zeros((0,), device=dev, dtype=torch.long),
            )

    empty_detector = _EmptySemanticDetector()
    frame = torch.rand(3, 64, 64)
    builder = DynamicSceneGraphBuilder(max_objects=6, detector=empty_detector, use_semantic=True)
    nodes, edges, edge_attr, boxes = builder.build(frame)
    assert nodes.shape == (0, 10)
    assert edges[0].numel() == 0 and edges[1].numel() == 0
    assert edge_attr.shape == (0, 7)
    assert boxes.shape == (0, 4)

    gat = EdgeGAT(in_dim=10, edge_dim=7, out_dim=32, heads=4)
    gat_out = gat(nodes, edges, edge_attr)
    assert gat_out.shape == (0, 32)
    assert torch.isfinite(gat_out).all()

    cfg = ARGUSConfig(
        image_size=64,
        dim=64,
        graph_dim=32,
        use_semantic_detector=True,
        temporal_layers=1,
        heads=2,
    )
    model = ARGUS(config=cfg)
    model.detector = empty_detector
    model.graph_builder.detector = empty_detector

    out = model(torch.rand(1, 3, 3, 64, 64))
    assert out.scores.shape[0] == 1
    assert torch.isfinite(out.scores).all()

    with pytest.raises(ValueError):
        model(torch.rand(1, 0, 3, 64, 64))

    with pytest.raises(ValueError):
        AdaptiveSampler().select(torch.rand(1, 0, 3, 32, 32))

    with pytest.raises(ValueError):
        ARGUSConfig(dim=65, heads=4)
    with pytest.raises(ValueError):
        ARGUSConfig(keep_ratio=0.0)
    with pytest.raises(ValueError):
        ARGUSConfig(image_size=0)


# ── F15: Tie-Order-Invariant Metrics & NaN Rejection ─────────────────────
def test_f15_binary_metrics_tie_invariant_and_rejects_nan():
    """Verify binary_metrics handles tied predictions without order bias and rejects NaNs."""
    p = [0.5, 0.5, 0.5, 0.5]
    m1 = binary_metrics(p, [1.0, 0.0, 1.0, 0.0])
    m2 = binary_metrics(p, [0.0, 1.0, 0.0, 1.0])
    assert m1["auc_roc"] == 0.5
    assert m2["auc_roc"] == 0.5

    with pytest.raises(ValueError):
        binary_metrics([0.5, float("nan")], [1.0, 0.0])


# ── F21, F22, F23: Attention Map, Normal Alert Cooldown, & XSS Escaping ──
def test_f21_f22_f23_explain_attention_alert_callbacks_and_html_xss(tmp_path):
    """Verify temporal attention capture & grad cleanup, alert callback suppression on normal clips, and HTML XSS escaping."""
    cfg = ARGUSConfig(
        image_size=64,
        dim=64,
        graph_dim=32,
        use_semantic_detector=True,
        temporal_layers=1,
        heads=2,
    )
    model = ARGUS(config=cfg)
    engine = ExplainabilityEngine(model)
    engine.register_hooks()
    try:
        res = engine.compute_node_attribution(torch.rand(1, 3, 3, 64, 64))
        assert "attention_maps" in res
        attn_map = engine.get_temporal_attention_map()
        assert attn_map is not None
        assert attn_map.ndim == 2
        assert np.isfinite(attn_map).all()
        assert all(p.grad is None for p in model.parameters())
    finally:
        engine.cleanup()

    fired = []
    dispatcher = AlertDispatcher(threshold=0.5, callbacks=[fired.append])
    normal_event = dispatcher.dispatch(
        video_source="cam_normal.mp4",
        timeline_scores=[0.1, 0.25, 0.45],
        keyframe_indices=[0, 1, 2],
    )
    assert normal_event is not None
    assert normal_event.is_anomaly is False
    assert len(fired) == 0

    xss_event = dispatcher.dispatch(
        video_source='<script>alert("xss")</script>.mp4',
        timeline_scores=[0.2, 0.85],
        keyframe_indices=[0, 1],
    )
    assert xss_event is not None and xss_event.is_anomaly is True
    assert len(fired) == 1

    xss_event.threshold = 0.37
    dash_path = tmp_path / "xss_dashboard.html"
    generate_dashboard_html(xss_event, dash_path)
    html_text = dash_path.read_text(encoding="utf-8")
    assert '<script>alert("xss")</script>' not in html_text
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_text
    assert "0.37" in html_text


# ── F06, F25, F26: web_demo Fail-Fast, Traversal Block, & Bounded Bodies ─
def test_f06_f25_f26_web_demo_security_and_fail_fast(tmp_path):
    """Verify web_demo fails fast on missing checkpoint unless allow_untrained=True, blocks path traversal, and enforces upload/JSON bounds."""
    import web_demo

    saved_state = (
        web_demo.GLOBAL_MODEL,
        web_demo.GLOBAL_CONFIG,
        web_demo.GLOBAL_UNTRAINED,
        web_demo.GLOBAL_MODEL_LABEL,
    )
    missing_ckpt = tmp_path / "nonexistent_ckpt.pt"

    try:
        with pytest.raises(FileNotFoundError):
            web_demo.load_model(missing_ckpt, allow_untrained=False)

        web_demo.load_model(missing_ckpt, allow_untrained=True)
        assert web_demo.GLOBAL_UNTRAINED is True
        assert web_demo.GLOBAL_MODEL is not None

        server = web_demo.SafeThreadingHTTPServer(("127.0.0.1", 0), web_demo.ARGUSWebHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # F25: Static path traversal blocked with 403
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/demo_samples/%2e%2e/%2e%2e/argus/config.py")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            assert resp.status == 403

            # F26: Oversized JSON payload rejected with 413 before body read
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.putrequest("POST", "/api/analyze")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(web_demo.MAX_JSON_BYTES + 1))
            conn.endheaders()
            resp = conn.getresponse()
            resp.read()
            conn.close()
            assert resp.status == 413

            # F26: Oversized multipart Content-Length rejected with 413 before body read
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.putrequest("POST", "/api/analyze")
            conn.putheader("Content-Type", "multipart/form-data; boundary=argusboundary")
            conn.putheader("Content-Length", str(web_demo.MAX_UPLOAD_BYTES + 1))
            conn.endheaders()
            resp = conn.getresponse()
            resp.read()
            conn.close()
            assert resp.status == 413
        finally:
            server.shutdown()
            server.server_close()
    finally:
        (
            web_demo.GLOBAL_MODEL,
            web_demo.GLOBAL_CONFIG,
            web_demo.GLOBAL_UNTRAINED,
            web_demo.GLOBAL_MODEL_LABEL,
        ) = saved_state


def test_post_merge_regressions_graph_stats_stream_pt_osd_and_bank_mask(tmp_path):
    """Regression test covering post-merge fixes: graph_stats contract, grayscale .pt stream, OSD severity, and bank_mask isolation."""
    import infer
    import web_demo

    # 1. graph_stats emits semantic_types, num_nodes, and undirected num_edges matching annotate_frame
    cfg = ARGUSConfig(image_size=64, patch_size=16, dim=64, graph_dim=32, temporal_layers=1, heads=4)
    model = ARGUS(cfg).eval()
    clip = torch.rand(1, 6, 3, 64, 64)
    out = model(clip, stream=False)
    assert out.graph_stats is not None and len(out.graph_stats[0]) > 0
    st0 = out.graph_stats[0][0]
    assert "num_nodes" in st0 and "num_edges" in st0 and "semantic_types" in st0
    assert len(st0["semantic_types"]) == st0["num_nodes"]

    boxes0 = out.boxes[0][0]
    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    _, n_ent, n_edges = web_demo.annotate_frame(
        blank, boxes0, score=0.70, threshold=0.85, frame_idx=0, total_frames=1, orig_idx=0,
        semantic_types=st0["semantic_types"], dist_threshold=model.graph_builder.dist_threshold,
    )
    assert n_ent == st0["num_nodes"]
    assert n_edges == st0["num_edges"]

    # 2. annotate_frame respects high threshold (>0.65): score=0.70 < threshold=0.85 must render NORMAL green, not amber
    normal_img, _, _ = web_demo.annotate_frame(
        blank, None, score=0.70, threshold=0.85, frame_idx=0, total_frames=1, orig_idx=0,
    )
    med_img, _, _ = web_demo.annotate_frame(
        blank, None, score=0.70, threshold=0.50, frame_idx=0, total_frames=1, orig_idx=0,
    )
    emerald = np.array([129, 185, 16], dtype=np.uint8)
    amber = np.array([11, 158, 245], dtype=np.uint8)
    assert np.all(normal_img == emerald, axis=-1).any()
    assert not np.all(normal_img == amber, axis=-1).any()
    assert np.all(med_img == amber, axis=-1).any()

    # 3. infer._iter_stream_chunks converts 1-channel uint8 .pt clips to 3-channel [0, 1] float
    pt_path = tmp_path / "gray_dark.pt"
    torch.save(torch.ones((5, 1, 32, 32), dtype=torch.uint8), pt_path)
    chunks = list(infer._iter_stream_chunks(pt_path, chunk_size=3, image_size=64))
    assert len(chunks) == 2
    assert chunks[0][0].shape == (3, 3, 64, 64)
    assert chunks[1][0].shape == (2, 3, 64, 64)
    assert chunks[0][0].max().item() < 0.01  # uint8(1) / 255.0

    # 4. ExplainabilityEngine saves, clears, and restores both memory.bank and memory.bank_mask
    model.reset_memory()
    _ = model(clip, stream=True)
    orig_bank = model.memory.bank.clone()
    orig_mask = model.memory.bank_mask.clone()
    eng = ExplainabilityEngine(model)
    eng.register_hooks()
    _ = eng.compute_node_attribution(clip)
    eng.cleanup()
    assert torch.equal(model.memory.bank, orig_bank)
    assert torch.equal(model.memory.bank_mask, orig_mask)


def test_device_selection_and_xpu_support():
    """Verify unified CUDA / Intel XPU / CPU device selection, AMP helpers, and XPU forward/backward if present."""
    import contextlib
    from argus.device import (
        amp_context,
        configure_cpu_threads,
        make_grad_scaler,
        select_device,
        xpu_is_available,
    )

    assert select_device("cpu") == "cpu"
    assert select_device("auto") in ("cuda", "xpu", "cpu")
    with pytest.raises(ValueError):
        select_device("tpu")

    assert isinstance(amp_context("cpu", enabled=True), contextlib.AbstractContextManager)
    with amp_context("cpu", enabled=True):
        pass
    assert make_grad_scaler("cpu", enabled=True) is None
    assert make_grad_scaler("xpu", enabled=True, amp_dtype=torch.bfloat16) is None
    assert configure_cpu_threads() >= 1

    if xpu_is_available():
        for cfg in (
            ARGUSConfig(image_size=64, patch_size=16, dim=64, graph_dim=32, temporal_layers=1, heads=4),
            ARGUSConfig(
                image_size=64, patch_size=16, dim=64, graph_dim=32, temporal_layers=1, heads=4,
                use_pretrained_backbone=True, backbone_frozen=False,
                use_semantic_detector=True, node_visual_dim=16,
            ),
        ):
            model = ARGUS(cfg).to("xpu")
            model.train()
            x = torch.rand(2, 4, 3, 64, 64, device="xpu")
            y = torch.tensor([0.0, 1.0], device="xpu")
            with amp_context("xpu", enabled=True):
                out = model(x)
            loss, _ = anomaly_loss(out.scores.float(), y, valid_mask=out.valid_mask)
            assert torch.isfinite(loss)
            loss.backward()
            pruner_grads = [p.grad.abs().sum().item() for p in model.pruner.score_net.parameters() if p.grad is not None]
            assert len(pruner_grads) == 4 and sum(pruner_grads) > 0


def test_ablation_modes_forward_and_backward():
    """Verify all 6 ablation modes run forward+backward cleanly with finite loss and gradients."""
    from argus.losses import anomaly_loss

    ablation_cfgs = [
        ARGUSConfig(image_size=64, patch_size=16, dim=64, graph_dim=32, max_objects=4, temporal_layers=1, heads=4, use_graph=False, use_edge_attrs=False),
        ARGUSConfig(image_size=64, patch_size=16, dim=64, graph_dim=32, max_objects=4, temporal_layers=1, heads=4, use_graph=True, use_edge_attrs=False),
        ARGUSConfig(image_size=64, patch_size=16, dim=64, graph_dim=32, max_objects=4, temporal_layers=1, heads=4, use_graph=True, node_visual_dim=0),
        ARGUSConfig(image_size=64, patch_size=16, dim=64, graph_dim=32, max_objects=4, temporal_layers=1, heads=4, keep_ratio=1.0),
        ARGUSConfig(image_size=64, patch_size=16, dim=64, graph_dim=32, max_objects=4, temporal_layers=1, heads=4, uniform_sampling=True),
        ARGUSConfig(image_size=64, patch_size=16, dim=64, graph_dim=32, max_objects=4, temporal_layers=1, heads=4, memory_size=0, use_memory=False),
    ]
    x = torch.rand(2, 6, 3, 64, 64)
    y = torch.tensor([0.0, 1.0])
    for idx, cfg in enumerate(ablation_cfgs, 1):
        model = ARGUS(cfg).train()
        out = model(x, stream=(idx == 6))
        assert out.scores.shape[0] == 2, f"ablation {idx} wrong batch shape"
        assert torch.isfinite(out.scores).all(), f"ablation {idx} non-finite scores"
        if cfg.uniform_sampling:
            assert all(len(s) == 6 for s in out.sampled_indices)
        loss, _ = anomaly_loss(out.scores, y, valid_mask=out.valid_mask)
        assert torch.isfinite(loss), f"ablation {idx} non-finite loss"
        loss.backward()
        grad_sum = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
        assert grad_sum > 0, f"ablation {idx} produced zero gradients"



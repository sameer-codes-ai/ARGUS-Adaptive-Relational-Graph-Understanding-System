"""Official UCF-Crime Frame-Level Sliding-Window Evaluator for ARGUS."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from argus.config import ARGUSConfig
from argus.device import (
    amp_context,
    configure_cpu_threads,
    device_display_name,
    device_type_of,
    select_device,
    synchronize_device,
)
from argus.metrics import binary_metrics
from argus.model import ARGUS


DEFAULT_ANNOTATIONS = Path(
    r"c:\Users\Omkar Joshi\Downloads\Argus + Results\data\ucf_crime_temporal_annotations.txt"
)
DEFAULT_TEST_DIR = Path(
    r"c:\Users\Omkar Joshi\Downloads\Argus + Results\datasets\preprocessed_ucf_test"
)


def load_annotations(ann_path: Path) -> Dict[str, Tuple[str, List[Tuple[int, int]]]]:
    """Parse UCF-Crime temporal annotation lines into {stem: (category, intervals)}."""
    if not ann_path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")

    entries: Dict[str, Tuple[str, List[Tuple[int, int]]]] = {}
    for raw in ann_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.strip().split()
        if len(parts) < 6:
            continue
        stem = Path(parts[0]).stem
        category = parts[1]
        coords = [int(x) for x in parts[2:6]]
        intervals: List[Tuple[int, int]] = []
        for s_idx, e_idx in ((coords[0], coords[1]), (coords[2], coords[3])):
            if s_idx >= 0 and e_idx >= s_idx:
                intervals.append((s_idx, e_idx))
        entries[stem] = (category, intervals)
    return entries


def build_frame_ground_truth(
    frame_indices: List[int], intervals: List[Tuple[int, int]]
) -> np.ndarray:
    """Build binary ground truth array matching the sampled frame_indices of a .pt clip."""
    y = np.zeros(len(frame_indices), dtype=np.int32)
    if not intervals:
        return y
    idx_arr = np.asarray(frame_indices, dtype=np.int64)
    for start_f, end_f in intervals:
        y[(idx_arr >= start_f) & (idx_arr <= end_f)] = 1
    return y


def _roc_curve_np(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (fpr, tpr, thresholds) cleanly without requiring scikit-learn."""
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0])
    order = np.argsort(-y_scores, kind="mergesort")
    scores_sorted = y_scores[order]
    y_sorted = y_true[order]
    distinct = np.r_[np.flatnonzero(np.diff(scores_sorted)), len(scores_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = (1 + distinct) - tps
    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    thresholds = np.r_[scores_sorted[0] + 1e-5, scores_sorted[distinct]]
    return fpr, tpr, thresholds


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[float, float]:
    """Compute Equal Error Rate (EER) and threshold."""
    if len(np.unique(y_true)) < 2:
        return float("nan"), 0.5
    fpr, tpr, thresholds = _roc_curve_np(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    thresh = float(thresholds[idx]) if idx < len(thresholds) else 0.5
    return eer, thresh


def _interp_window_scores(
    sel_idx: np.ndarray, sel_scores: np.ndarray, clip_len: int
) -> np.ndarray:
    """Linearly interpolate sparse sampled-frame scores across [0, clip_len)."""
    if len(sel_idx) == 0:
        return np.zeros(clip_len, dtype=np.float32)
    if len(sel_idx) == 1:
        return np.full(clip_len, float(sel_scores[0]), dtype=np.float32)
    return np.interp(np.arange(clip_len), sel_idx, sel_scores).astype(np.float32)


def evaluate_single_video(
    model: ARGUS,
    frames_tensor: torch.Tensor,
    clip_len: int,
    stride: int,
    aggregation: str,
    streaming: bool,
    batch_size: int,
    device: str,
    use_amp: bool,
) -> np.ndarray:
    """Run sliding-window evaluation on a single (N, 3, H, W) tensor."""
    num_frames = frames_tensor.shape[0]
    if num_frames == 0:
        return np.array([], dtype=np.float32)

    if num_frames < clip_len:
        pad = frames_tensor[-1:].repeat(clip_len - num_frames, 1, 1, 1)
        padded = torch.cat([frames_tensor, pad], dim=0).unsqueeze(0).to(device)
        with torch.no_grad(), amp_context(device, enabled=use_amp):
            out = model(padded, stream=streaming)
        if streaming:
            model.reset_memory()
        sel_idx = out.sampled_indices[0].detach().cpu().numpy()
        k = len(sel_idx)
        sel_scores = out.scores[0, :k].detach().float().cpu().numpy()
        return np.clip(_interp_window_scores(sel_idx, sel_scores, clip_len)[:num_frames], 0.0, 1.0)

    starts = list(range(0, num_frames - clip_len + 1, stride))
    if starts[-1] + clip_len < num_frames:
        starts.append(num_frames - clip_len)

    accum_scores = np.full(num_frames, -1e9 if aggregation == "max" else 0.0, dtype=np.float32)
    accum_counts = np.zeros(num_frames, dtype=np.float32)

    step = 1 if streaming else max(1, batch_size)
    with torch.no_grad():
        for i in range(0, len(starts), step):
            chunk_starts = starts[i : i + step]
            clips = torch.stack([frames_tensor[s : s + clip_len] for s in chunk_starts], dim=0).to(device)
            with amp_context(device, enabled=use_amp):
                out = model(clips, stream=streaming)
            for b_idx, start_f in enumerate(chunk_starts):
                sel_idx = out.sampled_indices[b_idx].detach().cpu().numpy()
                k = len(sel_idx)
                sel_scores = out.scores[b_idx, :k].detach().float().cpu().numpy()
                w_scores = _interp_window_scores(sel_idx, sel_scores, clip_len)
                if aggregation == "mean":
                    accum_scores[start_f : start_f + clip_len] += w_scores
                    accum_counts[start_f : start_f + clip_len] += 1.0
                else:
                    accum_scores[start_f : start_f + clip_len] = np.maximum(
                        accum_scores[start_f : start_f + clip_len], w_scores
                    )
                    accum_counts[start_f : start_f + clip_len] = 1.0

    if streaming:
        model.reset_memory()

    if aggregation == "mean":
        final_scores = accum_scores / np.maximum(accum_counts, 1.0)
    else:
        final_scores = np.where(accum_scores < -1e8, 0.0, accum_scores)
    return np.clip(final_scores, 0.0, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Official UCF-Crime Frame-Level AUC Evaluator for ARGUS.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to ARGUS checkpoint (.pt).")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS, help="UCF-Crime annotation txt path.")
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR, help="Directory with preprocessed_ucf_test .pt files.")
    parser.add_argument("--stride", type=int, default=16, help="Sliding window stride.")
    parser.add_argument("--clip-len", type=int, default=16, help="Sliding window clip length.")
    parser.add_argument("--batch-size", type=int, default=4, help="Window batch size when --streaming is not set.")
    parser.add_argument("--aggregation", choices=["mean", "max"], default="mean", help="Overlap aggregation.")
    parser.add_argument("--streaming", action="store_true", help="Enable causal FIFO streaming memory per video.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device: 'auto', 'xpu', 'cuda', or 'cpu'.")
    parser.add_argument("--amp", action="store_true", help="Enable AMP autocast on XPU/CUDA.")
    parser.add_argument("--cpu-threads", type=int, default=None, help="Intra-op CPU threads.")
    parser.add_argument("--max-videos", type=int, default=None, help="Limit number of videos for smoke test.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save evaluation JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_cpu_threads(args.cpu_threads)
    device = select_device(args.device)
    use_amp = bool(args.amp and device_type_of(device) in ("cuda", "xpu"))
    print(f"UCF-Crime Frame Evaluator | Device: {device_display_name(device)} | AMP: {use_amp} | Streaming: {args.streaming}")

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    ann_map = load_annotations(args.annotations)
    pt_files = {p.stem: p for p in sorted(args.test_dir.rglob("*.pt"))}
    matched_stems = [s for s in sorted(ann_map.keys()) if s in pt_files]
    missing_stems = [s for s in sorted(ann_map.keys()) if s not in pt_files]
    if missing_stems:
        raise FileNotFoundError(f"Missing {len(missing_stems)} annotated UCF videos in {args.test_dir}, first: {missing_stems[:5]}")
    if args.max_videos is not None:
        matched_stems = matched_stems[: args.max_videos]

    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    saved_cfg = state.get("config", {}) if isinstance(state, dict) else {}
    config = ARGUSConfig.from_dict(saved_cfg) if saved_cfg else ARGUSConfig()
    model = ARGUS(config=config).to(device)
    model_state = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(model_state)
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint} (Epoch {state.get('epoch', '?')}, img_size={config.image_size})")
    print(f"Videos matched: {len(matched_stems)} / {len(ann_map)}")

    all_scores: List[float] = []
    all_labels: List[int] = []
    normal_scores: List[float] = []
    per_category: Dict[str, Dict[str, List]] = {}
    total_frames = 0

    synchronize_device(device)
    t0 = time.perf_counter()

    for stem in tqdm(matched_stems, desc="UCF-Crime Videos", unit="video"):
        category, intervals = ann_map[stem]
        pt_data = torch.load(pt_files[stem], map_location="cpu", weights_only=True)
        frames = pt_data["frames"] if isinstance(pt_data, dict) else pt_data
        frame_indices = pt_data.get("frame_indices") if isinstance(pt_data, dict) else None
        if frame_indices is None:
            frame_indices = list(range(frames.shape[0]))

        frames_f32 = frames.float() / 255.0
        if frames_f32.shape[-2] != config.image_size or frames_f32.shape[-1] != config.image_size:
            frames_f32 = F.interpolate(
                frames_f32,
                size=(config.image_size, config.image_size),
                mode="bilinear",
                align_corners=False,
            )

        y_true = build_frame_ground_truth(frame_indices, intervals)
        scores = evaluate_single_video(
            model=model,
            frames_tensor=frames_f32,
            clip_len=args.clip_len,
            stride=args.stride,
            aggregation=args.aggregation,
            streaming=args.streaming,
            batch_size=args.batch_size,
            device=device,
            use_amp=use_amp,
        )

        n_pts = min(len(scores), len(y_true))
        scores_v = scores[:n_pts]
        labels_v = y_true[:n_pts]

        all_scores.extend(scores_v.tolist())
        all_labels.extend(labels_v.tolist())
        total_frames += n_pts

        if not intervals:
            normal_scores.extend(scores_v.tolist())

        cat_entry = per_category.setdefault(category, {"scores": [], "labels": []})
        cat_entry["scores"].extend(scores_v.tolist())
        cat_entry["labels"].extend(labels_v.tolist())

    synchronize_device(device)
    elapsed = time.perf_counter() - t0

    y_true_all = np.asarray(all_labels, dtype=np.int32)
    y_scores_all = np.asarray(all_scores, dtype=np.float64)

    overall = binary_metrics(y_scores_all, y_true_all, threshold=0.5)
    has_both = len(np.unique(y_true_all)) > 1
    eer, eer_thresh = compute_eer(y_true_all, y_scores_all) if has_both else (float("nan"), 0.5)

    preds_50 = (y_scores_all >= 0.50).astype(np.int32)
    tp = int(np.sum((preds_50 == 1) & (y_true_all == 1)))
    fp = int(np.sum((preds_50 == 1) & (y_true_all == 0)))
    tn = int(np.sum((preds_50 == 0) & (y_true_all == 0)))
    fn = int(np.sum((preds_50 == 0) & (y_true_all == 1)))

    if normal_scores:
        norm_arr = np.asarray(normal_scores, dtype=np.float64)
        far_50 = float(np.mean(norm_arr >= 0.50))
        far_eer = float(np.mean(norm_arr >= eer_thresh)) if np.isfinite(eer_thresh) else float("nan")
    else:
        far_50, far_eer = float("nan"), float("nan")

    cat_summary = {}
    for cat, cdata in sorted(per_category.items()):
        c_labels = np.asarray(cdata["labels"], dtype=np.int32)
        c_scores = np.asarray(cdata["scores"], dtype=np.float64)
        c_entry = {
            "frames": int(len(c_labels)),
            "anomaly_frames": int(np.sum(c_labels == 1)),
            "mean_score": round(float(np.mean(c_scores)), 4),
            "far_tau_050": round(float(np.mean(c_scores[c_labels == 0] >= 0.50)), 4) if np.any(c_labels == 0) else None,
        }
        if len(np.unique(c_labels)) > 1:
            cm = binary_metrics(c_scores, c_labels, threshold=0.5)
            c_entry["roc_auc"] = cm["auc_roc"]
            c_entry["pr_auc"] = cm["average_precision"]
        cat_summary[cat] = c_entry

    fps = total_frames / max(elapsed, 1e-6)
    results = {
        "protocol": "UCF-Crime Official Frame-Level Sliding Window (Sultani et al. CVPR 2018)",
        "checkpoint": str(args.checkpoint),
        "device": device_display_name(device),
        "amp": use_amp,
        "sliding_window": {
            "clip_len": args.clip_len,
            "stride": args.stride,
            "aggregation": args.aggregation,
            "streaming": args.streaming,
        },
        "videos_evaluated": len(matched_stems),
        "total_frames_evaluated": total_frames,
        "elapsed_s": round(elapsed, 2),
        "fps": round(fps, 2),
        "metrics": {
            "frame_roc_auc": overall["auc_roc"] if has_both else None,
            "frame_pr_auc": overall["average_precision"] if has_both else None,
            "eer": round(eer, 4) if np.isfinite(eer) else None,
            "eer_threshold": round(eer_thresh, 4) if np.isfinite(eer_thresh) else None,
            "false_alarm_rate_tau_050": round(far_50, 4) if np.isfinite(far_50) else None,
            "false_alarm_rate_tau_eer": round(far_eer, 4) if np.isfinite(far_eer) else None,
            "accuracy_tau_050": overall["accuracy"],
            "precision_tau_050": overall["precision"],
            "recall_tau_050": overall["recall"],
            "f1_score_tau_050": overall["f1"],
        },
        "confusion_matrix_tau_050": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "per_category": cat_summary,
    }

    print("\n" + "=" * 60)
    print("       UCF-CRIME FRAME-LEVEL ZERO-SHOT RESULTS")
    print("=" * 60)
    print(f"  Frame ROC-AUC:      {results['metrics']['frame_roc_auc']}")
    print(f"  Frame PR-AUC:       {results['metrics']['frame_pr_auc']}")
    print(f"  EER (thresh):       {results['metrics']['eer']} ({results['metrics']['eer_threshold']})")
    print(f"  FAR @ 0.50:         {results['metrics']['false_alarm_rate_tau_050']}")
    print(f"  Accuracy @ 0.50:    {results['metrics']['accuracy_tau_050']}")
    print(f"  F1-Score @ 0.50:    {results['metrics']['f1_score_tau_050']}")
    print(f"  Frames / Speed:     {total_frames} frames in {elapsed:.2f}s ({fps:.1f} FPS)")
    print("=" * 60)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[OK] Saved results to {args.output_json}")


if __name__ == "__main__":
    main()

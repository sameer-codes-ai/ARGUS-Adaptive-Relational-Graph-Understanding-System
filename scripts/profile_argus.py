"""Offline Hardware Profiling & O(1) Streaming Memory Benchmark for ARGUS."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import psutil
import torch

from argus.config import ARGUSConfig
from argus.device import (
    amp_context,
    configure_cpu_threads,
    device_display_name,
    device_type_of,
    select_device,
    synchronize_device,
)
from argus.model import ARGUS


def _load_model_from_ckpt(ckpt_path: Path, device: str) -> tuple[ARGUS, ARGUSConfig]:
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    saved_cfg = state.get("config", {}) if isinstance(state, dict) else {}
    cfg = ARGUSConfig.from_dict(saved_cfg) if saved_cfg else ARGUSConfig()
    model = ARGUS(config=cfg).to(device)
    model_state = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(model_state)
    model.eval()
    return model, cfg


def benchmark_checkpoint(
    name: str,
    ckpt_path: Path,
    eval_json_path: Path,
    device: str,
    use_amp: bool,
    warmup: int = 3,
    iters: int = 12,
) -> Dict[str, Any]:
    """Measure parameters, streaming FPS/latency, and RSS memory for a checkpoint."""
    proc = psutil.Process()
    model, cfg = _load_model_from_ckpt(ckpt_path, device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    sample = torch.rand(1, 16, 3, cfg.image_size, cfg.image_size, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            with amp_context(device, enabled=use_amp):
                _ = model(sample, stream=False)
        synchronize_device(device)

        latencies_ms: List[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            with amp_context(device, enabled=use_amp):
                _ = model(sample, stream=False)
            synchronize_device(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps_bench = (16.0 * 1000.0) / max(mean_ms, 1e-6)
    rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    eval_metrics = {}
    if eval_json_path.is_file():
        eval_metrics = json.loads(eval_json_path.read_text(encoding="utf-8"))

    del model
    gc.collect()
    if device_type_of(device) == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.empty_cache()

    return {
        "name": name,
        "checkpoint": str(ckpt_path),
        "device": device_display_name(device),
        "amp": use_amp,
        "params_m": round(total_params / 1e6, 3),
        "trainable_params_m": round(trainable_params / 1e6, 3),
        "bench_latency_ms": round(mean_ms, 2),
        "bench_p95_ms": round(p95_ms, 2),
        "bench_fps": round(fps_bench, 2),
        "process_rss_mb": round(rss_mb, 2),
        "eval_fps": eval_metrics.get("fps", round(fps_bench, 2)),
        "accuracy": eval_metrics.get("accuracy"),
        "f1": eval_metrics.get("f1"),
        "auc_roc": eval_metrics.get("auc_roc"),
        "average_precision": eval_metrics.get("average_precision"),
    }


def profile_streaming_memory(
    ckpt_path: Path,
    device: str,
    use_amp: bool,
    num_clips: int = 240,
    sample_every: int = 12,
) -> Dict[str, Any]:
    """Prove O(1) bounded memory during continuous streaming inference."""
    proc = psutil.Process()
    model, cfg = _load_model_from_ckpt(ckpt_path, device)
    model.reset_memory()

    x = torch.rand(1, 16, 3, cfg.image_size, cfg.image_size, device=device)
    # Warm up caches/kernels before measuring memory drift
    with torch.no_grad():
        for _ in range(3):
            with amp_context(device, enabled=use_amp):
                _ = model(x, stream=True)
        synchronize_device(device)

    model.reset_memory()
    base_rss = proc.memory_info().rss / (1024.0 * 1024.0)
    samples: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for step in range(1, num_clips + 1):
            with amp_context(device, enabled=use_amp):
                _ = model(x, stream=True)
            if step % sample_every == 0 or step == 1 or step == num_clips:
                synchronize_device(device)
                rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
                bank = model.memory.bank
                bank_kb = (bank.numel() * bank.element_size() / 1024.0) if bank is not None else 0.0
                bank_slots = int(bank.shape[1]) if bank is not None else 0
                samples.append({
                    "clip": step,
                    "frames": step * 16,
                    "rss_mb": round(rss_mb, 2),
                    "rss_delta_mb": round(rss_mb - base_rss, 2),
                    "bank_slots": bank_slots,
                    "bank_kb": round(bank_kb, 2),
                })

    elapsed = time.perf_counter() - t0
    rss_vals = np.array([s["rss_mb"] for s in samples], dtype=np.float64)
    clip_vals = np.array([s["clip"] for s in samples], dtype=np.float64)
    slope = float(np.polyfit(clip_vals, rss_vals, 1)[0]) if len(samples) >= 2 else 0.0

    del model
    gc.collect()
    return {
        "checkpoint": str(ckpt_path),
        "device": device_display_name(device),
        "num_clips": num_clips,
        "total_frames": num_clips * 16,
        "elapsed_s": round(elapsed, 2),
        "throughput_fps": round((num_clips * 16) / max(elapsed, 1e-6), 2),
        "baseline_rss_mb": round(base_rss, 2),
        "final_rss_mb": samples[-1]["rss_mb"],
        "net_drift_mb": round(samples[-1]["rss_mb"] - base_rss, 2),
        "slope_mb_per_clip": round(slope, 4),
        "max_bank_slots": max(s["bank_slots"] for s in samples),
        "max_bank_kb": max(s["bank_kb"] for s in samples),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline hardware & streaming memory profiler for ARGUS.")
    parser.add_argument("--device", type=str, default="auto", help="Device for outer/joint checkpoints.")
    parser.add_argument("--cpu-threads", type=int, default=None, help="CPU threads for Stage 1 / CPU tests.")
    parser.add_argument("--memory-clips", type=int, default=240, help="Number of streaming clips for O(1) RAM check.")
    args = parser.parse_args()

    configure_cpu_threads(args.cpu_threads)
    gpu_dev = select_device(args.device)
    use_amp = device_type_of(gpu_dev) in ("cuda", "xpu")

    out_dir = Path("outputs/profiling")
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("Stage 1: Inner Baseline", Path("outputs/checkpoints/best.pt"), Path("outputs/checkpoints/eval_test.json"), "cpu", False),
        ("Stage 2: Outer Frozen", Path("outputs/checkpoints_outer/best.pt"), Path("outputs/checkpoints_outer/eval_test.json"), gpu_dev, use_amp),
        ("Stage 3: Joint E2E", Path("outputs/checkpoints_joint/best.pt"), Path("outputs/checkpoints_joint/eval_test.json"), gpu_dev, use_amp),
    ]
    abl_dir = Path("outputs/ablations")
    if abl_dir.is_dir():
        for d in sorted(abl_dir.iterdir()):
            if d.is_dir() and (d / "best.pt").is_file():
                targets.append((d.name, d / "best.pt", d / "eval_test.json", gpu_dev, use_amp))

    profiles: List[Dict[str, Any]] = []
    for label, ckpt, eval_json, dev, amp in targets:
        if not ckpt.is_file():
            continue
        print(f"[Profile] {label} on {dev} (AMP={amp})...")
        rec = benchmark_checkpoint(label, ckpt, eval_json, dev, amp)
        profiles.append(rec)
        print(f"  Params={rec['params_m']}M | Latency={rec['bench_latency_ms']}ms | FPS={rec['bench_fps']} | RSS={rec['process_rss_mb']}MB")

    (out_dir / "profile_summary.json").write_text(json.dumps(profiles, indent=2), encoding="utf-8")
    print(f"[OK] Saved {out_dir / 'profile_summary.json'}")

    stage3_ckpt = Path("outputs/checkpoints_joint/best.pt")
    if stage3_ckpt.is_file():
        print(f"[Memory Drift] Streaming {args.memory_clips} clips on {gpu_dev}...")
        mem_prof = profile_streaming_memory(stage3_ckpt, gpu_dev, use_amp, num_clips=args.memory_clips)
        (out_dir / "memory_profile.json").write_text(json.dumps(mem_prof, indent=2), encoding="utf-8")
        print(f"  Baseline={mem_prof['baseline_rss_mb']}MB -> Final={mem_prof['final_rss_mb']}MB (Slope={mem_prof['slope_mb_per_clip']} MB/clip, Bank={mem_prof['max_bank_kb']}KB)")


if __name__ == "__main__":
    main()

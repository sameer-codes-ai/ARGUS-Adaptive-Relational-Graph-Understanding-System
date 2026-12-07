"""Offline Resumable 6-Variant Controlled Ablation & Graph Runner for ARGUS."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
LOG_PATH = ROOT / "outputs" / "ablation_suite.log"

VARIANTS = [
    ("ablation_1_no_graph", "configs/ablations/ablation_1_no_graph.yaml"),
    ("ablation_2_no_edge_attrs", "configs/ablations/ablation_2_no_edge_attrs.yaml"),
    ("ablation_3_no_roi_features", "configs/ablations/ablation_3_no_roi_features.yaml"),
    ("ablation_4_no_pruning", "configs/ablations/ablation_4_no_pruning.yaml"),
    ("ablation_5_uniform_sampling", "configs/ablations/ablation_5_uniform_sampling.yaml"),
    ("ablation_6_no_causal_memory", "configs/ablations/ablation_6_no_causal_memory.yaml"),
]


def _read_completed_epoch(out_dir: Path) -> int:
    latest = out_dir / "latest.pt"
    if not latest.is_file():
        return 0
    try:
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        return int(ck.get("epoch", 0)) if isinstance(ck, dict) else 0
    except Exception:
        return 0


def _run_and_log(cmd: List[str], env: Dict[str, str], emit) -> int:
    emit("CMD: " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        clean = line.rstrip("\r\n")
        if clean:
            emit(clean)
    return proc.wait()


def _write_summary(summary_path: Path, results: Dict[str, Any], total_start: float) -> None:
    payload = {
        "phase": "Controlled Component Ablation Suite (100% Offline)",
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "total_duration_seconds": round(time.monotonic() - total_start, 2),
        "variants_completed": sum(1 for v in results.values() if v.get("status") == "SUCCESS"),
        "results": results,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all 6 ARGUS ablations + evals + figures offline.")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs per ablation variant.")
    parser.add_argument("--device", type=str, default="xpu", help="Compute device (xpu/cuda/cpu).")
    parser.add_argument("--with-ucf", action="store_true", help="Also run 290-video UCF-Crime eval after RLVD runs.")
    args = parser.parse_args()

    (ROOT / "outputs" / "ablations").mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["HF_HOME"] = r".\.cache\huggingface"
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    summary_path = ROOT / "outputs" / "ablations" / "ablation_summary.json"
    results: Dict[str, Any] = {}
    if summary_path.is_file():
        try:
            old = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(old.get("results"), dict):
                results = old["results"]
        except Exception:
            pass

    total_start = time.monotonic()
    with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as log_f:
        def emit(msg: str) -> None:
            print(msg, flush=True)
            log_f.write(msg + "\n")
            log_f.flush()

        emit(f"\n[{datetime.now().isoformat(timespec='seconds')}] === ARGUS OFFLINE 6-ABLATION SUITE STARTED (device={args.device}, epochs={args.epochs}) ===")

        # Pass 1: Train & Evaluate In-Domain RLVD + Update Graphs Incrementally
        for name, cfg_rel in VARIANTS:
            out_dir = ROOT / "outputs" / "ablations" / name
            out_dir.mkdir(parents=True, exist_ok=True)
            best_pt = out_dir / "best.pt"
            eval_json = out_dir / "eval_test.json"

            emit(f"\n{'=' * 72}")
            emit(f"[{datetime.now().isoformat(timespec='seconds')}] Variant: {name}")
            emit("=" * 72)

            v_start = time.monotonic()
            done_epochs = _read_completed_epoch(out_dir)

            if best_pt.is_file() and done_epochs >= args.epochs:
                emit(f"[SKIP TRAIN] {name} already completed {done_epochs}/{args.epochs} epochs.")
            else:
                train_cmd = [
                    PYTHON, "-u", "train.py",
                    "--config", cfg_rel,
                    "--device", args.device,
                    "--no-amp",
                    "--num-workers", "0",
                ]
                if done_epochs > 0 and (out_dir / "latest.pt").is_file():
                    rem = args.epochs - done_epochs
                    emit(f"[RESUME] Resuming {name} from epoch {done_epochs} (+{rem} remaining epochs)...")
                    train_cmd.extend(["--resume", str(out_dir / "latest.pt"), "--epochs", str(rem)])
                else:
                    train_cmd.extend(["--epochs", str(args.epochs)])

                rc = _run_and_log(train_cmd, env, emit)
                if rc != 0:
                    emit(f"[ERROR] Training failed for {name} (exit={rc}). Stopping.")
                    results[name] = {"status": "FAILED", "exit_code": rc}
                    _write_summary(summary_path, results, total_start)
                    return rc

            if not eval_json.is_file():
                eval_cmd = [
                    PYTHON, "-u", "evaluate.py",
                    "--checkpoint", str(best_pt),
                    "--manifest", "data/test_clean.csv",
                    "--device", args.device,
                    "--amp",
                    "--num-workers", "0",
                    "--output-json", str(eval_json),
                ]
                rc = _run_and_log(eval_cmd, env, emit)
                if rc != 0:
                    emit(f"[ERROR] Evaluation failed for {name} (exit={rc}). Stopping.")
                    results[name] = {"status": "EVAL_FAILED", "exit_code": rc}
                    _write_summary(summary_path, results, total_start)
                    return rc

            test_metrics = json.loads(eval_json.read_text(encoding="utf-8"))
            results[name] = {
                "status": "SUCCESS",
                "duration_seconds": round(time.monotonic() - v_start, 2),
                "best_checkpoint": str(best_pt.relative_to(ROOT)),
                "rlvd_test": test_metrics,
            }
            _write_summary(summary_path, results, total_start)

            # Refresh figures & profiling incrementally so plots always reflect completed runs
            _run_and_log([PYTHON, "-u", "scripts/generate_figures.py"], env, emit)

        # Refresh profiling across all checkpoints + final figures
        _run_and_log([PYTHON, "-u", "scripts/profile_argus.py", "--device", args.device], env, emit)
        _run_and_log([PYTHON, "-u", "scripts/generate_figures.py"], env, emit)

        # Pass 2 (optional): UCF-Crime zero-shot evaluation across all ablations
        if args.with_ucf:
            emit(f"\n[{datetime.now().isoformat(timespec='seconds')}] === PASS 2: ZERO-SHOT UCF-CRIME EVALUATION ACROSS ABLATIONS ===")
            for name, _ in VARIANTS:
                out_dir = ROOT / "outputs" / "ablations" / name
                ucf_json = out_dir / "eval_ucf_frame_level.json"
                if ucf_json.is_file():
                    emit(f"[SKIP UCF] {name} UCF metrics already present.")
                    continue
                ucf_cmd = [
                    PYTHON, "-u", "scripts/evaluate_ucf_frame_auc.py",
                    "--checkpoint", str(out_dir / "best.pt"),
                    "--device", args.device,
                    "--amp",
                    "--streaming",
                    "--output-json", str(ucf_json),
                ]
                rc = _run_and_log(ucf_cmd, env, emit)
                if rc == 0 and ucf_json.is_file():
                    results[name]["ucf_crime"] = json.loads(ucf_json.read_text(encoding="utf-8"))["metrics"]
                    _write_summary(summary_path, results, total_start)

        total_min = (time.monotonic() - total_start) / 60.0
        emit(f"\n[{datetime.now().isoformat(timespec='seconds')}] === ABLATION SUITE COMPLETED SUCCESSFULLY in {total_min:.1f} min ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

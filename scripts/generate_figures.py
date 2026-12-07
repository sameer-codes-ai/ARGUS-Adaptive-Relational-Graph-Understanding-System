"""Offline Publication Figure Generator for ARGUS (reads exclusively from measured outputs/)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIGURES_DIR = Path("figures")

VARIANT_LABELS = {
    "ablation_1_no_graph": "No Scene Graph / GAT",
    "ablation_2_no_edge_attrs": "No Edge Attributes",
    "ablation_3_no_roi_features": "No RoI Visual Crops",
    "ablation_4_no_pruning": "No Token Pruning (k=1.0)",
    "ablation_5_uniform_sampling": "Uniform Frame Sampling",
    "ablation_6_no_causal_memory": "No Causal Memory Bank",
}


def _set_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
    })


def generate_training_curves() -> Path | None:
    stages = [
        ("Stage 1: Inner Baseline", Path("outputs/checkpoints/training_history.json"), "#2563eb"),
        ("Stage 2: Outer Frozen", Path("outputs/checkpoints_outer/training_history.json"), "#059669"),
        ("Stage 3: Joint E2E", Path("outputs/checkpoints_joint/training_history.json"), "#dc2626"),
    ]
    loaded = []
    for label, p, color in stages:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if data:
                loaded.append((label, data, color))
    if not loaded:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=300)
    for label, rows, color in loaded:
        epochs = [r["epoch"] for r in rows]
        tr_loss = [r["train_loss"] for r in rows]
        val_loss = [r["val_metrics"].get("loss") for r in rows]
        val_f1 = [r["val_metrics"]["f1"] for r in rows]
        val_auc = [r["val_metrics"]["auc_roc"] for r in rows]

        axes[0].plot(epochs, tr_loss, linestyle="-", marker="o", markersize=3.5, color=color, label=f"{label} (Train)")
        if all(v is not None for v in val_loss):
            axes[0].plot(epochs, val_loss, linestyle="--", alpha=0.7, color=color, label=f"{label} (Val)")
        axes[1].plot(epochs, val_f1, marker="o", markersize=4, linewidth=2, color=color, label=label)
        axes[2].plot(epochs, val_auc, marker="s", markersize=4, linewidth=2, color=color, label=label)

    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=7.5, loc="upper right")

    axes[1].set_title("Validation F1-Score Trajectory")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1-Score")
    axes[1].set_ylim(0.50, 1.00)
    axes[1].legend(fontsize=8, loc="lower right")

    axes[2].set_title("Validation ROC-AUC Trajectory")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("ROC-AUC")
    axes[2].set_ylim(0.65, 1.00)
    axes[2].legend(fontsize=8, loc="lower right")

    fig.suptitle("ARGUS 3-Stage Curriculum Learning Curves (RLVD)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIGURES_DIR / "training_curves.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_cm(ax, cm: np.ndarray, title: str, cmap: str) -> None:
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm = cm / row_sums
    im = ax.imshow(norm, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    classes = ["Normal", "Anomaly / Violence"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes, fontsize=9.5)
    ax.set_yticklabels(classes, fontsize=9.5)
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("True Label", fontweight="bold")
    ax.set_title(title, pad=8)
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = norm[i, j] * 100.0
            color = "white" if norm[i, j] > 0.55 else "#111827"
            ax.text(j, i, f"{val:,}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=10, fontweight="bold")


def generate_confusion_matrices() -> Path | None:
    rlvd_p = Path("outputs/checkpoints_joint/eval_test.json")
    ucf_p = Path("outputs/checkpoints_joint/eval_ucf_frame_level.json")
    if not rlvd_p.is_file():
        return None

    rlvd = json.loads(rlvd_p.read_text(encoding="utf-8"))
    cm_rlvd = np.array([[rlvd["tn"], rlvd["fp"]], [rlvd["fn"], rlvd["tp"]]], dtype=np.int64)

    has_ucf = ucf_p.is_file()
    ncols = 2 if has_ucf else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4.8), dpi=300)
    if ncols == 1:
        axes = [axes]

    _plot_cm(
        axes[0],
        cm_rlvd,
        f"(a) In-Domain RLVD Test (N={rlvd['samples_evaluated']})\n"
        f"Acc: {rlvd['accuracy'] * 100:.2f}% | F1: {rlvd['f1']:.4f} | AUC: {rlvd['auc_roc']:.4f}",
        "Blues",
    )

    if has_ucf:
        ucf = json.loads(ucf_p.read_text(encoding="utf-8"))
        c = ucf["confusion_matrix_tau_050"]
        m = ucf["metrics"]
        cm_ucf = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=np.int64)
        _plot_cm(
            axes[1],
            cm_ucf,
            f"(b) Zero-Shot UCF-Crime (N={ucf['total_frames_evaluated']:,} frames)\n"
            f"Frame AUC: {m['frame_roc_auc']:.4f} | FAR@0.50: {m['false_alarm_rate_tau_050'] * 100:.1f}%",
            "Oranges",
        )

    fig.suptitle("Stage 3 Joint E2E ARGUS Confusion Matrices", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIGURES_DIR / "confusion_matrices.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_ucf_category_chart() -> Path | None:
    ucf_p = Path("outputs/checkpoints_joint/eval_ucf_frame_level.json")
    if not ucf_p.is_file():
        return None
    ucf = json.loads(ucf_p.read_text(encoding="utf-8"))
    cats = []
    for name, vals in ucf.get("per_category", {}).items():
        if "roc_auc" in vals:
            cats.append((name, float(vals["roc_auc"]), float(vals["pr_auc"])))
    if not cats:
        return None

    cats.sort(key=lambda t: t[1])
    names = [c[0] for c in cats]
    rocs = [c[1] for c in cats]
    prs = [c[2] for c in cats]
    y = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=300)
    h = 0.36
    b1 = ax.barh(y + h / 2, rocs, height=h, color="#2563eb", label="Frame ROC-AUC")
    b2 = ax.barh(y - h / 2, prs, height=h, color="#f59e0b", label="Frame PR-AUC")
    ax.axvline(0.50, color="#dc2626", linestyle="--", linewidth=1.2, label="Random Baseline (0.50)")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlim(0.0, 0.85)
    ax.set_xlabel("Score", fontweight="bold")
    ax.set_title(f"Zero-Shot UCF-Crime Per-Category Performance (Stage 3 Overall Frame AUC: {ucf['metrics']['frame_roc_auc']:.4f})")
    ax.legend(loc="lower right", fontsize=9)

    for bar in b1:
        w = bar.get_width()
        ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8)
    for bar in b2:
        w = bar.get_width()
        ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8)

    fig.tight_layout()
    out = FIGURES_DIR / "ucf_category_auc.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_memory_drift_plot() -> Path | None:
    p = Path("outputs/profiling/memory_profile.json")
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    samples = data.get("samples", [])
    if not samples:
        return None

    frames = [s["frames"] for s in samples]
    rss = [s["rss_mb"] for s in samples]
    bank_kb = [s["bank_kb"] for s in samples]

    fig, ax1 = plt.subplots(figsize=(8.8, 4.4), dpi=300)
    l1 = ax1.plot(frames, rss, marker="o", markersize=3.5, linewidth=2, color="#2563eb", label="Process RSS (MB)")
    ax1.set_xlabel("Cumulative Streaming Frames Processed", fontweight="bold")
    ax1.set_ylabel("Process RSS Memory (MB)", fontweight="bold", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.set_ylim(max(0.0, min(rss) - 60.0), max(rss) + 80.0)

    ax2 = ax1.twinx()
    l2 = ax2.plot(frames, bank_kb, linestyle="--", linewidth=2, color="#059669", label="FIFO Memory Bank (KB)")
    ax2.set_ylabel("FIFO Memory Bank Size (KB)", fontweight="bold", color="#059669")
    ax2.tick_params(axis="y", labelcolor="#059669")
    ax2.set_ylim(0.0, max(32.0, max(bank_kb) * 1.6))

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper left", fontsize=9)
    ax1.set_title(
        f"O(1) Streaming Memory Verification ({data['num_clips']} Clips / {data['total_frames']:,} Frames)\n"
        f"Slope: {data['slope_mb_per_clip']:+.4f} MB/clip | Throughput: {data['throughput_fps']:.1f} FPS"
    )
    fig.tight_layout()
    out = FIGURES_DIR / "memory_drift_profile.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_pareto_and_ablation_plots() -> List[Path]:
    saved: List[Path] = []
    rows: List[Dict[str, Any]] = []

    base_stages = [
        ("Stage 1: Inner", Path("outputs/checkpoints/eval_test.json"), Path("outputs/checkpoints/best.pt"), "#2563eb", "^"),
        ("Stage 2: Outer Frozen", Path("outputs/checkpoints_outer/eval_test.json"), Path("outputs/checkpoints_outer/best.pt"), "#059669", "s"),
        ("Stage 3: Joint E2E", Path("outputs/checkpoints_joint/eval_test.json"), Path("outputs/checkpoints_joint/best.pt"), "#dc2626", "*"),
    ]
    prof_map: Dict[str, Dict[str, Any]] = {}
    prof_p = Path("outputs/profiling/profile_summary.json")
    if prof_p.is_file():
        for rec in json.loads(prof_p.read_text(encoding="utf-8")):
            prof_map[rec["name"]] = rec

    for label, ej, ckpt, color, marker in base_stages:
        if ej.is_file():
            m = json.loads(ej.read_text(encoding="utf-8"))
            pr = prof_map.get(label.replace(": ", ": Inner Baseline" if "Inner" in label else (": Outer Frozen" if "Outer" in label else ": Joint E2E")), {})
            rows.append({
                "key": label, "label": label, "color": color, "marker": marker,
                "auc": m["auc_roc"], "f1": m["f1"], "acc": m["accuracy"],
                "fps": m["fps"], "params_m": pr.get("params_m"),
            })

    abl_dir = Path("outputs/ablations")
    abl_rows: List[Dict[str, Any]] = []
    if abl_dir.is_dir():
        for d in sorted(abl_dir.iterdir()):
            ej = d / "eval_test.json"
            if d.is_dir() and ej.is_file():
                m = json.loads(ej.read_text(encoding="utf-8"))
                pr = prof_map.get(d.name, {})
                nice = VARIANT_LABELS.get(d.name, d.name)
                rec = {
                    "key": d.name, "label": nice, "color": "#6b7280", "marker": "o",
                    "auc": m["auc_roc"], "f1": m["f1"], "acc": m["accuracy"],
                    "fps": m["fps"], "params_m": pr.get("params_m"),
                }
                rows.append(rec)
                abl_rows.append(rec)

    if len(rows) >= 2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
        for r in rows:
            sz = 220 if "*" in r["marker"] else 100
            ax1.scatter(r["fps"], r["auc"], s=sz, c=r["color"], marker=r["marker"], edgecolors="black", linewidths=0.8, zorder=4)
            ax1.annotate(r["label"], (r["fps"], r["auc"]), xytext=(6, 4), textcoords="offset points", fontsize=8)

            ax2.scatter(r["fps"], r["f1"], s=sz, c=r["color"], marker=r["marker"], edgecolors="black", linewidths=0.8, zorder=4)
            ax2.annotate(r["label"], (r["fps"], r["f1"]), xytext=(6, 4), textcoords="offset points", fontsize=8)

        ax1.set_title("(a) Throughput vs. Discrimination (ROC-AUC)")
        ax1.set_xlabel("Throughput (FPS)", fontweight="bold")
        ax1.set_ylabel("RLVD Test ROC-AUC", fontweight="bold")
        ax1.set_ylim(min(r["auc"] for r in rows) - 0.03, min(1.005, max(r["auc"] for r in rows) + 0.015))

        ax2.set_title("(b) Throughput vs. Decision Quality (F1-Score)")
        ax2.set_xlabel("Throughput (FPS)", fontweight="bold")
        ax2.set_ylabel("RLVD Test F1-Score", fontweight="bold")
        ax2.set_ylim(min(r["f1"] for r in rows) - 0.04, min(1.005, max(r["f1"] for r in rows) + 0.02))

        fig.suptitle("ARGUS Efficiency–Accuracy Pareto Analysis (Measured RLVD Test Set)", fontsize=13, fontweight="bold", y=1.02)
        fig.tight_layout()
        p_out = FIGURES_DIR / "pareto_analysis.png"
        fig.savefig(p_out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(p_out)

    if abl_rows:
        # Compare Stage 2 Frozen (baseline for ablations) & Stage 3 Joint E2E against all completed ablations
        comp_rows = []
        for r in rows:
            if r["key"] in ("Stage 2: Outer Frozen", "Stage 3: Joint E2E"):
                comp_rows.append(r)
        comp_rows.extend(abl_rows)

        labels = [r["label"] for r in comp_rows]
        f1s = [r["f1"] for r in comp_rows]
        aucs = [r["auc"] for r in comp_rows]
        accs = [r["acc"] for r in comp_rows]
        y = np.arange(len(labels))
        h = 0.25

        fig, ax = plt.subplots(figsize=(10.5, max(4.8, 0.72 * len(comp_rows) + 1.5)), dpi=300)
        ax.barh(y + h, accs, height=h, color="#0ea5e9", label="Accuracy")
        ax.barh(y, f1s, height=h, color="#10b981", label="F1-Score")
        ax.barh(y - h, aucs, height=h, color="#6366f1", label="ROC-AUC")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9.5, fontweight="medium")
        ax.invert_yaxis()
        ax.set_xlim(0.55, 1.04)
        ax.set_xlabel("RLVD Test Score", fontweight="bold")
        ax.set_title("Controlled Component Ablation Suite vs. Full ARGUS")
        ax.legend(loc="lower right", fontsize=9)

        for idx, r in enumerate(comp_rows):
            best_x = max(r["acc"], r["f1"], r["auc"])
            ax.text(best_x + 0.006, idx, f"F1={r['f1']:.3f} | {r['fps']:.1f} FPS", va="center", fontsize=8.2)

        fig.tight_layout()
        a_out = FIGURES_DIR / "ablation_comparison.png"
        fig.savefig(a_out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(a_out)

    return saved


def main() -> None:
    _set_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []
    for fn in (generate_training_curves, generate_confusion_matrices, generate_ucf_category_chart, generate_memory_drift_plot):
        res = fn()
        if res is not None:
            generated.append(res)
    generated.extend(generate_pareto_and_ablation_plots())

    for p in generated:
        print(f"[OK] Generated {p} ({p.stat().st_size:,} bytes)")
    if not generated:
        print("[!] No figures generated (missing source metrics).")


if __name__ == "__main__":
    main()

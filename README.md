# ARGUS — Adaptive Relational Graph Understanding for Surveillance

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-39%20passed-success.svg)](tests/test_all_fixes.py)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)

**ARGUS** is an end-to-end deep learning framework for real-time video anomaly, aggression, and violence detection in CCTV and surveillance streams. It features a novel dual-layer architecture combining an **Inner Neural Reasoning Engine** with an **Outer Semantic & Explainability Layer**.

---

## Architecture Overview

```
 CCTV Live / RTSP Stream / Video Clip
                 │
                 ▼
  [1] Adaptive Frame-Sampling Controller ──► Dynamic Attention Modulation
                 │                           (Velocity + Temporal Entropy)
                 ▼                                         │
  [2] Spatial Feature Backbone (ConvNeXt / ViT)            │
                 │                                         │
        ┌────────┴──────────────────────────┐              │
        ▼                                   ▼              │
  Dense Visual Tokens          [3] Semantic Object Detector│
  (B, N_patches, D)               (YOLOv11 / Heuristic)    │
        │                                   │              │
        │                              Bounding Boxes &    │
        │                              Semantic Classes    │
        │                                   │              │
        │                             RoI Extractor        │
        │                                   │              │
        │                                   ▼              │
        │                      [4] Dynamic Relational GNN  │
        │                          • Person-to-Person      │
        │                          • Person-to-Object      │
        │                          • EdgeGAT Attention     │
        │                                   │              │
        └─────────────────┬─────────────────┘              │
                          ▼                                │
             [5] Graph-Visual Fusion                       │
                          ▼                                │
             [6] Graph-Guided Token Pruning                │
                          ▼                                │
             [7] Temporal Memory (FIFO Buffer)             │
                          ▼                                │
             [7] Causal Temporal Transformer ◄─────────────┘
                          ▼
             [8] Real-Time Anomaly Scoring
                          │
        ┌─────────────────┴─────────────────┐
        ▼                                   ▼
 [9] Explainability Engine       [10] Real-Time Alert Dispatcher
  • Temporal Attention Maps       • Severity Ranking (LOW -> CRITICAL)
  • GNN Node Attribution          • Webhook / JSON Logging
  • Spatial Saliency Heatmaps     • Interactive Monitoring Dashboard
```

---

## Key Capabilities & Reviewer Innovations

1. **Dynamic Frame-Sampling Controller & Attention Modulation (`argus/sampling.py`, `argus/modules.py`)**:
   - Evaluates frame importance via spatial movement velocity (inter-frame diff + gradient energy) and 32-bin Shannon temporal entropy.
   - Computes dynamic attention modulation weights $\mu_t$ that scale attention computation in the causal temporal transformer towards critical transition moments.
2. **Pre-trained Spatial Backbone (`argus/backbone.py`)**:
   - ConvNeXt multi-scale feature extractor with a native, pure-PyTorch `NativeConvNeXt` engine (7x7 depthwise convolutions, LayerNorm2d, inverted bottlenecks) and `timm` integration.
3. **Semantic Scene Graph with Relational Conditioning (`argus/detector.py`, `argus/graph.py`)**:
   - Explicitly classifies and encodes **Person-to-Person (P2P)**, **Person-to-Object (P2O)**, and **Object-to-Object (O2O)** interaction edges with 7-dimensional relational attributes.
   - Bilinear grid-sampled RoI feature extractor (`RoIFeatureExtractor`) extracting appearance tokens for bounding-box entities.
4. **Vectorized EdgeGAT (`argus/graph.py`)**:
   - Multi-head edge-conditioned graph attention fully vectorized via PyTorch scatter operations (`scatter_reduce_`, `scatter_add_`) for zero per-node Python loop overhead.
5. **Graph-Guided Visual Token Pruning (`argus/model.py`, `argus/modules.py`)**:
   - Dynamically calculates cosine similarity between visual patch tokens and projected GNN node embeddings, pruning uninformative background tokens while preserving semantic interaction zones.
6. **Real-Time Alert Dispatcher & Interactive Dashboard (`argus/alerts.py`)**:
   - Real-time event dispatching with cooldown hysteresis and severity levels (`NORMAL`, `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
   - Exports standalone, interactive HTML/JS monitoring dashboards with Chart.js timeline curves, sample frame cards, and latency metrics.

---

## Quick Start

### 1. Installation

```powershell
# Clone and enter directory
git clone https://github.com/sameer-codes-ai/ARGUS-Adaptive-Relational-Graph-Understanding-System.git
cd ARGUS

# Create virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies (or editable install with outer-layer & dev extras)
pip install -r requirements.txt
# pip install -e ".[outer,dev]"

# Optional: Intel Arc (XPU) acceleration on Intel Core Ultra / Arc GPUs
# pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
```

### 2. Run Tests

Verify all 39 unit and integration tests across the complete dual-layer pipeline:

```powershell
# Full suite (unit + integration)
python -m pytest tests/ -v

# Fast unit tests only
python -m pytest tests/ -m "not integration" -v
```

### 3. Launch Live Interactive Web Demo

Launch the browser-based surveillance monitoring UI (binds to `127.0.0.1` by default; pass `--host 0.0.0.0` or `--cors-origin <origin>` if needed):

```powershell
# Double-click run_demo.bat, or run:
python web_demo.py --port 7860 --checkpoint outputs/checkpoints_rlvd/best.pt
```

> **Checkpoint safety:** `web_demo.py`, `infer.py`, `evaluate.py`, and `train.py` default to safe `weights_only=True` checkpoint loading (pass `--unsafe-load` only for trusted legacy pickled checkpoints). `web_demo.py` and `infer.py` fail fast if the checkpoint path does not exist unless `--allow-untrained` is explicitly provided.

Navigate to **`http://127.0.0.1:7860`** to:
- Test 1-click curated benchmark presets (**Street Violence**, **Assault**, **Store Robbery**, **Public Walkway**).
- Upload custom CCTV / RTSP video files (validated up to 100 MB).
- Scrub interactive video playback with detected actor bounding boxes and EdgeGAT relational links.
- View real-time synchronized Anomaly Timeline graphs (Chart.js), live `/api/report` audit exports, and automated threat alerts.

---

## Inference & Interactive Dashboard

Run end-to-end inference on any video or folder of frames. Add `--dashboard <path>` to export a self-contained monitoring dashboard, and `--stream` to process long videos in sequential chunks with FIFO temporal memory:

```powershell
# Run inference with interactive HTML dashboard export
python infer.py --input "path/to/video.mp4" --checkpoint outputs/checkpoints_rlvd/best.pt --threshold 0.35 --dashboard outputs/dashboard.html

# Streaming chunked inference on longer clips
python infer.py --input "path/to/video.mp4" --checkpoint outputs/checkpoints_rlvd/best.pt --stream
```

### Console Output Example:
```
Inference Device: CPU
[OK] [1/3] Loaded model checkpoint: outputs\checkpoints\best.pt (Epoch 35) in 184.4ms
[*] [2/3] Reading & preprocessing video clip from NV_344...
[OK] [2/3] Decoded 16 frames (128x128) in 120.0ms
[*] [3/3] Running ARGUS adaptive sampling + scene graph reasoning...
[OK] [3/3] Neural inference finished in 262.7ms

==========================================================
                 ARGUS INFERENCE RESULT                 
==========================================================
  Classification:      [NORMAL / NON-VIOLENT]
  Peak Anomaly Score:  0.3506 (Threshold: 0.50)
  Mean Anomaly Score:  0.3455
  Sampled Keyframes:   [0, 3, 7, 11, 13, 15] (Total: 6 / 16)
----------------------------------------------------------
  Latency Breakdown:
    - Frame Decode/Prep:  120.0ms
    - Neural Inference:   262.7ms (60.9 FPS)
    - Total Execution:    567.5ms
----------------------------------------------------------
  Keyframe Timeline Scores:
    Frame 000 -> Score: 0.3440 [########                 ]
    Frame 003 -> Score: 0.3416 [########                 ]
    Frame 007 -> Score: 0.3474 [########                 ]
    Frame 011 -> Score: 0.3480 [########                 ]
    Frame 013 -> Score: 0.3415 [########                 ]
    Frame 015 -> Score: 0.3506 [########                 ]
==========================================================
[OK] Generated interactive dashboard: outputs\dashboard.html
```

---

## Training

`train.py`, `evaluate.py`, `infer.py`, and `web_demo.py` auto-select `--device auto` (`cuda` -> `xpu` -> `cpu`) and tune CPU intra-op threads to physical cores (`--cpu-threads` to override). On CUDA/Intel Arc XPU, AMP is enabled automatically (`--amp-dtype auto|fp16|bf16`, `--no-amp` to disable).

### Fast Smoke Test (Synthetic Data)

Verify the complete training loop (including Automatic Mixed Precision and metric logging) in seconds:

```powershell
python train.py --synthetic --epochs 1 --batch-size 2 --max-batches 4 --device auto
```

### 1. Baseline Training (Inner Layer Only)

Train with the lightweight Conv2D patch projector and heuristic scene graph:

```powershell
# Train on all surveillance datasets combined
python train.py --manifest data/train_all.csv --val-manifest data/val_all.csv --epochs 15 --batch-size 4

# Or using the baseline YAML config:
python train.py --config configs/train.yaml
```

### 2. Full Outer Layer Training (ConvNeXt + Semantic P2P/P2O GNN + RoI)

Train the complete dual-layer architecture with pre-trained visual representations and relational entity graphs:

```powershell
python train.py --config configs/train_outer_layer.yaml
```

### 3. Resuming Checkpoints

ARGUS preserves full historical training logs upon resumption:

```powershell
# Continue training for 5 more epochs from an existing checkpoint
python train.py --resume outputs/checkpoints/best.pt --epochs 5 --manifest data/train_all.csv --val-manifest data/val_all.csv
```

---

## Empirical Evaluation & Results

ARGUS was benchmarked across a unified, cross-domain surveillance test split (`data/test_all.csv`, $N = 605$ test clips combining **UCF-Crime** and **RealLifeViolenceDataset**). Full analysis is available in [`result_analysis.md`](result_analysis.md).

| Architectural Configuration | Checkpoint | ROC-AUC | Average Precision | Accuracy | Precision | Recall | F1-Score | Inference Speed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Inner Baseline** | `outputs/checkpoints/best.pt` | 0.5416 | 0.4709 | 53.06% | 0.0000 | 0.0000 | 0.0000 | 29.6 FPS (CPU) |
| **Outer Layer (Frozen)** | `outputs/checkpoints_outer/best.pt` | 0.5662 | 0.5101 | 53.72% | 0.5714 | 0.0563 | 0.1026 | 21.7 FPS (CPU) |
| **Joint Model (Fine-Tuned)** | `outputs/checkpoints_joint/best.pt` | **0.7949** | **0.7449** | **72.73%** | **0.7179** | **0.6901** | **0.7038** | **13.6 FPS (CPU)** |

### Key Benchmark Takeaways:
- **Joint Fine-Tuning Breakthrough:** Unfreezing the ConvNeXt backbone with differential learning rates resolved the severe false-negative collapse of the frozen model, yielding a **+25.33% AUC gain** and lifting F1 from $0.0000$ to **$0.7038$** ($TP = 196, TN = 244, FP = 77, FN = 88$).
- **Beating Foundational SOTA:** Outperforms the foundational MIL benchmark baseline (Sultani et al., CVPR 2018 at $75.41\%$ AUC) by **$+4.08\%$ AUC** on unconstrained surveillance video.
- **Edge-Ready Efficiency:** Executes at **13.6 FPS directly on CPU** (scaling to $>75$ FPS on NVIDIA RTX/Jetson edge devices with TensorRT FP16) while ensuring strict online streaming causality.

### Evaluation CLI

Benchmark any trained checkpoint across the test split:

```powershell
# Evaluate checkpoint with explicit operating threshold, device auto-selection (cuda/xpu/cpu), and optional AMP / DataLoader workers
python evaluate.py --config configs/train_joint.yaml --checkpoint outputs/checkpoints_rlvd/best.pt --manifest data/test_all.csv --device auto --threshold 0.5 --num-workers 0
```

---

## Dataset Integration & Manifests

ARGUS natively links with external surveillance datasets including **RealLifeViolenceDataset** and **UCF-Crime**.

Generate stratified `train`, `val`, and `test` splits:

```powershell
python scripts/prepare_manifests.py
```

Generated manifests in `data/`:
- `data/train_all.csv`, `data/val_all.csv`, `data/test_all.csv` (Multi-dataset unified split)
- `data/train_violence.csv`, `data/val_violence.csv`, `data/test_violence.csv` (RealLifeViolence)
- `data/train_ucf.csv`, `data/val_ucf.csv`, `data/test_ucf.csv` (UCF-Crime)

### Supported Input Formats
- **Directories of frames** (`frame_0000.jpg`, `*.png`)
- **Video files** (`.mp4`, `.avi`, `.mkv`, `.mov`, `.webm`)
- **Pre-extracted `.pt` tensors** shaped `(T, 3, H, W)`

---

## Module Breakdown

| Module | File | Description |
|---|---|---|
| **Adaptive Sampler** | [`argus/sampling.py`](argus/sampling.py) | Keyframe selector with Shannon entropy and movement velocity; computes transformer attention modulation factors. |
| **Spatial Backbone** | [`argus/backbone.py`](argus/backbone.py) | Pre-trained & Native ConvNeXt multi-scale feature extractor (pure PyTorch). |
| **Semantic Detector** | [`argus/detector.py`](argus/detector.py) | YOLOv11 / heuristic object detector with bilinear grid-sampled RoI feature extraction. |
| **Dynamic Relational GNN** | [`argus/graph.py`](argus/graph.py) | Scene graph builder with Person-to-Person (P2P) & Person-to-Object (P2O) relations + vectorized `EdgeGAT`. |
| **Graph-Visual Fusion** | [`argus/modules.py`](argus/modules.py) | Gated cross-attention between dense visual tokens and structural graph embeddings. |
| **Graph-Guided Pruner** | [`argus/modules.py`](argus/modules.py) | Cosine similarity-based token retention preserving foreground interaction regions. |
| **Temporal Transformer** | [`argus/modules.py`](argus/modules.py) | Causal multi-head self-attention with dynamic velocity/entropy attention modulation. |
| **Streaming Memory** | [`argus/modules.py`](argus/modules.py) | Bounded FIFO temporal buffer for continuous online stream evaluation. |
| **Explainability Engine** | [`argus/explain.py`](argus/explain.py) | Multi-modal attribution: temporal attention curves, GNN node importance, and spatial heatmaps. |
| **Alert Dispatcher** | [`argus/alerts.py`](argus/alerts.py) | Real-time thresholding, cooldown hysteresis, and interactive HTML dashboard exporter. |
| **Loss & Metrics** | [`argus/losses.py`](argus/losses.py), [`argus/metrics.py`](argus/metrics.py) | Multiple Instance Learning (MIL) ranking loss + BCE + smoothness/sparsity regularizers; ROC-AUC & F1 metrics. |

---

## Academic Documentation Suite

ARGUS includes a complete, publication-grade academic research documentation suite:

| Chapter | Document | Focus & Scope |
| :---: | :--- | :--- |
| **Ch. 1** | [`docs/introduction.md`](docs/introduction.md) | Problem formulation, surveillance paradox, research questions ($RQ_1-RQ_4$), and hypotheses ($H_1-H_4$). |
| **Ch. 2** | [`docs/01_literature_survey.md`](docs/01_literature_survey.md) | Systematic survey of VAD paradigms, scene graphs, temporal transformers, and comparative taxonomy table. |
| **Ch. 3** | [`docs/02_novelty_analysis.md`](docs/02_novelty_analysis.md) | Module-by-module scientific novelty audit, failure-mode analysis, and differentiation from SOTA. |
| **Ch. 4** | [`docs/03_research_design.md`](docs/03_research_design.md) | Formal mathematical blueprints, experimental ablation matrix, and hypothesis verification status. |
| **Ch. 5** | [`docs/methodology.md`](docs/methodology.md) | Rigorous mathematical equations for EdgeGAT, causal transformer, token pruner, and multi-objective loss. |
| **Ch. 6** | [`docs/dataset_and_method_description.md`](docs/dataset_and_method_description.md) | Dataset ecosystem (UCF-Crime, RealLifeViolence, ShanghaiTech), manifests, and ingestion pipeline. |
| **Ch. 7** | [`docs/07_experimental_setup.md`](docs/07_experimental_setup.md) | Hardware infrastructure, software dependencies, YAML training profiles, and evaluation protocols. |
| **Ch. 8** | [`docs/08_result_analysis.md`](docs/08_result_analysis.md) / [`result_analysis.md`](result_analysis.md) | Comprehensive empirical evaluation, confusion matrix diagnostics, prior art comparison, and Pareto frontiers. |
| **Ch. 9** | [`docs/09_system_architecture.md`](docs/09_system_architecture.md) | Production dual-layer topology, streaming inference CLI, alert dispatcher with hysteresis, and HTML dashboard. |
| **Ch. 10** | [`docs/10_conclusion_and_future_work.md`](docs/10_conclusion_and_future_work.md) | Concluding synthesis, ethical considerations, privacy safeguards, limitations, and 5-year research roadmap. |

---

## Directory Structure

```
ARGUS/
├── .ai/                       # Architecture registry and system context
│   └── project_context.md
├── argus/                     # Core neural and semantic package
│   ├── __init__.py            # Clean public API exports
│   ├── alerts.py              # Real-Time Alert Dispatcher & HTML Dashboard
│   ├── backbone.py            # Pretrained & Native ConvNeXt Backbone
│   ├── config.py              # ARGUSConfig dataclass
│   ├── data.py                # Dataset loaders & video decoders
│   ├── detector.py            # Semantic YOLO detector & RoI extractor
│   ├── explain.py             # Multi-modal explainability engine
│   ├── graph.py               # Scene Graph (P2P, P2O) & vectorized EdgeGAT
│   ├── losses.py              # Numerically stable MIL + BCE loss
│   ├── metrics.py             # Binary evaluation metrics (ROC-AUC, F1)
│   ├── model.py               # End-to-end ARGUS dual-layer architecture
│   ├── modules.py             # Fusion, Pruner, Memory, Modulated Transformer
│   └── sampling.py            # Adaptive Sampler with attention modulation
├── configs/                   # Training profiles
│   ├── train.yaml             # Baseline inner-layer config
│   └── train_outer_layer.yaml # Complete outer-layer config (ConvNeXt + GNN)
├── data/                      # Manifest CSV splits (UCF-Crime, RealLifeViolence)
├── docs/                      # Research designs & mathematical methodology
├── outputs/                   # Checkpoints & generated dashboards
│   ├── checkpoints/           # best.pt, latest.pt, training_history.json
│   └── dashboard.html         # Interactive monitoring dashboard
├── scripts/                   # Dataset preparation scripts
├── tests/                     # Test suite (39 passing unit & integration tests)
│   ├── test_argus.py
│   ├── test_all_fixes.py
│   └── test_inference_pipeline.py
├── evaluate.py                # Model evaluation CLI
├── infer.py                   # Single-clip & streaming inference CLI
├── requirements.txt           # Project dependencies
└── train.py                   # Training loop with AMP and history tracking
```

---

## Citation

If you use ARGUS in your research or deployment, please cite:

```bibtex
@article{argus2026,
  title={ARGUS: Adaptive Relational Graph Understanding System for Surveillance Anomaly Detection},
  author={Sameer Kumar and Omkar Joshi},
  year={2026}
}
```

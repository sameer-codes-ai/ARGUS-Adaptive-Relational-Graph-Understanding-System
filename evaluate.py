import argparse
import json
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from argus import ARGUS
from argus.config import ARGUSConfig
from argus.data import VideoManifest, SyntheticSurveillance
from argus.device import (
    amp_context,
    configure_cpu_threads,
    device_display_name,
    device_type_of,
    select_device,
    supports_pin_memory,
    synchronize_device,
)
from argus.metrics import binary_metrics


def format_duration(seconds: float) -> str:
    """Format seconds into a human-readable duration string."""
    if seconds < 0:
        return "0s"
    if seconds < 60:
        return f"{seconds:.2f}s"
    mins, secs = divmod(int(seconds), 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h {mins:02d}m {secs:02d}s"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ARGUS Model Checkpoint.")
    parser.add_argument('--config', type=Path, default=None, help='Optional path to YAML config file.')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Path to model checkpoint (.pt).')
    parser.add_argument('--manifest', type=str, default=None, help='Path to evaluation manifest CSV.')
    parser.add_argument('--synthetic', action='store_true', help='Evaluate on synthetic data.')
    parser.add_argument('--batch-size', type=int, default=None, help='Batch size for evaluation.')
    parser.add_argument('--frames', type=int, default=None, help='Number of frames per clip.')
    parser.add_argument('--image-size', type=int, default=None, help='Spatial resolution. Auto-detected from checkpoint if not specified.')
    parser.add_argument('--threshold', type=float, default=0.5, help='Classification decision threshold.')
    parser.add_argument('--num-workers', type=int, default=0, help='Number of DataLoader workers (default: 0).')
    parser.add_argument('--device', type=str, default='auto', help="Compute device: 'auto', 'cuda', 'xpu', or 'cpu'.")
    parser.add_argument('--cpu-threads', type=int, default=None, help='Intra-op CPU thread count (default: physical core count).')
    parser.add_argument('--amp', action='store_true', help='Enable AMP autocast during CUDA/XPU evaluation.')
    parser.add_argument('--unsafe-load', action='store_true', help='Allow weights_only=False when loading legacy checkpoints.')
    parser.add_argument('--output-json', type=Path, default=None, help='Optional path to save metrics JSON.')
    parser.add_argument('--max-samples', type=int, default=None, help='Limit evaluation samples for fast testing.')
    return parser.parse_args()


def main():
    args = parse_args()

    yaml_cfg = {}
    if args.config and args.config.exists():
        import yaml
        with open(args.config, 'r', encoding='utf-8') as f:
            yaml_cfg = yaml.safe_load(f) or {}

    data_cfg = yaml_cfg.get('data', {})
    model_cfg = yaml_cfg.get('model', {})
    train_cfg = yaml_cfg.get('training', {})

    if args.manifest is None:
        args.manifest = data_cfg.get('test_manifest') or data_cfg.get('val_manifest')

    frames_per_clip = args.frames if args.frames is not None else data_cfg.get('frames', 16)
    batch_size = args.batch_size if args.batch_size is not None else train_cfg.get('batch_size', 4)

    if not args.synthetic and not args.manifest:
        raise ValueError("Either --synthetic, --manifest, or a --config containing test_manifest must be specified.")

    configure_cpu_threads(args.cpu_threads)
    device = select_device(args.device)
    print(f"Evaluation compute device: {device_display_name(device)}")

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    state = torch.load(args.checkpoint, map_location=device, weights_only=(not args.unsafe_load))

    saved_cfg = state.get('config', {}) if isinstance(state, dict) else {}
    if saved_cfg:
        config = ARGUSConfig.from_dict(saved_cfg)
    elif model_cfg:
        config = ARGUSConfig.from_dict(model_cfg)
    else:
        config = ARGUSConfig()

    if args.image_size is not None:
        config.image_size = args.image_size
    elif not saved_cfg and 'image_size' in data_cfg:
        config.image_size = data_cfg['image_size']

    model = ARGUS(config=config).to(device)
    state_dict = state['model'] if isinstance(state, dict) and 'model' in state else state
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint} (Epoch {state.get('epoch', '?') if isinstance(state, dict) else '?'})")

    if args.synthetic:
        dataset = SyntheticSurveillance(count=48, frames=frames_per_clip, size=config.image_size, seed=1337)
    else:
        dataset = VideoManifest(args.manifest, frames=frames_per_clip, image_size=config.image_size)

    total_samples_to_eval = min(len(dataset), args.max_samples) if args.max_samples is not None else len(dataset)
    if total_samples_to_eval <= 0:
        print("No samples to evaluate.")
        empty_metrics = {
            'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0,
            'auc_roc': 0.5, 'average_precision': 0.0,
            'fps': 0.0, 'latency_ms_per_clip': 0.0,
            'samples_evaluated': 0, 'total_time_s': 0.0,
            'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0,
            'threshold': args.threshold,
        }
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            with open(args.output_json, 'w', encoding='utf-8') as f:
                json.dump(empty_metrics, f, indent=2)
        return

    workers = max(0, int(args.num_workers))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=supports_pin_memory(device),
        persistent_workers=(workers > 0),
    )
    print(f"Evaluating {total_samples_to_eval} samples...\n")

    use_amp = bool(args.amp and device_type_of(device) in ('cuda', 'xpu'))

    # 1 warmup forward pass so lazy CUDA/XPU initialization does not skew latency measurements
    with torch.no_grad():
        warmup_clip = torch.zeros(1, frames_per_clip, 3, config.image_size, config.image_size, device=device)
        with amp_context(device, enabled=use_amp):
            _ = model(warmup_clip)
        synchronize_device(device)

    all_scores, all_labels = [], []
    total_time = 0.0
    total_frames = 0
    samples_processed = 0

    eval_start_time = time.perf_counter()
    pbar = tqdm(
        total=total_samples_to_eval,
        desc="Evaluating clips",
        unit="clip",
        dynamic_ncols=True,
        bar_format="{l_bar}{bar:25}{r_bar}"
    )

    with torch.no_grad():
        for frames, labels in loader:
            if args.max_samples is not None:
                remaining = args.max_samples - samples_processed
                if remaining <= 0:
                    break
                if frames.shape[0] > remaining:
                    frames = frames[:remaining]
                    labels = labels[:remaining]

            b, t = frames.shape[:2]
            frames = frames.to(device, non_blocking=True)

            synchronize_device(device)
            step_start = time.perf_counter()
            with amp_context(device, enabled=use_amp):
                out = model(frames)
            synchronize_device(device)
            step_elapsed = time.perf_counter() - step_start

            total_time += step_elapsed
            total_frames += b * t

            valid_mask = getattr(out, "valid_mask", None)
            if valid_mask is not None:
                mask = valid_mask.to(device=out.scores.device, dtype=torch.bool)
                has_valid = mask.any(dim=1)
                masked = out.scores.masked_fill(~mask, -1.0).max(dim=1).values
                clip_scores = torch.where(has_valid, masked, out.scores.max(dim=1).values).cpu()
            else:
                clip_scores = out.scores.max(dim=1).values.cpu()
            all_scores.append(clip_scores)
            all_labels.append(labels.cpu())

            samples_processed += b
            current_fps = (total_frames / max(total_time, 1e-6))
            pbar.set_postfix({
                'fps': f"{current_fps:.1f}",
                'ms/clip': f"{(total_time / max(samples_processed, 1))*1000:.1f}ms",
            })
            pbar.update(b)

            if args.max_samples is not None and samples_processed >= args.max_samples:
                break

    pbar.close()
    wall_clock_time = time.perf_counter() - eval_start_time

    scores_t = torch.cat(all_scores)
    labels_t = torch.cat(all_labels)

    metrics = binary_metrics(scores_t, labels_t, threshold=args.threshold)
    fps = total_frames / max(total_time, 1e-6)
    ms_per_clip = (total_time / max(samples_processed, 1)) * 1000.0

    metrics['fps'] = round(fps, 2)
    metrics['latency_ms_per_clip'] = round(ms_per_clip, 2)
    metrics['samples_evaluated'] = samples_processed
    metrics['total_time_s'] = round(wall_clock_time, 2)
    metrics['threshold'] = args.threshold

    pred_binary = (scores_t >= args.threshold).long()
    labels_long = labels_t.long()
    tp = ((pred_binary == 1) & (labels_long == 1)).sum().item()
    fp = ((pred_binary == 1) & (labels_long == 0)).sum().item()
    fn = ((pred_binary == 0) & (labels_long == 1)).sum().item()
    tn = ((pred_binary == 0) & (labels_long == 0)).sum().item()

    metrics['tp'] = tp
    metrics['fp'] = fp
    metrics['tn'] = tn
    metrics['fn'] = fn

    print("\n" + "=" * 55)
    print("              ARGUS EVALUATION RESULTS              ")
    print("=" * 55)
    print(f"  ROC-AUC:            {metrics['auc_roc']:.4f}")
    print(f"  Average Precision:  {metrics['average_precision']:.4f}")
    print(f"  Accuracy:           {metrics['accuracy'] * 100:.2f}%")
    print(f"  Precision:          {metrics['precision']:.4f}")
    print(f"  Recall:             {metrics['recall']:.4f}")
    print(f"  F1-Score:           {metrics['f1']:.4f}")
    print("-" * 55)
    print(f"  Confusion Matrix:   TP={tp:d} | FP={fp:d} | TN={tn:d} | FN={fn:d}")
    print(f"  Processing Speed:   {fps:.1f} FPS ({ms_per_clip:.1f} ms/clip)")
    print(f"  Total Time:         {format_duration(wall_clock_time)} ({samples_processed} clips)")
    print("=" * 55)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2)
        print(f"\n[OK] Saved metrics to {args.output_json}")


if __name__ == '__main__':
    main()

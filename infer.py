"""
Single-video / clip inference and explainability script for ARGUS.
Runs end-to-end anomaly & aggression detection on an input video or frame folder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Iterator, Tuple
import torch
import torch.nn.functional as F
import cv2
import numpy as np

from argus import ARGUS, AlertDispatcher, generate_dashboard_html
from argus.config import ARGUSConfig
from argus.data import find_frame_files, load_clip_from_path
from argus.device import (
    amp_context,
    configure_cpu_threads,
    device_display_name,
    device_type_of,
    select_device,
    synchronize_device,
)


def format_duration(seconds: float) -> str:
    """Format seconds into a human-readable duration string."""
    if seconds < 0:
        return "0s"
    if seconds < 1.0:
        return f"{seconds * 1000.0:.1f}ms"
    if seconds < 60:
        return f"{seconds:.2f}s"
    mins, secs = divmod(int(seconds), 60)
    return f"{mins}m {secs:02d}s"


def _iter_stream_chunks(
    input_path: Path,
    chunk_size: int,
    image_size: int
) -> Iterator[Tuple[torch.Tensor, int]]:
    """Yield sequential ``(T_chunk, C, H, W)`` float clips and starting frame offsets."""
    if input_path.is_file() and input_path.suffix.lower() == '.pt':
        clip = torch.load(input_path, map_location='cpu', weights_only=True)
        if isinstance(clip, dict):
            if not clip:
                raise ValueError(f"Empty tensor dictionary in file: {input_path}")
            clip = clip.get('frames', clip.get('clip', next(iter(clip.values()))))
        if not isinstance(clip, torch.Tensor):
            clip = torch.tensor(clip)
        if clip.ndim == 4 and clip.shape[-1] in (1, 3) and clip.shape[1] not in (1, 3):
            clip = clip.permute(0, 3, 1, 2)
        if clip.ndim != 4 or clip.shape[1] not in (1, 3):
            raise ValueError(f"Unexpected tensor shape {tuple(clip.shape)} in {input_path}")
        if clip.shape[1] == 1:
            clip = clip.repeat(1, 3, 1, 1)
        if not clip.is_floating_point():
            clip = clip.float() / 255.0
        else:
            clip = clip.float()
            if clip.numel() > 0 and clip.max() > 1.0:
                clip = clip / 255.0
        if clip.shape[-2] != image_size or clip.shape[-1] != image_size:
            clip = F.interpolate(clip, size=(image_size, image_size), mode='bilinear', align_corners=False)
        for start in range(0, clip.shape[0], chunk_size):
            yield clip[start:start + chunk_size], start
        return

    if input_path.is_dir():
        frame_files = find_frame_files(input_path)
        if not frame_files:
            raise ValueError(f"No image frames found in directory: {input_path}")
        buf = []
        offset = 0
        for idx, img_path in enumerate(frame_files):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            if img.shape[0] != image_size or img.shape[1] != image_size:
                interp = cv2.INTER_AREA if (img.shape[0] > image_size or img.shape[1] > image_size) else cv2.INTER_LINEAR
                img = cv2.resize(img, (image_size, image_size), interpolation=interp)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            buf.append(torch.from_numpy(rgb).permute(2, 0, 1))
            if len(buf) == chunk_size:
                yield torch.stack(buf).float() / 255.0, offset
                offset = idx + 1
                buf.clear()
        if buf:
            yield torch.stack(buf).float() / 255.0, offset
        return

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file: {input_path}")
    try:
        buf = []
        offset = 0
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[0] != image_size or frame.shape[1] != image_size:
                interp = cv2.INTER_AREA if (frame.shape[0] > image_size or frame.shape[1] > image_size) else cv2.INTER_LINEAR
                frame = cv2.resize(frame, (image_size, image_size), interpolation=interp)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            buf.append(torch.from_numpy(rgb).permute(2, 0, 1))
            frame_idx += 1
            if len(buf) == chunk_size:
                yield torch.stack(buf).float() / 255.0, offset
                offset = frame_idx
                buf.clear()
        if buf:
            yield torch.stack(buf).float() / 255.0, offset
        if frame_idx == 0:
            raise ValueError(f"No frames could be read from video file: {input_path}")
    finally:
        cap.release()


def _reset_model_memory(model: torch.nn.Module) -> None:
    if hasattr(model, 'reset_memory'):
        model.reset_memory()
    elif hasattr(model, 'memory') and hasattr(model.memory, 'reset'):
        model.memory.reset()


def parse_args():
    parser = argparse.ArgumentParser(description="Run ARGUS inference on a video or frame directory.")
    parser.add_argument('--input', type=str, required=True, help='Path to video file (.mp4/.avi) or frame folder.')
    parser.add_argument('--checkpoint', type=Path, default=Path('outputs/checkpoints_rlvd/best.pt'), help='Path to model checkpoint.')
    parser.add_argument('--frames', type=int, default=16, help='Number of input frames per clip/chunk.')
    parser.add_argument('--image-size', type=int, default=None, help='Spatial resolution. Auto-detected from checkpoint if not specified.')
    parser.add_argument('--threshold', type=float, default=0.5, help='Anomaly classification decision threshold.')
    parser.add_argument('--output-json', type=Path, default=None, help='Path to save inference result JSON.')
    parser.add_argument('--dashboard', type=Path, default=None, help='Optional path to export interactive HTML dashboard.')
    parser.add_argument('--stream', action='store_true', help='Process video sequentially in chunks while preserving FIFO temporal memory.')
    parser.add_argument('--device', type=str, default='auto', help="Compute device: 'auto', 'cuda', 'xpu', or 'cpu'.")
    parser.add_argument('--amp', action='store_true', help='Enable AMP autocast on CUDA/XPU.')
    parser.add_argument('--cpu-threads', type=int, default=None, help='Intra-op CPU thread count (default: physical core count).')
    parser.add_argument('--allow-untrained', action='store_true', help='Allow running with randomly initialized weights if checkpoint is missing.')
    parser.add_argument('--unsafe-load', action='store_true', help='Load checkpoint with weights_only=False (only for trusted files).')
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    configure_cpu_threads(args.cpu_threads)
    device = select_device(args.device)
    use_amp = bool(args.amp and device_type_of(device) in ('cuda', 'xpu'))
    print(f"Inference Device: {device_display_name(device)}")

    overall_start = time.perf_counter()

    # Step 1: Model loading
    t0 = time.perf_counter()
    if args.checkpoint.exists():
        state = torch.load(args.checkpoint, map_location=device, weights_only=not args.unsafe_load)
        if not isinstance(state, dict):
            raise ValueError(f"Expected checkpoint dict at {args.checkpoint}, got {type(state).__name__}")
        saved_cfg = state.get('config', {})
        config = ARGUSConfig.from_dict(saved_cfg) if saved_cfg else ARGUSConfig()
        if args.image_size is not None:
            config.image_size = args.image_size
        model = ARGUS(config=config).to(device)
        state_dict = state['model'] if 'model' in state else state
        model.load_state_dict(state_dict)
        load_time = time.perf_counter() - t0
        print(f"[OK] [1/3] Loaded model checkpoint: {args.checkpoint} (Epoch {state.get('epoch', '?')}) in {format_duration(load_time)}")
    else:
        if not args.allow_untrained:
            raise FileNotFoundError(
                f"Checkpoint not found: {args.checkpoint}. Pass --allow-untrained to run with initialized weights."
            )
        print(f"Notice: Checkpoint {args.checkpoint} not found (--allow-untrained set). Running with random initialized weights.")
        config = ARGUSConfig(image_size=args.image_size or 96)
        model = ARGUS(config=config).to(device)
        load_time = time.perf_counter() - t0

    model.eval()
    _reset_model_memory(model)

    scores_seq: list[float] = []
    sampled_indices: list[int] = []
    boxes_per_frame: list = []
    total_frames_processed = 0

    if args.stream:
        # Sequential streaming chunked inference preserving FIFO memory
        print(f"[*] [2/3] Streaming video chunks (chunk={args.frames}, {config.image_size}x{config.image_size}) from {input_path.name}...")
        decode_time = 0.0
        infer_time = 0.0
        chunk_iter = _iter_stream_chunks(input_path, chunk_size=max(1, args.frames), image_size=config.image_size)
        while True:
            t_dec0 = time.perf_counter()
            try:
                chunk, offset = next(chunk_iter)
            except StopIteration:
                break
            chunk_batch = chunk.unsqueeze(0).to(device)
            decode_time += time.perf_counter() - t_dec0

            synchronize_device(device)
            t_inf0 = time.perf_counter()
            with torch.no_grad(), amp_context(device, enabled=use_amp):
                out = model(chunk_batch, stream=True)
            synchronize_device(device)
            infer_time += time.perf_counter() - t_inf0

            total_frames_processed += int(chunk.shape[0])
            chunk_scores = out.scores[0].detach().float().cpu().numpy().tolist()
            chunk_sampled = (
                out.sampled_indices[0].cpu().tolist()
                if isinstance(out.sampled_indices[0], torch.Tensor)
                else list(out.sampled_indices[0])
            )
            scores_seq.extend(float(s) for s in chunk_scores)
            sampled_indices.extend(int(offset + idx) for idx in chunk_sampled)
            if out.boxes and len(out.boxes) > 0:
                boxes_per_frame.extend(out.boxes[0])

        print(f"[OK] [2/3] Stream decoded {total_frames_processed} frames in {format_duration(decode_time)}")
        print(f"[OK] [3/3] Streaming neural inference finished in {format_duration(infer_time)}")
    else:
        # Step 2: Video reading & decoding (single clip)
        t1 = time.perf_counter()
        print(f"[*] [2/3] Reading & preprocessing video clip from {input_path.name}...")
        clip = load_clip_from_path(input_path, target_frames=args.frames, image_size=config.image_size)
        clip_batch = clip.unsqueeze(0).to(device)  # (1, T, C, H, W)
        decode_time = time.perf_counter() - t1
        total_frames_processed = int(clip.shape[0])
        print(f"[OK] [2/3] Decoded {total_frames_processed} frames ({config.image_size}x{config.image_size}) in {format_duration(decode_time)}")

        # Step 3: Neural reasoning & graph inference
        print(f"[*] [3/3] Running ARGUS adaptive sampling + scene graph reasoning...")
        synchronize_device(device)
        t2 = time.perf_counter()
        with torch.no_grad(), amp_context(device, enabled=use_amp):
            out = model(clip_batch, stream=False)
        synchronize_device(device)
        infer_time = time.perf_counter() - t2
        print(f"[OK] [3/3] Neural inference finished in {format_duration(infer_time)}")

        scores_seq = [float(s) for s in out.scores[0].detach().float().cpu().numpy().tolist()]
        sampled_indices = (
            out.sampled_indices[0].cpu().tolist()
            if isinstance(out.sampled_indices[0], torch.Tensor)
            else list(out.sampled_indices[0])
        )
        boxes_per_frame = out.boxes[0] if out.boxes else []

    total_pipeline_time = time.perf_counter() - overall_start

    max_score = float(np.max(scores_seq))
    mean_score = float(np.mean(scores_seq))
    is_anomaly = bool(max_score >= args.threshold)

    print("\n" + "=" * 58)
    print("                 ARGUS INFERENCE RESULT                 ")
    print("=" * 58)
    status_str = "ANOMALOUS / AGGRESSIVE" if is_anomaly else "NORMAL / NON-VIOLENT"
    print(f"  Classification:      [{status_str}]")
    print(f"  Peak Anomaly Score:  {max_score:.4f} (Threshold: {args.threshold:.2f})")
    print(f"  Mean Anomaly Score:  {mean_score:.4f}")
    print(f"  Sampled Keyframes:   {sampled_indices} (Total: {len(sampled_indices)} / {total_frames_processed})")
    print("-" * 58)
    print("  Latency Breakdown:")
    print(f"    - Frame Decode/Prep:  {format_duration(decode_time)}")
    print(f"    - Neural Inference:   {format_duration(infer_time)} ({total_frames_processed / max(infer_time, 1e-6):.1f} FPS)")
    print(f"    - Total Execution:    {format_duration(total_pipeline_time)}")
    print("-" * 58)
    print("  Keyframe Timeline Scores:")
    for kf, sc in zip(sampled_indices, scores_seq):
        bar = "#" * int(sc * 25)
        print(f"    Frame {kf:03d} -> Score: {sc:.4f} [{bar:<25}]")
    print("=" * 58)

    result = {
        'input_path': str(input_path.resolve()),
        'is_anomaly': is_anomaly,
        'threshold': args.threshold,
        'peak_anomaly_score': max_score,
        'mean_anomaly_score': mean_score,
        'timeline_scores': scores_seq,
        'sampled_keyframes': sampled_indices,
        'timings': {
            'decode_s': decode_time,
            'inference_s': infer_time,
            'total_s': total_pipeline_time,
        }
    }

    dispatcher = AlertDispatcher(threshold=args.threshold)
    event = dispatcher.dispatch(
        video_source=str(input_path),
        timeline_scores=scores_seq,
        keyframe_indices=sampled_indices,
        boxes_per_frame=boxes_per_frame or None,
    )

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
        print(f"\n[OK] Saved inference results to {args.output_json}")

    if args.dashboard and event:
        fps_rate = float(total_frames_processed / max(infer_time, 1e-6))
        lat_ms = float((infer_time / max(total_frames_processed, 1)) * 1000.0)
        generate_dashboard_html(event, args.dashboard, fps=fps_rate, latency_ms=lat_ms)
        print(f"[OK] Generated interactive dashboard: {args.dashboard}")


if __name__ == '__main__':
    main()



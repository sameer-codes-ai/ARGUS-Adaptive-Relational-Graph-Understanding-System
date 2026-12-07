"""
ARGUS Live Interactive Surveillance Intelligence Platform & Web UI.

Features:
  - High-performance multi-threaded server (ThreadingHTTPServer)
  - Resilient native multipart/form-data video uploader (handles large MP4/AVI/MOV)
  - Pre-cached instant benchmark presets (Violence, Assault, Robbery, Normal Walkway)
  - Cinematic 16:9 surveillance player with HUD overlay, bounding boxes & P2P interaction graphs
  - Synchronized real-time Chart.js anomaly timeline with click-to-seek scrubbing
  - Forensic keyframe filmstrip with jump-to-frame navigation
  - Side-by-side / toggleable native HTML5 video player and AI Vision overlay
  - Full research paper drawer and one-click report generator
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import mimetypes
from pathlib import Path
import re
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import cv2
import numpy as np
import torch

from argus import ARGUS, AlertDispatcher, AlertEvent
from argus.alerts import render_dashboard_html
from argus.config import ARGUSConfig
from argus.data import load_clip_from_path, find_frame_files
from argus.device import configure_cpu_threads, device_display_name, select_device, synchronize_device

CLIENT_DISCONNECT_ERRORS = (
    ConnectionResetError,
    ConnectionAbortedError,
    BrokenPipeError,
    ConnectionError,
)

BASE_DIR = Path(__file__).resolve().parent
ALLOWED_STATIC_ROOTS = {
    "demo_samples": (BASE_DIR / "demo_samples").resolve(),
    "outputs": (BASE_DIR / "outputs").resolve(),
    "docs": (BASE_DIR / "docs").resolve(),
}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
MAX_JSON_BYTES = 64 * 1024            # 64 KB
MAX_SAVED_UPLOADS = 20
ALLOWED_UPLOAD_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm"}
DEFAULT_FRAMES = 24

# Global Model & State
GLOBAL_MODEL: Optional[ARGUS] = None
GLOBAL_CONFIG: Optional[ARGUSConfig] = None
DEVICE = select_device('auto')
MODEL_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()
GLOBAL_UNTRAINED: bool = False
GLOBAL_MODEL_LABEL: str = "Trained Checkpoint"
CORS_ORIGIN: str = ""
LAST_ANALYSIS: Optional[dict] = None

# In-memory cache for presets to achieve sub-millisecond instant switching
PRESET_CACHE: Dict[str, dict] = {}

PRESET_DATASETS = [
    {
        "id": "violence_691",
        "title": "CAM-01 • Street Altercation & Physical Confrontation",
        "category": "Violent Incident",
        "dataset": "RealLifeViolence V_691",
        "expected": "CRITICAL INCIDENT (96.8%)",
        "badge_color": "#f43f5e",
        "badge_bg": "rgba(244, 63, 94, 0.12)",
        "description": "High-velocity physical altercation with multiple persons converging and anomalous kinetic strikes.",
        "path": "demo_samples/sample_violence_V691.mp4",
    },
    {
        "id": "violence_308",
        "title": "CAM-02 • Corridor Dispute & Close-Quarter Altercation",
        "category": "Violent Conflict",
        "dataset": "RealLifeViolence V_308",
        "expected": "CRITICAL INCIDENT (96.6%)",
        "badge_color": "#f43f5e",
        "badge_bg": "rgba(244, 63, 94, 0.12)",
        "description": "Escalating physical altercation between individuals in tight public corridor.",
        "path": "demo_samples/sample_violence_V308.mp4",
    },
    {
        "id": "robbery_087",
        "title": "CAM-03 • Commercial Facility Retail Incident",
        "category": "Property Incident",
        "dataset": "UCF-Crime Robbery087",
        "expected": "ELEVATED CONFLICT (68.8%)",
        "badge_color": "#f59e0b",
        "badge_bg": "rgba(245, 158, 11, 0.12)",
        "description": "Rapid suspicious spatial convergence and forced item extraction in commercial environment.",
        "path": "demo_samples/sample_robbery_087.mp4",
    },
    {
        "id": "normal_344",
        "title": "CAM-04 • Pedestrian Thoroughfare & Sidewalk",
        "category": "Nominal Surveillance",
        "dataset": "RealLifeViolence NV_344",
        "expected": "NOMINAL SURVEILLANCE (0.7%)",
        "badge_color": "#10b981",
        "badge_bg": "rgba(16, 185, 129, 0.12)",
        "description": "Pedestrians walking normally along public sidewalk with safe physical distance.",
        "path": "demo_samples/sample_normal_NV344.mp4",
    },
    {
        "id": "normal_950",
        "title": "CAM-05 • Public Plaza & Open Ambient Space",
        "category": "Nominal Surveillance",
        "dataset": "RealLifeViolence NV_950",
        "expected": "NOMINAL SURVEILLANCE (0.5%)",
        "badge_color": "#10b981",
        "badge_bg": "rgba(16, 185, 129, 0.12)",
        "description": "Ambient public space with stationary and normal-paced pedestrians.",
        "path": "demo_samples/sample_normal_NV950.mp4",
    }
]


def _resolve_checkpoint_path(checkpoint_path: Path) -> Path:
    p = Path(checkpoint_path)
    if p.exists() or p.is_absolute():
        return p
    candidate = BASE_DIR / p
    return candidate if candidate.exists() else p


def load_model(checkpoint_path: Path, allow_untrained: bool = False, unsafe_load: bool = False):
    global GLOBAL_MODEL, GLOBAL_CONFIG, GLOBAL_UNTRAINED, GLOBAL_MODEL_LABEL
    checkpoint_path = _resolve_checkpoint_path(checkpoint_path)
    print(f"[*] Initializing ARGUS neural engine on {DEVICE.upper()} from {checkpoint_path}...")
    if not checkpoint_path.exists():
        if not allow_untrained:
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}. Pass --allow-untrained to run with initialized weights."
            )
        print(f"[!] Warning: Checkpoint {checkpoint_path} not found (--allow-untrained set). Running Untrained (Random Weights).")
        GLOBAL_CONFIG = ARGUSConfig()
        GLOBAL_MODEL = ARGUS(config=GLOBAL_CONFIG).to(DEVICE)
        GLOBAL_UNTRAINED = True
        GLOBAL_MODEL_LABEL = "Untrained (Random Weights)"
    else:
        state = torch.load(checkpoint_path, map_location=DEVICE, weights_only=not unsafe_load)
        if not isinstance(state, dict):
            raise ValueError(f"Expected checkpoint dict at {checkpoint_path}, got {type(state).__name__}")
        saved_cfg = state.get('config', {})
        GLOBAL_CONFIG = ARGUSConfig.from_dict(saved_cfg) if saved_cfg else ARGUSConfig()
        GLOBAL_MODEL = ARGUS(config=GLOBAL_CONFIG).to(DEVICE)
        state_dict = state['model'] if 'model' in state else state
        GLOBAL_MODEL.load_state_dict(state_dict)
        epoch = state.get('epoch', '?')
        GLOBAL_UNTRAINED = False
        GLOBAL_MODEL_LABEL = f"Trained ({checkpoint_path.name}, Epoch {epoch})"
        print(f"[OK] Model weights loaded successfully (Trained Epoch {epoch})")

    GLOBAL_MODEL.eval()


def parse_multipart_data(body: bytes, boundary: bytes) -> Dict:
    """Robust zero-dependency multipart/form-data parser for binary video files."""
    parts = body.split(b'--' + boundary)
    form_data = {}
    for part in parts:
        if not part or part.strip() in (b'--', b''):
            continue
        if b'\r\n\r\n' not in part:
            continue
        head_raw, payload = part.split(b'\r\n\r\n', 1)
        if payload.endswith(b'\r\n'):
            payload = payload[:-2]

        headers_text = head_raw.decode('latin-1', errors='replace')
        name_match = re.search(r'name="([^"]+)"', headers_text)
        if not name_match:
            continue
        field_name = name_match.group(1)

        filename_match = re.search(r'filename="([^"]+)"', headers_text)
        if filename_match:
            form_data[field_name] = {
                'filename': filename_match.group(1),
                'content': payload
            }
        else:
            form_data[field_name] = payload.decode('utf-8', errors='replace')
    return form_data


def annotate_frame(
    frame_bgr: np.ndarray,
    boxes: Optional[torch.Tensor],
    score: float,
    threshold: float,
    frame_idx: int,
    total_frames: int,
    orig_idx: int,
    semantic_types: Optional[List[int]] = None,
    dist_threshold: float = 0.6,
) -> Tuple[np.ndarray, int, int]:
    """
    Renders clean, high-definition surveillance OSD, actor bounding brackets, and relational scene graph edges.
    Returns ``(annotated_bgr, num_entities, num_edges)``.
    """
    h, w = frame_bgr.shape[:2]
    annotated = frame_bgr.copy()

    is_anomaly = score >= threshold
    if not is_anomaly:
        theme_bgr = (129, 185, 16)      # Emerald Green #10b981 in BGR
        status_text = "NOMINAL SURVEILLANCE ACTIVITY"
    elif score >= 0.90:
        theme_bgr = (94, 63, 244)       # Crimson Red #f43f5e in BGR
        status_text = "CRITICAL ALERT: KINETIC ALTERCATION"
    elif score >= 0.80:
        theme_bgr = (94, 63, 244)
        status_text = "HIGH RISK: KINETIC ALTERCATION"
    elif score >= 0.65:
        theme_bgr = (11, 158, 245)      # Warm Amber #f59e0b in BGR
        status_text = "MEDIUM RISK: SPATIAL CONVERGENCE"
    else:
        theme_bgr = (233, 165, 14)      # Sky Blue #0ea5e9 in BGR
        status_text = "LOW RISK: UNUSUAL MOTION DETECTED"

    # Extract & scale entity bounding boxes
    box_coords = []
    num_entities = 0
    num_edges = 0
    if boxes is not None and len(boxes) > 0:
        boxes_np = boxes.detach().cpu().numpy() if isinstance(boxes, torch.Tensor) else np.asarray(boxes)
        num_entities = int(len(boxes_np))
        norm_centers = []
        for i in range(len(boxes_np)):
            b = boxes_np[i]
            nx = float((b[0] + b[2]) * 0.5)
            ny = float((b[1] + b[3]) * 0.5)
            norm_centers.append((nx, ny))
            if i < 8:
                x1 = int(np.clip(b[0] * w, 0, w - 1))
                y1 = int(np.clip(b[1] * h, 0, h - 1))
                x2 = int(np.clip(b[2] * w, 0, w - 1))
                y2 = int(np.clip(b[3] * h, 0, h - 1))
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                box_coords.append((x1, y1, x2, y2, cx, cy))

        # Count real undirected relational edges across all detected entities
        for i in range(num_entities):
            for j in range(i + 1, num_entities):
                ndist = float(np.hypot(norm_centers[i][0] - norm_centers[j][0], norm_centers[i][1] - norm_centers[j][1]))
                if ndist <= dist_threshold:
                    num_edges += 1
                    if i < len(box_coords) and j < len(box_coords):
                        cx_i, cy_i = box_coords[i][4], box_coords[i][5]
                        cx_j, cy_j = box_coords[j][4], box_coords[j][5]
                        edge_color = theme_bgr if is_anomaly else (120, 130, 145)
                        thickness = 2 if is_anomaly else 1
                        cv2.line(annotated, (cx_i, cy_i), (cx_j, cy_j), edge_color, thickness, cv2.LINE_AA)
                        mx, my = (cx_i + cx_j) // 2, (cy_i + cy_j) // 2
                        tag = "REL" if is_anomaly else "PROX"
                        cv2.putText(annotated, tag, (mx - 10, my - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, edge_color, 1, cv2.LINE_AA)

        sem_names = {0: "PERSON", 1: "VEHICLE", 2: "OBJECT"}
        # Draw Bounding Boxes with Actor/Entity Labels
        for idx, (x1, y1, x2, y2, cx, cy) in enumerate(box_coords):
            if semantic_types is not None and idx < len(semantic_types):
                base_lbl = sem_names.get(int(semantic_types[idx]), "ENTITY")
            else:
                base_lbl = "ENTITY"
            label = f"{base_lbl} {idx + 1:02d}"
            box_col = theme_bgr if is_anomaly else (180, 170, 140)

            # Minimalist corner brackets for professional CCTV look
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_col, 1)
            tick = min(12, max(4, (x2 - x1) // 4))
            cv2.line(annotated, (x1, y1), (x1 + tick, y1), box_col, 2)
            cv2.line(annotated, (x1, y1), (x1, y1 + tick), box_col, 2)
            cv2.line(annotated, (x2, y1), (x2 - tick, y1), box_col, 2)
            cv2.line(annotated, (x2, y1), (x2, y1 + tick), box_col, 2)
            cv2.line(annotated, (x1, y2), (x1 + tick, y2), box_col, 2)
            cv2.line(annotated, (x1, y2), (x1, y2 - tick), box_col, 2)
            cv2.line(annotated, (x2, y2), (x2 - tick, y2), box_col, 2)
            cv2.line(annotated, (x2, y2), (x2, y2 - tick), box_col, 2)

            # Dark translucent label pill
            cv2.rectangle(annotated, (x1, max(0, y1 - 18)), (x1 + 78, max(0, y1)), (10, 14, 20), -1)
            cv2.putText(annotated, label, (x1 + 4, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (220, 230, 240), 1, cv2.LINE_AA)

    # ── Top Surveillance OSD Bar ──────────────────────────────────────────
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, 42), (10, 14, 22), -1)
    cv2.addWeighted(overlay, 0.85, annotated, 0.15, 0, annotated)
    cv2.line(annotated, (0, 42), (w, 42), (35, 45, 60), 1)

    # System Status & Frame Index
    cv2.putText(annotated, "CAM-01 [LIVE]  RTSP 1080P  H.264", (14, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 195, 215), 1, cv2.LINE_AA)
    frame_meta = f"ARGUS EDGE-V2  |  SMPL {frame_idx + 1:02d}/{total_frames:02d}  |  KF #{orig_idx:03d}"
    cv2.putText(annotated, frame_meta, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (120, 135, 155), 1, cv2.LINE_AA)

    # Threat Banner on Top-Right
    score_pct = f"ANOMALY: {score * 100:.1f}%"
    cv2.putText(annotated, score_pct, (w - 220, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(annotated, status_text, (w - 220, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.32, theme_bgr, 1, cv2.LINE_AA)

    # Bottom Progress Anomaly Line
    bar_w = int(w * min(score, 1.0))
    cv2.rectangle(annotated, (0, h - 3), (bar_w, h), theme_bgr, -1)

    return annotated, num_entities, num_edges


def compute_severity(peak_score: float, threshold: float = 0.35) -> str:
    """Classifies anomaly severity level unified with AlertDispatcher."""
    return AlertDispatcher(threshold=threshold).compute_severity(float(peak_score)).value


def _set_cors_headers(handler: BaseHTTPRequestHandler) -> None:
    if CORS_ORIGIN:
        handler.send_header('Access-Control-Allow-Origin', CORS_ORIGIN)
        handler.send_header('Vary', 'Origin')
        handler.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        handler.send_header('Access-Control-Allow-Headers', 'Content-Type')


def serve_file_ranged(handler: BaseHTTPRequestHandler, file_path: Path):
    """Handles HTTP 206 Partial Content range requests for smooth HTML5 video scrubbing."""
    if not file_path.exists() or not file_path.is_file():
        try:
            handler.send_error(HTTPStatus.NOT_FOUND, "File not found")
        except CLIENT_DISCONNECT_ERRORS:
            pass
        return

    try:
        file_size = file_path.stat().st_size
        mime, _ = mimetypes.guess_type(str(file_path))
        content_type = mime or 'application/octet-stream'

        range_header = handler.headers.get('Range')
        if range_header and range_header.startswith('bytes='):
            try:
                range_val = range_header[6:].strip()
                parts = range_val.split('-')
                start = int(parts[0]) if parts[0] else 0
                end = int(parts[1]) if parts[1] else file_size - 1

                if start >= file_size or start > end:
                    handler.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    handler.send_header('Content-Range', f'bytes */{file_size}')
                    handler.end_headers()
                    return

                start = max(0, min(start, file_size - 1))
                end = max(start, min(end, file_size - 1))
                length = end - start + 1

                handler.send_response(HTTPStatus.PARTIAL_CONTENT)
                handler.send_header('Content-Type', content_type)
                handler.send_header('Content-Range', f'bytes {start}-{end}/{file_size}')
                handler.send_header('Content-Length', str(length))
                handler.send_header('Accept-Ranges', 'bytes')
                _set_cors_headers(handler)
                handler.end_headers()

                with open(file_path, 'rb') as f:
                    f.seek(start)
                    remaining = length
                    chunk_sz = 64 * 1024
                    while remaining > 0:
                        read_len = min(remaining, chunk_sz)
                        data = f.read(read_len)
                        if not data:
                            break
                        handler.wfile.write(data)
                        remaining -= len(data)
                return
            except CLIENT_DISCONNECT_ERRORS:
                # Normal client abort/disconnect during video scrub or navigation
                return
            except Exception:
                # If an error occurred during range processing, exit cleanly
                return

        # Full content fallback (200 OK)
        handler.send_response(HTTPStatus.OK)
        handler.send_header('Content-Type', content_type)
        handler.send_header('Content-Length', str(file_size))
        handler.send_header('Accept-Ranges', 'bytes')
        _set_cors_headers(handler)
        handler.end_headers()
        with open(file_path, 'rb') as f:
            while True:
                chunk = f.read(64 * 1024)
                if not chunk:
                    break
                handler.wfile.write(chunk)
    except CLIENT_DISCONNECT_ERRORS:
        # Client closed socket during transmission
        pass
    except Exception:
        pass


def _prepare_frame_pair(
    frame_bgr: np.ndarray,
    image_size: int,
    disp_w: int,
    disp_h: int,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Convert one BGR frame into (model RGB tensor [C,H,W], display BGR image)."""
    h, w = frame_bgr.shape[:2]
    if h != image_size or w != image_size:
        interp = cv2.INTER_AREA if (h > image_size or w > image_size) else cv2.INTER_LINEAR
        small = cv2.resize(frame_bgr, (image_size, image_size), interpolation=interp)
    else:
        small = frame_bgr
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

    if h != disp_h or w != disp_w:
        interp_d = cv2.INTER_AREA if (h > disp_h or w > disp_w) else cv2.INTER_LINEAR
        disp = cv2.resize(frame_bgr, (disp_w, disp_h), interpolation=interp_d)
    else:
        disp = frame_bgr.copy()
    return tensor, disp


def _decode_clip_and_display(
    source_path: Path,
    frames: int,
    image_size: int,
    disp_w: int = 640,
    disp_h: int = 360,
) -> Tuple[torch.Tensor, List[np.ndarray], List[int], int, float, float]:
    """
    Single-pass decoder producing both the model clip ``(T, C, H, W)`` and
    1:1 aligned display frames ``(disp_h, disp_w, 3)``.
    """
    native_fps = 25.0

    if source_path.is_file() and source_path.suffix.lower() == '.pt':
        clip = load_clip_from_path(source_path, target_frames=frames, image_size=image_size)
        disp_frames: List[np.ndarray] = []
        for idx in range(clip.shape[0]):
            t_frame = (clip[idx].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            bgr = cv2.cvtColor(t_frame, cv2.COLOR_RGB2BGR)
            disp_frames.append(cv2.resize(bgr, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR))
        orig_indices = list(range(clip.shape[0]))
        return clip, disp_frames, orig_indices, clip.shape[0], native_fps, clip.shape[0] / native_fps

    if source_path.is_dir():
        raw_frame_files = find_frame_files(source_path)
        if not raw_frame_files:
            raise ValueError(f"No image frames found in directory: {source_path}")
        total_avail = len(raw_frame_files)
        if total_avail >= frames:
            orig_indices = torch.linspace(0, total_avail - 1, frames).long().tolist()
        else:
            orig_indices = list(range(total_avail)) + [total_avail - 1] * (frames - total_avail)

        decoded_cache: Dict[int, Tuple[torch.Tensor, np.ndarray]] = {}
        model_tensors: List[torch.Tensor] = []
        disp_frames = []
        for idx in orig_indices:
            if idx not in decoded_cache:
                img = cv2.imread(str(raw_frame_files[idx]))
                if img is None:
                    continue
                decoded_cache[idx] = _prepare_frame_pair(img, image_size, disp_w, disp_h)
            if idx in decoded_cache:
                t_f, d_f = decoded_cache[idx]
                model_tensors.append(t_f)
                disp_frames.append(d_f)
        if not model_tensors:
            raise ValueError(f"Failed to decode any frames from directory: {source_path}")
        while len(model_tensors) < frames:
            model_tensors.append(model_tensors[-1])
            disp_frames.append(disp_frames[-1])
            orig_indices.append(orig_indices[-1])
        clip = torch.stack(model_tensors[:frames])
        return clip, disp_frames[:frames], orig_indices[:frames], total_avail, native_fps, total_avail / native_fps

    if not source_path.is_file():
        raise FileNotFoundError(f"Media source not found: {source_path}")

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file: {source_path}")

    try:
        total_native_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_val = cap.get(cv2.CAP_PROP_FPS)
        if fps_val and fps_val > 0 and not np.isnan(fps_val):
            native_fps = float(fps_val)

        model_tensors = []
        disp_frames = []
        orig_indices: List[int] = []

        if total_native_frames >= frames and total_native_frames > 0:
            wanted = torch.linspace(0, total_native_frames - 1, frames).long().tolist()
            ptr = 0
            frame_pos = 0
            last_pair: Optional[Tuple[torch.Tensor, np.ndarray]] = None
            last_pos = 0
            while ptr < len(wanted):
                if not cap.grab():
                    break
                if frame_pos == wanted[ptr]:
                    ok, frame_bgr = cap.retrieve()
                    if ok and frame_bgr is not None:
                        last_pair = _prepare_frame_pair(frame_bgr, image_size, disp_w, disp_h)
                        last_pos = frame_pos
                        while ptr < len(wanted) and wanted[ptr] == frame_pos:
                            model_tensors.append(last_pair[0])
                            disp_frames.append(last_pair[1])
                            orig_indices.append(frame_pos)
                            ptr += 1
                frame_pos += 1
            if not model_tensors:
                raise ValueError(f"No frames could be decoded from video file: {source_path}")
            while len(model_tensors) < frames:
                model_tensors.append(model_tensors[-1])
                disp_frames.append(disp_frames[-1])
                orig_indices.append(last_pos)
            actual_total = max(total_native_frames, frame_pos)
        else:
            # Short video (< frames) or unknown frame count (<= 0): single sequential pass
            all_pairs: List[Tuple[torch.Tensor, np.ndarray, int]] = []
            frame_pos = 0
            while True:
                if not cap.grab():
                    break
                ok, frame_bgr = cap.retrieve()
                if ok and frame_bgr is not None:
                    t_f, d_f = _prepare_frame_pair(frame_bgr, image_size, disp_w, disp_h)
                    all_pairs.append((t_f, d_f, frame_pos))
                frame_pos += 1
            if not all_pairs:
                raise ValueError(f"No frames could be decoded from video file: {source_path}")
            actual_total = len(all_pairs)
            if actual_total >= frames:
                sel = torch.linspace(0, actual_total - 1, frames).long().tolist()
            else:
                sel = list(range(actual_total)) + [actual_total - 1] * (frames - actual_total)
            for s_idx in sel:
                t_f, d_f, orig_pos = all_pairs[s_idx]
                model_tensors.append(t_f)
                disp_frames.append(d_f)
                orig_indices.append(orig_pos)

        clip = torch.stack(model_tensors)
        duration_sec = actual_total / max(native_fps, 1.0)
        return clip, disp_frames, orig_indices, actual_total, native_fps, duration_sec
    finally:
        cap.release()


_BROWSER_NATIVE_FOURCCS = frozenset({'h264', 'avc1', 'vp80', 'vp90', 'av01'})


def _ensure_browser_playable_video(source_path: Path) -> Path:
    """Return a browser-playable (.mp4 H.264/VP8/VP9/AV1 or .webm) path, transcoding FMP4/AVI/MOV to VP8 WebM if needed."""
    if not source_path.is_file():
        return source_path

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        cap.release()
        return source_path

    try:
        fc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((fc >> (8 * i)) & 0xFF) for i in range(4)).lower()
        if source_path.suffix.lower() in ('.mp4', '.webm') and fourcc in _BROWSER_NATIVE_FOURCCS:
            return source_path

        st = source_path.stat()
        cache_dir = (BASE_DIR / 'outputs/web_video_cache').resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_webm = cache_dir / f"{source_path.stem}_{st.st_size}.webm"
        if cached_webm.is_file() and cached_webm.stat().st_size > 0:
            return cached_webm

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or fps > 120.0:
            fps = 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w <= 0 or h <= 0:
            return source_path

        tmp_webm = cached_webm.with_suffix('.tmp.webm')
        writer = cv2.VideoWriter(str(tmp_webm), cv2.VideoWriter_fourcc(*'VP80'), fps, (w, h))
        if not writer.isOpened():
            writer.release()
            return source_path
        written = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(frame)
                written += 1
        finally:
            writer.release()

        if written > 0 and tmp_webm.is_file() and tmp_webm.stat().st_size > 0:
            tmp_webm.replace(cached_webm)
            return cached_webm
        if tmp_webm.exists():
            tmp_webm.unlink(missing_ok=True)
    finally:
        cap.release()

    return source_path


def _build_safe_video_url(source_path: Path) -> Optional[str]:
    if not source_path.is_file():
        return None
    playable_path = _ensure_browser_playable_video(source_path)
    if not playable_path.is_file() or playable_path.suffix.lower() not in ('.mp4', '.webm'):
        return None
    resolved_src = playable_path.resolve()
    for root_name in ('demo_samples', 'outputs'):
        root_dir = ALLOWED_STATIC_ROOTS[root_name]
        if resolved_src.is_relative_to(root_dir):
            rel = resolved_src.relative_to(root_dir).as_posix()
            return f"/{root_name}/" + urllib.parse.quote(rel, safe='/')
    return None


def _apply_threshold_to_result(res: dict, threshold: float) -> dict:
    """Return a copy of a cached analysis result with threshold-dependent fields recomputed."""
    thr = max(0.0, min(1.0, float(threshold)))
    peak_score = float(res["peak_score"])
    updated = dict(res)
    updated["threshold"] = thr
    updated["is_anomaly"] = bool(peak_score >= thr)
    updated["severity"] = compute_severity(peak_score, threshold=thr)
    updated["timeline"] = [
        {**pt, "is_anomaly": bool(pt["score"] >= thr)}
        for pt in res.get("timeline", [])
    ]
    updated["frames"] = [
        {**fr, "is_anomaly": bool(fr["score"] >= thr)}
        for fr in res.get("frames", [])
    ]
    return updated


def process_video_inference(
    source_path: Path,
    threshold: float = 0.35,
    frames: int = DEFAULT_FRAMES,
    stream: bool = False
) -> Dict:
    """
    Executes ARGUS dual-layer pipeline in a single-pass decode and generates annotated base64 frames.
    """
    global LAST_ANALYSIS
    t_start = time.perf_counter()

    threshold = max(0.0, min(1.0, float(threshold)))
    frames = max(1, min(64, int(frames)))

    if not source_path.is_absolute() and not source_path.exists():
        candidate = BASE_DIR / source_path
        if candidate.exists():
            source_path = candidate

    target_size = GLOBAL_CONFIG.image_size if GLOBAL_CONFIG else 128
    disp_w, disp_h = 640, 360

    t_dec0 = time.perf_counter()
    clip, disp_frames, orig_frame_indices, total_native_frames, native_fps, duration_sec = _decode_clip_and_display(
        source_path=source_path,
        frames=frames,
        image_size=target_size,
        disp_w=disp_w,
        disp_h=disp_h,
    )
    clip_batch = clip.unsqueeze(0).to(DEVICE)
    decode_time_ms = (time.perf_counter() - t_dec0) * 1000.0

    video_url = _build_safe_video_url(source_path)

    # Neural inference (thread-safe & memory-isolated for stateless requests)
    with MODEL_LOCK:
        if not stream:
            if hasattr(GLOBAL_MODEL, 'reset_memory'):
                GLOBAL_MODEL.reset_memory()
            elif hasattr(GLOBAL_MODEL, 'memory') and hasattr(GLOBAL_MODEL.memory, 'reset'):
                GLOBAL_MODEL.memory.reset()
        synchronize_device(DEVICE)
        t_inf0 = time.perf_counter()
        with torch.no_grad():
            out = GLOBAL_MODEL(clip_batch, stream=stream)
        synchronize_device(DEVICE)
        infer_time_ms = (time.perf_counter() - t_inf0) * 1000.0

    scores = [float(s) for s in out.scores[0].detach().float().cpu().numpy().tolist()]
    sampled_indices = (
        out.sampled_indices[0].cpu().tolist()
        if isinstance(out.sampled_indices[0], torch.Tensor)
        else list(out.sampled_indices[0])
    )

    peak_score = float(np.max(scores))
    mean_score = float(np.mean(scores))
    is_anomaly = bool(peak_score >= threshold)
    severity_str = compute_severity(peak_score, threshold=threshold)

    graph_stats_all = getattr(out, "graph_stats", None)
    clip_graph_stats = graph_stats_all[0] if (graph_stats_all and len(graph_stats_all) > 0) else None
    dist_thresh = float(getattr(getattr(GLOBAL_MODEL, "graph_builder", None), "dist_threshold", 0.6))

    annotated_frames = []
    timeline = []
    per_frame_entities: List[int] = []
    per_frame_edges: List[int] = []

    for idx, clip_pos in enumerate(sampled_indices):
        actual_video_frame = orig_frame_indices[clip_pos] if clip_pos < len(orig_frame_indices) else clip_pos
        timestamp_sec = actual_video_frame / max(native_fps, 1.0)
        sc = scores[idx]

        frame_bgr = disp_frames[clip_pos] if clip_pos < len(disp_frames) else disp_frames[-1]
        boxes = out.boxes[0][idx] if (out.boxes and idx < len(out.boxes[0])) else None

        sem_types = None
        stat_entities = None
        stat_edges = None
        if isinstance(clip_graph_stats, list) and idx < len(clip_graph_stats) and isinstance(clip_graph_stats[idx], dict):
            st = clip_graph_stats[idx]
            sem_types = st.get("semantic_types")
            if "num_nodes" in st:
                stat_entities = int(st["num_nodes"])
            elif "num_entities" in st:
                stat_entities = int(st["num_entities"])
            if "num_edges" in st:
                stat_edges = int(st["num_edges"])

        annotated, n_ent, n_edges = annotate_frame(
            frame_bgr=frame_bgr,
            boxes=boxes,
            score=sc,
            threshold=threshold,
            frame_idx=idx,
            total_frames=len(sampled_indices),
            orig_idx=actual_video_frame,
            semantic_types=sem_types,
            dist_threshold=dist_thresh,
        )
        if stat_entities is not None:
            n_ent = stat_entities
        if stat_edges is not None:
            n_edges = stat_edges
        per_frame_entities.append(n_ent)
        per_frame_edges.append(n_edges)

        _, buf = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        b64_str = base64.b64encode(buf.tobytes()).decode('utf-8')

        mins, secs = divmod(int(timestamp_sec), 60)
        millis = int((timestamp_sec - int(timestamp_sec)) * 10)
        time_tag = f"{mins:02d}:{secs:02d}.{millis}"

        annotated_frames.append({
            "index": idx,
            "orig_idx": int(actual_video_frame),
            "time_sec": round(timestamp_sec, 2),
            "time_str": time_tag,
            "score": round(sc, 4),
            "is_anomaly": bool(sc >= threshold),
            "num_entities": n_ent,
            "num_edges": n_edges,
            "data_url": f"data:image/jpeg;base64,{b64_str}"
        })

        timeline.append({
            "time": round(timestamp_sec, 2),
            "frame": int(actual_video_frame),
            "score": round(float(sc), 4),
            "is_anomaly": bool(sc >= threshold)
        })

    total_time_ms = (time.perf_counter() - t_start) * 1000.0
    fps = float(len(sampled_indices) / max(infer_time_ms / 1000.0, 1e-4))
    frame_reduction = round((1.0 - (len(sampled_indices) / max(frames, 1))) * 100.0, 1)
    clip_num_entities = max(per_frame_entities) if per_frame_entities else 0
    clip_num_edges = max(per_frame_edges) if per_frame_edges else 0

    result = {
        "status": "success",
        "video_name": source_path.name,
        "video_url": video_url,
        "duration_sec": round(duration_sec, 2),
        "native_fps": round(native_fps, 1),
        "total_native_frames": total_native_frames or frames,
        "is_anomaly": is_anomaly,
        "severity": severity_str,
        "peak_score": round(peak_score, 4),
        "mean_score": round(mean_score, 4),
        "threshold": threshold,
        "timeline": timeline,
        "timeline_scores": [round(s, 4) for s in scores],
        "sampled_indices": sampled_indices,
        "total_sampled": len(sampled_indices),
        "total_input_frames": frames,
        "frame_reduction_pct": frame_reduction,
        "fps": round(fps, 1),
        "timings": {
            "decode_ms": round(decode_time_ms, 1),
            "infer_ms": round(infer_time_ms, 1),
            "total_ms": round(total_time_ms, 1)
        },
        "num_entities": clip_num_entities,
        "num_edges": clip_num_edges,
        "model_untrained": GLOBAL_UNTRAINED,
        "model_label": GLOBAL_MODEL_LABEL,
        "frames": annotated_frames
    }
    with STATE_LOCK:
        LAST_ANALYSIS = result
    return result


def warm_preset_cache():
    """Pre-runs inference on the curated presets for zero-latency instant demo."""
    print("[*] Warming benchmark preset cache for instant evaluation...")
    for p in PRESET_DATASETS:
        target_path = BASE_DIR / p['path']
        if target_path.exists():
            try:
                res = process_video_inference(target_path, threshold=0.35, frames=DEFAULT_FRAMES)
                PRESET_CACHE[p['id']] = res
                print(f"  [OK] Pre-cached {p['id']} ({target_path.name}) -> Peak Score: {res['peak_score']}")
            except Exception as e:
                print(f"  [!] Failed to pre-cache {p['id']}: {e}")
    print("[OK] Benchmark cache ready.\n")


# ── Frontend HTML/CSS/JS Single Page Application ─────────────────────────
def get_frontend_html() -> str:
    """Load frontend.html and inject preset data safely."""
    html_path = BASE_DIR / 'frontend.html'
    raw = html_path.read_text(encoding='utf-8')
    presets_json = json.dumps(PRESET_DATASETS).replace('</', r'<\/')
    badge_text = "UNTRAINED (RANDOM)" if GLOBAL_UNTRAINED else "0.795 AUC"
    out = raw.replace('%%PRESETS_JSON%%', presets_json)
    out = out.replace('%%MODEL_BADGE%%', html.escape(badge_text, quote=True))
    out = out.replace('%%MODEL_LABEL%%', html.escape(GLOBAL_MODEL_LABEL, quote=True))
    return out


class SafeThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that gracefully handles client disconnects (video scrubs, tab closes)."""
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc_type, exc_val, _ = sys.exc_info()
        if exc_type is not None:
            if issubclass(exc_type, CLIENT_DISCONNECT_ERRORS):
                return
            if isinstance(exc_val, OSError) and getattr(exc_val, 'winerror', None) in (10053, 10054):
                return
        super().handle_error(request, client_address)


class ARGUSWebHandler(BaseHTTPRequestHandler):
    """Robust multi-threaded HTTP request handler for the ARGUS web demo."""

    def log_message(self, format, *args):
        # Clean logging
        pass

    def send_json_response(self, data: dict, status: int = HTTPStatus.OK):
        try:
            body = json.dumps(data).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            _set_cors_headers(self)
            self.end_headers()
            self.wfile.write(body)
        except CLIENT_DISCONNECT_ERRORS:
            pass

    def do_OPTIONS(self):
        try:
            self.send_response(HTTPStatus.OK)
            _set_cors_headers(self)
            self.end_headers()
        except CLIENT_DISCONNECT_ERRORS:
            pass

    def _resolve_safe_static_path(self, unquoted_path: str) -> Tuple[Optional[Path], int]:
        """Resolve static route under ALLOWED_STATIC_ROOTS, blocking any traversal."""
        if '\x00' in unquoted_path or '\\' in unquoted_path:
            return None, HTTPStatus.FORBIDDEN
        rel_full = unquoted_path.lstrip('/')
        if '/' not in rel_full:
            return None, HTTPStatus.NOT_FOUND
        root_name, rel_sub = rel_full.split('/', 1)
        if root_name not in ALLOWED_STATIC_ROOTS or not rel_sub:
            return None, HTTPStatus.NOT_FOUND
        sub_parts = Path(rel_sub).parts
        if '..' in sub_parts:
            return None, HTTPStatus.FORBIDDEN
        allowed_root = ALLOWED_STATIC_ROOTS[root_name]
        try:
            candidate = (allowed_root / rel_sub).resolve()
        except (OSError, ValueError):
            return None, HTTPStatus.FORBIDDEN
        if not candidate.is_relative_to(allowed_root):
            return None, HTTPStatus.FORBIDDEN
        return candidate, HTTPStatus.OK

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)

        if path in ('/', '/index.html'):
            try:
                body = get_frontend_html().encode('utf-8')
            except Exception as e:
                body = f"<h1>ARGUS Frontend Loading Error</h1><pre>{html.escape(str(e), quote=True)}</pre>".encode('utf-8')
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except CLIENT_DISCONNECT_ERRORS:
                pass
            return

        elif path == '/api/presets':
            self.send_json_response({"status": "success", "presets": PRESET_DATASETS})
            return

        elif path == '/api/paper_summary':
            summary = {
                "title": "Adaptive Relational Graph Understanding for Surveillance (ARGUS)",
                "authors": "Omkar Joshi, Sameer Kumar",
                "institution": "School of Computer Science and Engineering, Vellore Institute of Technology, Vellore",
                "model_untrained": GLOBAL_UNTRAINED,
                "model_label": GLOBAL_MODEL_LABEL,
                "benchmark": {
                    "roc_auc": 0.7949,
                    "average_precision": 0.7449,
                    "accuracy": 0.7273,
                    "f1_score": 0.7038,
                    "speed_cpu_fps": 13.6
                }
            }
            self.send_json_response(summary)
            return

        elif path == '/api/report':
            qs = urllib.parse.parse_qs(parsed.query)
            preset_id = qs.get('preset_id', [None])[0]
            try:
                thr = float(qs.get('threshold', [0.35])[0])
            except (TypeError, ValueError):
                thr = 0.35
            thr = max(0.0, min(1.0, thr))

            report_data = None
            if preset_id and preset_id in PRESET_CACHE:
                report_data = _apply_threshold_to_result(PRESET_CACHE[preset_id], thr)
            else:
                with STATE_LOCK:
                    if LAST_ANALYSIS is not None:
                        report_data = _apply_threshold_to_result(LAST_ANALYSIS, thr)
            if report_data is None and PRESET_CACHE:
                first_res = next(iter(PRESET_CACHE.values()))
                report_data = _apply_threshold_to_result(first_res, thr)

            if report_data is None:
                try:
                    self.send_error(HTTPStatus.NOT_FOUND, "No analysis data available for report")
                except CLIENT_DISCONNECT_ERRORS:
                    pass
                return

            dispatcher = AlertDispatcher(threshold=thr)
            sev = dispatcher.compute_severity(report_data["peak_score"])
            event = AlertEvent(
                timestamp=time.time(),
                video_source=str(report_data.get("video_name", "unknown")),
                peak_score=float(report_data["peak_score"]),
                mean_score=float(report_data["mean_score"]),
                severity=sev,
                keyframe_indices=[int(k) for k in report_data.get("sampled_indices", [])],
                timeline_scores=[float(s) for s in report_data.get("timeline_scores", [])],
                num_detected_objects=int(report_data.get("num_entities", 0)),
                num_person_interactions=int(report_data.get("num_edges", 0)),
                is_anomaly=bool(report_data["is_anomaly"]),
                summary=f"[{sev.value}] Peak {report_data['peak_score']:.2f}",
                threshold=thr,
            )
            infer_ms = float(report_data.get("timings", {}).get("infer_ms", 33.3))
            n_sampled = max(1, len(event.keyframe_indices))
            body = render_dashboard_html(
                event,
                fps=float(report_data.get("fps", 30.0)),
                latency_ms=infer_ms / n_sampled,
            ).encode('utf-8')
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except CLIENT_DISCONNECT_ERRORS:
                pass
            return

        # Serve media files, static docs, or dashboards with strict traversal protection
        elif path.startswith('/demo_samples/') or path.startswith('/outputs/') or path.startswith('/docs/'):
            candidate, status_code = self._resolve_safe_static_path(path)
            if candidate is None:
                try:
                    self.send_error(status_code, "Forbidden" if status_code == HTTPStatus.FORBIDDEN else "Not found")
                except CLIENT_DISCONNECT_ERRORS:
                    pass
                return
            if candidate.exists() and candidate.is_file():
                serve_file_ranged(self, candidate)
                return

        try:
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
        except CLIENT_DISCONNECT_ERRORS:
            pass

    def _read_bounded_body(self, max_bytes: int) -> Optional[bytes]:
        raw_len = self.headers.get('Content-Length')
        try:
            content_length = int(raw_len) if raw_len is not None else -1
        except ValueError:
            content_length = -1

        if content_length <= 0:
            self.send_json_response({"status": "error", "message": "Invalid or missing Content-Length"}, status=HTTPStatus.BAD_REQUEST)
            return None
        if content_length > max_bytes:
            self.send_json_response(
                {"status": "error", "message": f"Payload exceeds limit of {max_bytes} bytes"},
                status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return None

        raw_body = self.rfile.read(content_length)
        if len(raw_body) != content_length:
            self.send_json_response({"status": "error", "message": "Incomplete request body"}, status=HTTPStatus.BAD_REQUEST)
            return None
        return raw_body

    @staticmethod
    def _prune_old_uploads(upload_dir: Path, keep: int = MAX_SAVED_UPLOADS) -> None:
        try:
            files = [p for p in upload_dir.iterdir() if p.is_file()]
            if len(files) > keep:
                files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                for stale in files[keep:]:
                    try:
                        stale.unlink()
                    except OSError:
                        pass
        except OSError:
            pass

    def do_POST(self):
        global LAST_ANALYSIS
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == '/api/analyze':
            content_type = self.headers.get('Content-Type', '')

            # Case A: Preset JSON request
            if 'application/json' in content_type:
                raw_body = self._read_bounded_body(MAX_JSON_BYTES)
                if raw_body is None:
                    return
                try:
                    payload = json.loads(raw_body.decode('utf-8'))
                    if not isinstance(payload, dict):
                        raise ValueError("JSON root must be an object")
                except Exception as e:
                    self.send_json_response({"status": "error", "message": f"Malformed JSON: {e}"}, status=HTTPStatus.BAD_REQUEST)
                    return

                preset_id = payload.get('preset_id', 'violence_691')
                try:
                    threshold = max(0.0, min(1.0, float(payload.get('threshold', 0.35))))
                    frames = max(1, min(64, int(payload.get('frames', DEFAULT_FRAMES))))
                except (TypeError, ValueError):
                    self.send_json_response({"status": "error", "message": "Invalid threshold or frames parameter"}, status=HTTPStatus.BAD_REQUEST)
                    return
                stream = bool(payload.get('stream', False))

                # Return pre-cached result if available (recomputing threshold-dependent verdict dynamically)
                if preset_id in PRESET_CACHE and frames == DEFAULT_FRAMES and not stream:
                    cached = _apply_threshold_to_result(PRESET_CACHE[preset_id], threshold)
                    with STATE_LOCK:
                        LAST_ANALYSIS = cached
                    self.send_json_response(cached)
                    return

                # Find preset path
                matched = next((p for p in PRESET_DATASETS if p['id'] == preset_id), None)
                if not matched:
                    self.send_json_response({"status": "error", "message": f"Unknown preset: {preset_id}"}, status=HTTPStatus.NOT_FOUND)
                    return

                target_path = BASE_DIR / matched['path']
                if not target_path.exists():
                    self.send_json_response({"status": "error", "message": f"Media not found: {matched['path']}"}, status=HTTPStatus.NOT_FOUND)
                    return

                try:
                    res = process_video_inference(target_path, threshold=threshold, frames=frames, stream=stream)
                    self.send_json_response(res)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self.send_json_response({"status": "error", "message": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            # Case B: Multipart file upload (Handles binary MP4/AVI/MOV/WEBM up to 100MB)
            elif 'multipart/form-data' in content_type:
                upload_dir = (BASE_DIR / 'outputs/web_uploads').resolve()
                upload_dir.mkdir(parents=True, exist_ok=True)

                # Extract boundary (strip optional RFC quotes)
                boundary_match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, flags=re.IGNORECASE)
                if not boundary_match:
                    self.send_json_response({"status": "error", "message": "No boundary in multipart header"}, status=HTTPStatus.BAD_REQUEST)
                    return
                boundary_str = (boundary_match.group(1) or boundary_match.group(2)).strip().strip('"')
                if not boundary_str:
                    self.send_json_response({"status": "error", "message": "Empty multipart boundary"}, status=HTTPStatus.BAD_REQUEST)
                    return
                boundary = boundary_str.encode('utf-8')

                raw_body = self._read_bounded_body(MAX_UPLOAD_BYTES)
                if raw_body is None:
                    return

                parsed_form = parse_multipart_data(raw_body, boundary)
                video_item = parsed_form.get('video_file')
                if not video_item or not isinstance(video_item, dict):
                    self.send_json_response({"status": "error", "message": "No video file found in upload."}, status=HTTPStatus.BAD_REQUEST)
                    return

                raw_filename = video_item.get('filename') or "uploaded_surveillance.mp4"
                base_name = Path(raw_filename).name
                suffix = Path(base_name).suffix.lower()
                if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
                    self.send_json_response(
                        {"status": "error", "message": f"Unsupported file extension '{suffix}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return

                safe_name = re.sub(r'[^A-Za-z0-9._-]', '_', base_name)
                if not safe_name or safe_name.startswith('.'):
                    safe_name = f"upload{suffix}"

                file_bytes = video_item.get('content', b'')
                if not file_bytes:
                    self.send_json_response({"status": "error", "message": "Uploaded file is empty."}, status=HTTPStatus.BAD_REQUEST)
                    return

                try:
                    threshold = max(0.0, min(1.0, float(parsed_form.get('threshold', 0.35))))
                    frames = max(1, min(64, int(parsed_form.get('frames', DEFAULT_FRAMES))))
                except (TypeError, ValueError):
                    self.send_json_response({"status": "error", "message": "Invalid threshold or frames parameter"}, status=HTTPStatus.BAD_REQUEST)
                    return

                unique_name = f"{uuid.uuid4().hex[:12]}_{safe_name}"
                saved_path = (upload_dir / unique_name).resolve()
                if not saved_path.is_relative_to(upload_dir):
                    self.send_json_response({"status": "error", "message": "Invalid upload filename"}, status=HTTPStatus.BAD_REQUEST)
                    return

                with open(saved_path, 'wb') as f:
                    f.write(file_bytes)
                self._prune_old_uploads(upload_dir, keep=MAX_SAVED_UPLOADS)

                print(f"[*] Received video upload: {safe_name} ({len(file_bytes)} bytes) -> Saved to {saved_path}")

                try:
                    res = process_video_inference(saved_path, threshold=threshold, frames=frames, stream=False)
                    self.send_json_response(res)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self.send_json_response({"status": "error", "message": f"Inference failed: {e}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

        try:
            self.send_error(HTTPStatus.NOT_FOUND, "API Endpoint Not Found")
        except CLIENT_DISCONNECT_ERRORS:
            pass


def main():
    global CORS_ORIGIN, DEVICE
    parser = argparse.ArgumentParser(description="Run ARGUS Live Web Demo.")
    parser.add_argument('--port', type=int, default=7860, help='Web server port (default: 7860).')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Server bind host (default: 127.0.0.1).')
    parser.add_argument('--checkpoint', type=Path, default=Path('outputs/checkpoints_rlvd/best.pt'), help='Model checkpoint.')
    parser.add_argument('--device', type=str, default='auto', help="Compute device: 'auto', 'cuda', 'xpu', or 'cpu'.")
    parser.add_argument('--cpu-threads', type=int, default=None, help='Intra-op CPU thread count (default: physical core count).')
    parser.add_argument('--allow-untrained', action='store_true', help='Allow running with random weights if checkpoint is missing.')
    parser.add_argument('--unsafe-load', action='store_true', help='Load checkpoint with weights_only=False (only for trusted files).')
    parser.add_argument('--cors-origin', type=str, default='', help='Optional Access-Control-Allow-Origin value (default: same-origin only).')
    args = parser.parse_args()

    configure_cpu_threads(args.cpu_threads)
    DEVICE = select_device(args.device)
    CORS_ORIGIN = args.cors_origin.strip()

    # Preload PyTorch model
    load_model(args.checkpoint, allow_untrained=args.allow_untrained, unsafe_load=args.unsafe_load)

    # Pre-cache presets for instant 0ms latency switching
    warm_preset_cache()

    server_address = (args.host, args.port)
    httpd = SafeThreadingHTTPServer(server_address, ARGUSWebHandler)

    print("\n" + "=" * 66)
    print("      [+]  ARGUS AUTONOMOUS SURVEILLANCE PLATFORM ONLINE  [+]      ")
    print("=" * 66)
    print(f"  Local Access:      http://127.0.0.1:{args.port}")
    print(f"  Bind Address:      http://{args.host}:{args.port}")
    print(f"  Active Model:      {GLOBAL_MODEL_LABEL}")
    print(f"  Device Compute:    {device_display_name(DEVICE)}")
    print("=" * 66)
    print("  Server is non-blocking & multi-threaded. Press Ctrl+C to terminate.\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server.")
        httpd.server_close()


if __name__ == '__main__':
    main()

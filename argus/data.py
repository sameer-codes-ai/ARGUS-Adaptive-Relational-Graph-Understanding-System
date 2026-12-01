from __future__ import annotations
import csv
import logging
from pathlib import Path
import re
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mkv', '.mov', '.webm', '.flv', '.wmv'}


def natural_sort_key(s: str | Path):
    name = str(s)
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', name)]


def find_frame_files(dir_path: Path) -> list[Path]:
    frames_sub = dir_path / 'frames'
    search_dir = frames_sub if frames_sub.is_dir() else dir_path
    frame_files = [f for f in search_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
    frame_files.sort(key=natural_sort_key)
    return frame_files


def _resize_bgr_to_rgb_tensor(img: np.ndarray, image_size: int) -> torch.Tensor:
    if img.shape[0] != image_size or img.shape[1] != image_size:
        interp = (
            cv2.INTER_AREA
            if (img.shape[0] > image_size or img.shape[1] > image_size)
            else cv2.INTER_LINEAR
        )
        img = cv2.resize(img, (image_size, image_size), interpolation=interp)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1)


def load_clip_from_path(
    path: str | Path,
    target_frames: int = 16,
    image_size: int = 96,
    return_indices: bool = False,
    max_scan_frames: int = 3000,
) -> Union[torch.Tensor, Tuple[torch.Tensor, List[int]]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Media path not found: {path}")

    sampled_indices: List[int] = []

    if path.is_file() and path.suffix.lower() == '.pt':
        clip = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(clip, dict):
            if not clip:
                raise ValueError(f"Empty tensor dictionary in file: {path}")
            clip = clip.get('frames', clip.get('clip', next(iter(clip.values()))))
        if not isinstance(clip, torch.Tensor):
            clip = torch.tensor(clip)
        if clip.ndim == 4 and clip.shape[1] in (1, 3):
            pass
        elif clip.ndim == 4 and clip.shape[-1] in (1, 3):
            clip = clip.permute(0, 3, 1, 2)
        else:
            raise ValueError(f"Unexpected tensor shape: {clip.shape}")

        if clip.shape[0] == 0:
            raise ValueError(f"Empty clip tensor in file: {path}")

        if clip.shape[1] == 1:
            clip = clip.repeat(1, 3, 1, 1)

        if clip.dtype == torch.uint8:
            clip = clip.float() / 255.0
        elif not clip.is_floating_point():
            clip = clip.float()
            if clip.max() > 1.0:
                clip = clip / 255.0
        else:
            clip = clip.float()
            if clip.max() > 1.0:
                clip = clip / 255.0

        sampled_indices = list(range(clip.shape[0]))

    elif path.is_dir():
        frame_files = find_frame_files(path)
        if not frame_files:
            raise ValueError(f"No image frames found in directory: {path}")

        total_avail = len(frame_files)
        if total_avail >= target_frames:
            candidate_ids = torch.linspace(0, total_avail - 1, target_frames).long().tolist()
        else:
            candidate_ids = list(range(total_avail))

        raw_frames = []
        for idx in candidate_ids:
            img = cv2.imread(str(frame_files[idx]))
            if img is None:
                continue
            raw_frames.append(_resize_bgr_to_rgb_tensor(img, image_size))
            sampled_indices.append(int(idx))

        if not raw_frames:
            raise ValueError(f"Failed to decode any frames from directory: {path}")

        clip = torch.stack(raw_frames).float() / 255.0

    elif path.is_file():
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Failed to open video file: {path}")

        raw: List[torch.Tensor] = []
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames > 0:
                if total_frames >= target_frames:
                    target_list = torch.linspace(0, total_frames - 1, target_frames).long().tolist()
                else:
                    target_list = list(range(total_frames))
                target_set = set(target_list)
                max_target = target_list[-1]
                decoded_map: dict[int, torch.Tensor] = {}

                frame_idx = 0
                while frame_idx <= max_target:
                    ok = cap.grab()
                    if not ok:
                        break
                    if frame_idx in target_set:
                        ret, frame = cap.retrieve()
                        if ret and frame is not None:
                            decoded_map[frame_idx] = _resize_bgr_to_rgb_tensor(frame, image_size)
                    frame_idx += 1

                for idx in target_list:
                    if idx in decoded_map:
                        raw.append(decoded_map[idx])
                        sampled_indices.append(int(idx))
            else:
                # Unknown/VFR length: bounded stride decimation in O(cap_size) RAM
                cap_size = max(target_frames * 4, 64)
                buf: List[Tuple[int, torch.Tensor]] = []
                stride = 1
                frame_idx = 0
                while frame_idx < max_scan_frames:
                    ok = cap.grab()
                    if not ok:
                        break
                    if frame_idx % stride == 0:
                        ret, frame = cap.retrieve()
                        if ret and frame is not None:
                            buf.append((frame_idx, _resize_bgr_to_rgb_tensor(frame, image_size)))
                            if len(buf) >= cap_size:
                                buf = buf[::2]
                                stride *= 2
                    frame_idx += 1

                raw = [t for _, t in buf]
                sampled_indices = [int(i) for i, _ in buf]
        finally:
            cap.release()

        if not raw:
            raise ValueError(f"No frames could be read from video file: {path}")
        clip = torch.stack(raw).float() / 255.0

    else:
        raise ValueError(f"Unsupported path type: {path}")

    if clip.shape[0] < target_frames:
        repeat_count = target_frames - clip.shape[0]
        clip = torch.cat([clip, clip[-1:].expand(repeat_count, -1, -1, -1)], dim=0)
        sampled_indices.extend([sampled_indices[-1]] * repeat_count)
    elif clip.shape[0] > target_frames:
        ids = torch.linspace(0, clip.shape[0] - 1, target_frames).long()
        clip = clip[ids]
        sampled_indices = [sampled_indices[i] for i in ids.tolist()]

    if clip.shape[-2] != image_size or clip.shape[-1] != image_size:
        clip = F.interpolate(clip, size=(image_size, image_size), mode='bilinear', align_corners=False)

    if return_indices:
        return clip, sampled_indices
    return clip


def apply_augmentations(clip: torch.Tensor) -> torch.Tensor:
    """
    Apply real-time surveillance video augmentations:
    - Random horizontal flip (p=0.5)
    - Random brightness / contrast perturbation
    """
    # clip shape: (T, 3, H, W)
    if torch.rand(1).item() < 0.5:
        clip = torch.flip(clip, dims=[-1])

    # Slight brightness jitter
    if torch.rand(1).item() < 0.5:
        brightness_factor = 0.85 + 0.3 * torch.rand(1).item()  # [0.85, 1.15]
        clip = (clip * brightness_factor).clamp(0.0, 1.0)

    # Slight contrast jitter
    if torch.rand(1).item() < 0.5:
        mean = clip.mean(dim=[-2, -1], keepdim=True)
        contrast_factor = 0.85 + 0.3 * torch.rand(1).item()
        clip = ((clip - mean) * contrast_factor + mean).clamp(0.0, 1.0)

    return clip


class VideoManifest(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        frames: int = 16,
        image_size: int = 96,
        augment: bool = False,
        root_dir: str | Path | None = None,
        fallback_on_error: bool = True,
    ):
        self.manifest_path = Path(manifest_path)
        self.frames = frames
        self.image_size = image_size
        self.augment = augment
        self.root_dir = Path(root_dir).resolve() if root_dir is not None else None
        self.fallback_on_error = fallback_on_error
        self.records: list[dict] = []

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest CSV not found: {self.manifest_path}")

        with open(self.manifest_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                p = row.get('path') or row.get('filepath') or row.get('video_path')
                lbl = row.get('label') or row.get('target') or row.get('anomaly', 0)
                if p:
                    resolved = (
                        (self.root_dir / p).resolve()
                        if (self.root_dir is not None and not Path(p).is_absolute())
                        else Path(p).resolve()
                    )
                    if self.root_dir is not None and not resolved.is_relative_to(self.root_dir):
                        raise ValueError(
                            f"Manifest path '{p}' escapes allowed root_dir '{self.root_dir}'"
                        )
                    self.records.append({
                        'path': str(resolved) if self.root_dir is not None else p,
                        'label': float(lbl),
                        'dataset': row.get('dataset', 'unknown'),
                        'category': row.get('category', 'unknown'),
                    })

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        n = len(self.records)
        if n == 0:
            raise IndexError("VideoManifest is empty")

        max_attempts = min(5, n) if self.fallback_on_error else 1
        last_exc: Optional[Exception] = None
        for offset in range(max_attempts):
            cur_idx = (idx + offset) % n
            rec = self.records[cur_idx]
            try:
                clip = load_clip_from_path(
                    rec['path'], target_frames=self.frames, image_size=self.image_size
                )
                if self.augment:
                    clip = apply_augmentations(clip)
                label = torch.tensor(rec['label'], dtype=torch.float32)
                return clip, label
            except (FileNotFoundError, ValueError, OSError, cv2.error) as exc:
                last_exc = exc
                logger.warning("Failed to load media '%s': %s", rec['path'], exc)

        raise RuntimeError(
            f"Unable to load valid clip starting at index {idx} after {max_attempts} attempt(s): {last_exc}"
        ) from last_exc


class SyntheticSurveillance(Dataset):
    def __init__(
        self,
        count: int = 48,
        frames: int = 16,
        size: int = 96,
        augment: bool = False,
        seed: Optional[int] = None,
    ):
        self.count = count
        self.frames = frames
        self.size = size
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        label = float(idx % 2 == 1)
        if self.seed is not None:
            gen = torch.Generator().manual_seed(int(self.seed) + int(idx))
            base = torch.rand(self.frames, 3, self.size, self.size, generator=gen) * 0.15
        else:
            base = torch.rand(self.frames, 3, self.size, self.size) * 0.15
        if label == 1.0:
            for t in range(self.frames):
                x = int((t / max(self.frames - 1, 1)) * (self.size - 24))
                y = int(self.size / 2 - 12)
                base[t, :, y:y + 24, x:x + 24] += 0.75
        base = base.clamp(0.0, 1.0)
        if self.augment:
            base = apply_augmentations(base)
        return base, torch.tensor(label, dtype=torch.float32)

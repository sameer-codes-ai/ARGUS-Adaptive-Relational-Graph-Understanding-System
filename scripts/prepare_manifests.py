"""
Dataset manifest generator and linker for ARGUS.
Scans external or local surveillance datasets and generates structured CSV manifests for training, validation, and testing.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
from pathlib import Path
import time
from tqdm import tqdm

DEFAULT_DATASET_ROOT = Path(os.environ.get("ARGUS_DATASET_ROOT", "datasets"))
DEFAULT_PROCESSED_ROOT = Path(os.environ.get("ARGUS_PROCESSED_ROOT", "processed/train"))

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".wmv"}

ANOMALY_CATEGORIES = {
    "abuse", "arrest", "arson", "assault", "burglary", "explosion", "fighting",
    "roadaccidents", "robbery", "shooting", "shoplifting", "stealing", "vandalism",
    "violence", "fire", "theft", "accident", "violencep"
}

NORMAL_CATEGORIES = {
    "normal", "normalvideos", "nonviolence", "nonviolencep", "shanghaitech"
}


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


def parse_args():
    parser = argparse.ArgumentParser(description="Generate ARGUS video manifests from datasets.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT, help="Path to raw datasets folder.")
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT, help="Path to processed clips folder.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="Output directory for CSV manifests.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Proportion of samples for training.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Proportion of samples for validation.")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Proportion of samples for testing.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def discover_real_life_violence(root: Path) -> list[dict]:
    records = []
    base = root / "RealLifeViolenceDataset"
    if not base.is_dir():
        return records

    categories = [("ViolenceP", 1, "Violence"), ("NonViolenceP", 0, "Normal")]
    for cat_dir, label_val, cat_name in categories:
        target = base / cat_dir
        if not target.is_dir():
            continue
        dirs = [d for d in target.iterdir() if d.is_dir()]
        for video_dir in tqdm(dirs, desc=f"Scanning RealLifeViolence ({cat_name})", leave=False, dynamic_ncols=True):
            records.append({
                "path": str(video_dir.resolve()),
                "label": label_val,
                "category": cat_name,
                "dataset": "RealLifeViolence"
            })
    return records


def discover_ucf_crime(root: Path) -> list[dict]:
    records = []
    organized = root / "organized" / "ucf" / "train"
    if organized.is_dir():
        cat_dirs = [d for d in organized.iterdir() if d.is_dir()]
        for cat_dir in tqdm(cat_dirs, desc="Scanning UCF-Crime (Organized)", leave=False, dynamic_ncols=True):
            cat_name = cat_dir.name
            label_val = 0 if cat_name.lower() in NORMAL_CATEGORIES else 1
            for video_dir in cat_dir.iterdir():
                if video_dir.is_dir():
                    records.append({
                        "path": str(video_dir.resolve()),
                        "label": label_val,
                        "category": cat_name,
                        "dataset": "UCF-Crime"
                    })
        return records

    ucf_raw = root / "UCF-Crime" / "Train"
    if ucf_raw.is_dir():
        cat_dirs = [d for d in ucf_raw.iterdir() if d.is_dir()]
        for cat_dir in tqdm(cat_dirs, desc="Scanning UCF-Crime (Raw)", leave=False, dynamic_ncols=True):
            cat_name = cat_dir.name
            label_val = 0 if cat_name.lower() in NORMAL_CATEGORIES else 1
            for item in cat_dir.iterdir():
                if item.is_dir() or (item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS):
                    records.append({
                        "path": str(item.resolve()),
                        "label": label_val,
                        "category": cat_name,
                        "dataset": "UCF-Crime"
                    })
    return records


def discover_shanghaitech(root: Path) -> list[dict]:
    records = []
    st_dir = root / "ShanghaiTech" / "dataset" / "mp"
    if not st_dir.is_dir():
        return records

    video_dirs = [d for d in st_dir.iterdir() if d.is_dir()]
    for video_dir in tqdm(video_dirs, desc="Scanning ShanghaiTech", leave=False, dynamic_ncols=True):
        records.append({
            "path": str(video_dir.resolve()),
            "label": 0,
            "category": "Normal",
            "dataset": "ShanghaiTech"
        })
    return records


def discover_processed_clips(root: Path) -> list[dict]:
    records = []
    if not root.is_dir():
        return records

    cat_dirs = [d for d in root.iterdir() if d.is_dir()]
    for cat_dir in tqdm(cat_dirs, desc="Scanning Processed Clips", leave=False, dynamic_ncols=True):
        cat_name = cat_dir.name
        label_val = 0 if cat_name.lower() in NORMAL_CATEGORIES else 1
        for clip_dir in cat_dir.iterdir():
            if clip_dir.is_dir():
                records.append({
                    "path": str(clip_dir.resolve()),
                    "label": label_val,
                    "category": cat_name,
                    "dataset": "ProcessedClips"
                })
    return records


def _canonical_source_id(record: dict) -> str:
    stem = Path(record["path"]).stem.lower()
    stem = re.sub(r'_(?:clip|seg|segment|part|chunk)\d+$', '', stem)
    return f"{record.get('category', '').lower()}::{stem}"


def _deduplicate_records(records: list[dict]) -> list[dict]:
    seen_paths: set[str] = set()
    deduped: list[dict] = []
    for r in records:
        p = str(Path(r["path"]).resolve())
        if p not in seen_paths:
            seen_paths.add(p)
            deduped.append(r)
    return deduped


def split_records(records: list[dict], train_r: float, val_r: float, test_r: float, seed: int):
    if any(r < 0.0 for r in (train_r, val_r, test_r)):
        raise ValueError("Split ratios must be non-negative.")
    if abs((train_r + val_r + test_r) - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0 (got {train_r + val_r + test_r:.6f})."
        )

    rng = random.Random(seed)
    buckets: dict[tuple, list[dict]] = {}
    for r in records:
        key = (r["dataset"], r["category"], r["label"])
        buckets.setdefault(key, []).append(r)

    ratios = [train_r, val_r, test_r]
    train, val, test = [], [], []
    splits = [train, val, test]

    for bucket_idx, (_, group) in enumerate(sorted(buckets.items())):
        # Group by canonical source ID so clips from the same source video stay in the same split
        source_map: dict[str, list[dict]] = {}
        for rec in group:
            source_map.setdefault(_canonical_source_id(rec), []).append(rec)
        source_groups = list(source_map.values())
        rng.shuffle(source_groups)

        n = len(source_groups)
        if n == 1:
            target_idx = max(
                (i for i in range(3) if ratios[i] > 0.0),
                key=lambda i: (ratios[i], -i),
            )
            counts = [0, 0, 0]
            counts[target_idx] = 1
        elif n == 2 and train_r > 0.0 and (val_r > 0.0 or test_r > 0.0):
            counts = [1, 0, 0]
            if val_r > 0.0 and test_r > 0.0:
                counts[1 if (bucket_idx % 2 == 0) else 2] = 1
            elif val_r > 0.0:
                counts[1] = 1
            else:
                counts[2] = 1
        else:
            raw_counts = [n * r for r in ratios]
            counts = [int(x) for x in raw_counts]
            rem = n - sum(counts)
            eligible = [i for i in range(3) if ratios[i] > 0.0]
            eligible.sort(
                key=lambda i: (
                    counts[i] > 0,
                    -(raw_counts[i] - counts[i]),
                    (i + bucket_idx) % 3,
                )
            )
            for idx in range(rem):
                counts[eligible[idx % len(eligible)]] += 1

        offset = 0
        for split_idx, cnt in enumerate(counts):
            for sg in source_groups[offset:offset + cnt]:
                splits[split_idx].extend(sg)
            offset += cnt

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def save_csv(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["path", "label", "dataset", "category"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"  [OK] Saved {len(records):5d} rows to {path}")


def main():
    args = parse_args()
    if any(r < 0.0 for r in (args.train_ratio, args.val_ratio, args.test_ratio)):
        raise ValueError("Split ratios must be non-negative.")
    if abs((args.train_ratio + args.val_ratio + args.test_ratio) - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0 (got {args.train_ratio + args.val_ratio + args.test_ratio:.6f})."
        )

    start_time = time.perf_counter()
    print("=" * 55)
    print("        ARGUS SURVEILLANCE DATASET MANIFEST SCAN        ")
    print("=" * 55)

    print("Scanning dataset sources...")
    rl_records = discover_real_life_violence(args.dataset_root)
    print(f"  - RealLifeViolence: {len(rl_records)} videos")

    ucf_records = discover_ucf_crime(args.dataset_root)
    print(f"  - UCF-Crime:        {len(ucf_records)} videos")

    st_records = discover_shanghaitech(args.dataset_root)
    print(f"  - ShanghaiTech:     {len(st_records)} videos")

    proc_records = discover_processed_clips(args.processed_root)
    print(f"  - Processed Clips:  {len(proc_records)} clips")

    raw_records = _deduplicate_records(rl_records + ucf_records + st_records)
    # Exclude proc_records when raw_records exist so processed clips of raw videos never leak across splits
    total_records = raw_records if raw_records else _deduplicate_records(proc_records)
    print(f"Total raw sequences: {len(raw_records)} | Processed clips: {len(proc_records)}\n")

    print("Generating stratified splits (Train/Val/Test)...")

    # 1. Split for RealLifeViolence (fast benchmark)
    if rl_records:
        tr_v, va_v, te_v = split_records(rl_records, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)
        save_csv(args.output_dir / "train_violence.csv", tr_v)
        save_csv(args.output_dir / "val_violence.csv", va_v)
        save_csv(args.output_dir / "test_violence.csv", te_v)

    # 2. Split for UCF-Crime
    if ucf_records:
        tr_u, va_u, te_u = split_records(ucf_records, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)
        save_csv(args.output_dir / "train_ucf.csv", tr_u)
        save_csv(args.output_dir / "val_ucf.csv", va_u)
        save_csv(args.output_dir / "test_ucf.csv", te_u)

    # 3. Split for Processed Clips
    if proc_records:
        tr_p, va_p, te_p = split_records(proc_records, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)
        save_csv(args.output_dir / "train_processed.csv", tr_p)
        save_csv(args.output_dir / "val_processed.csv", va_p)
        save_csv(args.output_dir / "test_processed.csv", te_p)

    # 4. Primary default dataset (Processed clips if available, else RealLifeViolence)
    if proc_records:
        save_csv(args.output_dir / "train.csv", tr_p)
        save_csv(args.output_dir / "val.csv", va_p)
        save_csv(args.output_dir / "test.csv", te_p)
    elif rl_records:
        save_csv(args.output_dir / "train.csv", tr_v)
        save_csv(args.output_dir / "val.csv", va_v)
        save_csv(args.output_dir / "test.csv", te_v)

    # 5. Combined all dataset
    if total_records:
        tr_all, va_all, te_all = split_records(total_records, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)
        save_csv(args.output_dir / "train_all.csv", tr_all)
        save_csv(args.output_dir / "val_all.csv", va_all)
        save_csv(args.output_dir / "test_all.csv", te_all)

    elapsed = time.perf_counter() - start_time
    print("-" * 55)
    print(f"[OK] Manifest generation complete in {format_duration(elapsed)}!")
    print("=" * 55)


if __name__ == "__main__":
    main()



#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import Iterable, List


SUSPICIOUS_DIRS = [
    "brown_patch_褐斑病",
    "dollar_spot_币斑病",
    "pythium_blight_腐霉枯萎病",
    "red_thread_红丝病",
    "rust_锈病",
]

HEALTHY_DIRS = [
    "healthy_non_disease_健康或非病害",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap a prescreen dataset from current folders.")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clear-output", action="store_true")
    return parser.parse_args()


def gather_images(root: Path, dir_names: Iterable[str]) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    paths: List[Path] = []
    for name in dir_names:
        src_dir = root / name
        if not src_dir.exists():
            continue
        paths.extend([p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    return sorted(paths)


def copy_split(files: List[Path], output_dir: Path, label: str, train_ratio: float, val_ratio: float) -> None:
    n = len(files)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    splits = {
        "train": files[:train_end],
        "val": files[train_end:val_end],
        "test": files[val_end:],
    }
    for split, paths in splits.items():
        target = output_dir / split / label
        target.mkdir(parents=True, exist_ok=True)
        for idx, src in enumerate(paths, start=1):
            dst = target / f"{label}_{idx:04d}{src.suffix.lower()}"
            shutil.copy2(src, dst)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    if args.clear_output and args.output_dir.exists():
        shutil.rmtree(args.output_dir)

    healthy_files = gather_images(args.project_root, HEALTHY_DIRS)
    suspicious_files = gather_images(args.project_root, SUSPICIOUS_DIRS)

    random.shuffle(healthy_files)
    random.shuffle(suspicious_files)

    copy_split(healthy_files, args.output_dir, "healthy", args.train_ratio, args.val_ratio)
    copy_split(suspicious_files, args.output_dir, "suspicious", args.train_ratio, args.val_ratio)

    for split in ["train", "val", "test"]:
        (args.output_dir / split / "unusable").mkdir(parents=True, exist_ok=True)

    print(f"Bootstrapped dataset under: {args.output_dir}")
    print("Please add real bad/blurred/invalid images into unusable/ before serious training.")


if __name__ == "__main__":
    main()

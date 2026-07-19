#!/usr/bin/env python3
"""Merge per-timestamp visualization parts into one dashboard image."""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from tqdm import tqdm
from vis_tool.dashboard.dashboard_generator import DashboardGenerator

_DEFAULT_WORKERS = 8
_WORKER: dict = {}


def _init_worker(dashboard_config_path: str) -> None:
    _WORKER["generator"] = DashboardGenerator(dashboard_config_path)


def _merge_one(frames_dir_s: str) -> str:
    frames_dir = Path(frames_dir_s)
    parts_dir = frames_dir / "parts"
    if not parts_dir.is_dir():
        raise FileNotFoundError(f"Missing parts directory: {parts_dir}")
    generator: DashboardGenerator = _WORKER["generator"]
    merged = generator.merge(parts_dir)
    out_path = frames_dir / "dashboard.jpg"
    cv2.imwrite(str(out_path), merged)
    return frames_dir.name


def create_dashboard(
    dashboard_config_path: str,
    save_root_dir: str,
    workers: int = _DEFAULT_WORKERS,
) -> None:
    frames_root = Path(save_root_dir) / "frames"
    if not frames_root.is_dir():
        raise FileNotFoundError(f"No frames directory: {frames_root}")
    frames_dirs = sorted([p for p in frames_root.iterdir() if p.is_dir()])
    if not frames_dirs:
        raise FileNotFoundError(f"No frames directories under {frames_root}")

    payloads = [str(p) for p in frames_dirs]
    n_workers = max(1, min(int(workers), len(payloads)))

    if n_workers == 1:
        _init_worker(dashboard_config_path)
        for payload in tqdm(payloads, desc="Creating dashboards"):
            _merge_one(payload)
        return

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(dashboard_config_path,),
    ) as pool:
        futures = [pool.submit(_merge_one, p) for p in payloads]
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"Creating dashboards (x{n_workers})",
        ):
            fut.result()


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dashboard_config_path",
        type=str,
        default="miru2026/vis_tool/config/dashboard_config.yaml",
    )
    parser.add_argument("--save_root_dir", type=str, default="miru2026/data/tmp_vis")
    parser.add_argument("--workers", type=int, default=_DEFAULT_WORKERS)
    return parser.parse_args()


def main() -> None:
    args = get_args()
    create_dashboard(
        args.dashboard_config_path,
        args.save_root_dir,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

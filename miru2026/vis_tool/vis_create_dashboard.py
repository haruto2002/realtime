#!/usr/bin/env python3
"""Merge per-timestamp visualization parts into one dashboard image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from tqdm import tqdm
from vis_tool.dashboard.dashboard_generator import DashboardGenerator


def create_dashboard(dashboard_config_path: str, save_root_dir: str) -> None:
    generator = DashboardGenerator(dashboard_config_path)
    frames_root = Path(save_root_dir) / "frames"
    if not frames_root.is_dir():
        raise FileNotFoundError(f"No frames directory: {frames_root}")
    frames_dirs = sorted([p for p in frames_root.iterdir() if p.is_dir()])
    if not frames_dirs:
        raise FileNotFoundError(f"No frames directories under {frames_root}")

    for frames_dir in tqdm(frames_dirs, desc="Creating dashboards"):
        parts_dir = frames_dir / "parts"
        if not parts_dir.is_dir():
            raise FileNotFoundError(f"Missing parts directory: {parts_dir}")
        merged = generator.merge(parts_dir)
        out_path = frames_dir / "dashboard.jpg"
        cv2.imwrite(str(out_path), merged)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dashboard_config_path",
        type=str,
        default="miru2026/vis_tool/config/dashboard_config.yaml",
    )
    parser.add_argument("--save_root_dir", type=str, default="miru2026/data/tmp_vis")
    return parser.parse_args()


def main() -> None:
    args = get_args()
    create_dashboard(args.dashboard_config_path, args.save_root_dir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create an mp4 from per-timestamp dashboard images."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm


def create_video(save_root_dir: str, fps: int, scale: float) -> None:
    frames_root = Path(save_root_dir) / "frames"
    if not frames_root.is_dir():
        raise FileNotFoundError(f"No frames directory: {frames_root}")
    frames_dirs = sorted([p for p in frames_root.iterdir() if p.is_dir()])
    if not frames_dirs:
        raise FileNotFoundError(f"No frames directories under {frames_root}")

    save_path = Path(save_root_dir) / "video.mp4"
    first_path = frames_dirs[0] / "dashboard.jpg"
    first_dashboard_img = cv2.imread(str(first_path))
    if first_dashboard_img is None:
        raise FileNotFoundError(f"Missing or unreadable dashboard image: {first_path}")

    width = max(1, int(first_dashboard_img.shape[1] * scale))
    height = max(1, int(first_dashboard_img.shape[0] * scale))
    video_writer = cv2.VideoWriter(
        str(save_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not video_writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {save_path}")

    video_writer.write(cv2.resize(first_dashboard_img, (width, height)))
    for dashboard_dir in tqdm(frames_dirs[1:], desc="Creating video"):
        dashboard_path = dashboard_dir / "dashboard.jpg"
        dashboard_img = cv2.imread(str(dashboard_path))
        if dashboard_img is None:
            raise FileNotFoundError(
                f"Missing or unreadable dashboard image: {dashboard_path}"
            )
        video_writer.write(cv2.resize(dashboard_img, (width, height)))

    video_writer.release()
    print(f"Video saved to {save_path}")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_root_dir", type=str, default="miru2026/data/tmp_vis")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--scale", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = get_args()
    create_video(args.save_root_dir, args.fps, args.scale)


if __name__ == "__main__":
    main()

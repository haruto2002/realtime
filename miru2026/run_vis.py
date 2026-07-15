#!/usr/bin/env python3
"""Orchestrate visualization: parts -> dashboard -> video from a YAML config."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vis_tool.vis_create_dashboard import create_dashboard
from vis_tool.vis_create_parts import create_parts
from vis_tool.vis_create_video import create_video

REQUIRED_KEYS = (
    "parts_generation",
    "dashboard_generation",
    "video_generation",
    "save_root_dir",
    "synced_data_dir",
    "agg_config_path",
    "edge_config_path",
    "dashboard_config_path",
)


def load_config(config_path: str) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Missing config keys in {path}: {missing}")
    return cfg


def run(cfg: dict[str, Any]) -> None:
    save_root_dir = cfg["save_root_dir"]

    if cfg["parts_generation"]:
        # Avoid mixing timestamps from previous runs into dashboard/video.
        frames_root = Path(save_root_dir) / "frames"
        if frames_root.exists():
            shutil.rmtree(frames_root)
        create_parts(
            synced_data_dir=cfg["synced_data_dir"],
            agg_config_path=cfg["agg_config_path"],
            edge_config_path=cfg["edge_config_path"],
            save_root_dir=save_root_dir,
            num_samples=cfg.get("num_samples"),
            edge_result_root_dir=cfg.get("edge_result_root_dir"),
            profile=bool(cfg.get("profile_parts", False)),
        )

    if cfg["dashboard_generation"]:
        create_dashboard(
            dashboard_config_path=cfg["dashboard_config_path"],
            save_root_dir=save_root_dir,
        )

    if cfg["video_generation"]:
        video = cfg.get("video") or {}
        if "fps" not in video or "scale" not in video:
            raise KeyError("video.fps and video.scale are required when video_generation is true")
        create_video(
            save_root_dir=save_root_dir,
            fps=int(video["fps"]),
            scale=float(video["scale"]),
        )


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run visualization pipeline from YAML")
    parser.add_argument("--config", type=str, required=True, help="Path to visualize YAML")
    return parser.parse_args()


def main() -> None:
    args = get_args()
    cfg = load_config(args.config)
    run(cfg)


if __name__ == "__main__":
    main()

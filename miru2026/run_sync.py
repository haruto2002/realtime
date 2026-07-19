#!/usr/bin/env python3
"""Sync as thin pointers: write {unix_ts}.txt with place/video/frame_num/video_path."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from edge_columnar import EdgeVideoStore

_TS_FMT = "%Y-%m-%d %H:%M:%S"
_META_FILENAME = "_meta.txt"
_SYNC_HEADER = "# sync_ptr 1\n# place edge_video frame_num video_path\n"

REQUIRED_KEYS = (
    "edge_result_root_dir",
    "timestamp_dir",
    "start_timestamp",
    "end_timestamp",
    "sync_freq_sec",
    "buffer_num",
    "output_dir",
    "remove_existing_output",
    "places",
    "video_root",
)


def _to_epoch(ts) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    return datetime.strptime(ts, _TS_FMT).timestamp()


def frame_timestamp(video_start: float, fps: float, frame_num: int) -> float:
    return video_start + (frame_num - 1) / fps


@dataclass
class VideoInfo:
    name: str
    edge_dir: str
    video_path: str
    start: float
    fps: float
    duration: float
    nframes: int = 0

    @property
    def end(self) -> float:
        return self.start + self.duration


def load_videos(
    edge_result_dir: str,
    timestamp_data: dict,
    place: str,
    video_root: str,
    start_epoch: float,
) -> list[VideoInfo]:
    """Videos sorted by name, including one before start for buffer warmup."""
    root = Path(edge_result_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Edge result directory does not exist: {edge_result_dir}")

    videos: list[VideoInfo] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        name = child.name
        if name not in timestamp_data:
            continue
        if not (child / "point.idx.bin").is_file():
            continue
        meta = timestamp_data[name]
        store = EdgeVideoStore.open(child)
        videos.append(
            VideoInfo(
                name=name,
                edge_dir=str(child),
                video_path=os.path.join(video_root, place, f"{name}.MOV"),
                start=_to_epoch(meta["creation_time"]),
                fps=float(meta["fps"]),
                duration=float(meta["duration"]),
                nframes=store.nframes,
            )
        )
    if not videos:
        return []

    start_idx = None
    for idx, v in enumerate(videos):
        if v.start >= start_epoch:
            start_idx = max(idx - 1, 0)
            break
    if start_idx is None:
        raise ValueError(
            "Start timestamp is over the last timestamp in timestamp data"
        )
    return videos[start_idx:]


def assign_sync_frames(
    videos: list[VideoInfo],
    start_epoch: float,
    end_epoch: float,
    sync_freq_sec: float,
    max_sync_gap_sec: float = 0.5,
) -> list[tuple[float, int, int]]:
    """Return list of (target, video_index, frame_num).

    Only assigns when frame_timestamp - target <= max_sync_gap_sec.
    Targets that cannot be met within the gap are skipped.
    """
    assignments: list[tuple[float, int, int]] = []
    target = start_epoch
    for vi, video in enumerate(videos):
        if target > end_epoch:
            break
        for frame_num in range(1, video.nframes + 1):
            ts = frame_timestamp(video.start, video.fps, frame_num)
            # Skip targets this frame cannot satisfy (early abort for those targets).
            while target <= end_epoch and ts > target + max_sync_gap_sec:
                target += sync_freq_sec
            if target > end_epoch or ts > end_epoch:
                return assignments
            if ts > target:
                assignments.append((target, vi, frame_num))
                target += sync_freq_sec
    return assignments


def write_meta(
    output_dir: str,
    buffer_num: int,
    sync_freq_sec: int,
    edge_result_root_dir: str,
    places: list[str],
) -> None:
    path = Path(output_dir) / _META_FILENAME
    lines = [
        "format_version: 1",
        f"buffer_num: {int(buffer_num)}",
        f"sync_freq_sec: {int(sync_freq_sec)}",
        f"edge_result_root_dir: {edge_result_root_dir}",
        "places: " + ",".join(places),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_sync(
    edge_result_root_dir: str,
    timestamp_dir: str,
    start_timestamp: str,
    end_timestamp: str,
    sync_freq_sec: int,
    buffer_num: int,
    output_dir: str,
    places: list[str],
    video_root: str,
    remove_existing_output: bool = False,
    max_sync_gap_sec: float = 0.5,
) -> None:
    out_path = Path(output_dir)
    if out_path.exists():
        if remove_existing_output:
            shutil.rmtree(out_path)
        else:
            raise FileExistsError(
                f"Output directory already exists: {output_dir} "
                "(set remove_existing_output: true to overwrite)"
            )
    out_path.mkdir(parents=True, exist_ok=True)

    start_epoch = _to_epoch(start_timestamp)
    end_epoch = _to_epoch(end_timestamp)

    # place -> list of (target, video_name, frame_num, video_path)
    place_rows: dict[str, list[tuple[float, str, int, str]]] = {}
    all_targets: set[float] = set()

    for place in places:
        edge_result_dir = os.path.join(edge_result_root_dir, place)
        timestamp_file = os.path.join(timestamp_dir, f"{place}.json")
        with open(timestamp_file, "r", encoding="utf-8") as f:
            timestamp_data = json.load(f)
        videos = load_videos(
            edge_result_dir, timestamp_data, place, video_root, start_epoch
        )
        videos = [v for v in videos if v.start <= end_epoch]
        assignments = assign_sync_frames(
            videos,
            start_epoch,
            end_epoch,
            float(sync_freq_sec),
            max_sync_gap_sec=max_sync_gap_sec,
        )
        rows: list[tuple[float, str, int, str]] = []
        for target, vi, frame_num in assignments:
            v = videos[vi]
            rows.append((target, v.name, int(frame_num), v.video_path))
            all_targets.add(target)
        place_rows[place] = rows
        print(f"{place}: {len(rows)} sync pointers")

    write_meta(
        output_dir,
        buffer_num=buffer_num,
        sync_freq_sec=sync_freq_sec,
        edge_result_root_dir=edge_result_root_dir,
        places=places,
    )

    # Index rows by timestamp for O(1) gather.
    by_ts: dict[float, list[tuple[str, str, int, str]]] = {t: [] for t in all_targets}
    for place, rows in place_rows.items():
        for target, video_name, frame_num, video_path in rows:
            by_ts[target].append((place, video_name, frame_num, video_path))

    for target in tqdm(sorted(all_targets), desc="Writing sync pointers"):
        lines = [_SYNC_HEADER]
        for place, video_name, frame_num, video_path in by_ts[target]:
            # video_path last so spaces in path are preserved via maxsplit.
            lines.append(f"{place} {video_name} {frame_num} {video_path}\n")
        out_file = out_path / f"{int(target)}.txt"
        out_file.write_text("".join(lines), encoding="utf-8")

    print(f"Wrote {len(all_targets)} sync pointer files under {output_dir}")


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
    if not cfg["places"]:
        raise ValueError(f"places must be a non-empty list in {path}")
    return cfg


def run(cfg: dict[str, Any]) -> None:
    run_sync(
        edge_result_root_dir=cfg["edge_result_root_dir"],
        timestamp_dir=cfg["timestamp_dir"],
        start_timestamp=cfg["start_timestamp"],
        end_timestamp=cfg["end_timestamp"],
        sync_freq_sec=int(cfg["sync_freq_sec"]),
        buffer_num=int(cfg["buffer_num"]),
        output_dir=cfg["output_dir"],
        places=list(cfg["places"]),
        video_root=cfg["video_root"],
        remove_existing_output=bool(cfg["remove_existing_output"]),
        max_sync_gap_sec=float(cfg.get("max_sync_gap_sec", 0.5)),
    )


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pointer-based sync: write per-timestamp place/video/frame refs"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to sync YAML")
    return parser.parse_args()


def main() -> None:
    args = get_args()
    cfg = load_config(args.config)
    run(cfg)


if __name__ == "__main__":
    main()

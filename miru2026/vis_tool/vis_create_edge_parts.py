#!/usr/bin/env python3
"""Create per-timestamp edge visualization parts from pointer sync."""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from tqdm import tqdm
from vis_tool.edge.edge_vis_generator import EdgePartsGenerator
from vis_tool.sync_txt_loader import (
    MovScheduleItem,
    SyncEdgeLoader,
    build_mov_schedules,
    list_sync_timestamp_files,
    parse_sync_meta,
)

# Match dashboard_config.yaml gap_color (BGR white).
_PLACEHOLDER_BGR = (255, 255, 255)
_DEFAULT_EDGE_HW = (1080, 1920)  # approx 8K * edge scale 0.25
_DEFAULT_WORKERS = 8


def _print_wall_summary(
    wall_s: float,
    n_ts: int,
    n_mov: int,
    workers: int,
    job_seconds: list[float],
) -> None:
    print(f"\n=== edge parts wall timing ===")
    print(f"  timestamps       {n_ts}")
    print(f"  mov_jobs         {n_mov}")
    print(f"  workers          {workers}")
    print(f"  wall             {wall_s:.2f}s  ({wall_s / max(n_ts, 1):.3f}s/ts)")
    if job_seconds:
        print(
            f"  job_sum          {sum(job_seconds):.2f}s  "
            f"(max={max(job_seconds):.2f}s  min={min(job_seconds):.2f}s)"
        )
    print(
        f"  projected_4801   ~{wall_s / max(n_ts, 1) * 4801 / 3600:.1f} h "
        f"(from wall s/ts)\n"
    )


def _placeholder(height: int, width: int) -> np.ndarray:
    return np.full((height, width, 3), _PLACEHOLDER_BGR, dtype=np.uint8)


def _ensure_edge_placeholders_for_timestamps(
    frames_root: Path,
    sync_stems: list[str],
    places: list[str],
) -> None:
    ref_img = None
    for stem in sync_stems:
        parts = frames_root / stem / "parts"
        if not parts.is_dir():
            continue
        for place in places:
            path = parts / f"edge_{place}.jpg"
            if path.is_file():
                ref_img = cv2.imread(str(path))
                if ref_img is not None:
                    break
        if ref_img is not None:
            break
    if ref_img is None:
        h, w = _DEFAULT_EDGE_HW
    else:
        h, w = int(ref_img.shape[0]), int(ref_img.shape[1])
    blank = _placeholder(h, w)
    for stem in sync_stems:
        save_dir = frames_root / stem / "parts"
        save_dir.mkdir(parents=True, exist_ok=True)
        for place in places:
            edge_path = save_dir / f"edge_{place}.jpg"
            if not edge_path.is_file():
                cv2.imwrite(str(edge_path), blank)


def _process_mov_schedule(
    schedule: list[MovScheduleItem],
    edge_config_path: str,
    edge_root: str,
    buffer_num: int,
    frames_root: Path,
) -> float:
    """Process one MOV's timestamps in frame order. Returns wall seconds."""
    t0 = time.perf_counter()
    loader = SyncEdgeLoader(edge_root, buffer_num=buffer_num)
    generator = EdgePartsGenerator(edge_config_path)
    try:
        for item in schedule:
            window = loader.load_place_window(
                item.place,
                item.edge_video,
                item.frame_num,
                item.video_path,
            )
            edge_img = generator.generate_parts_from_arrays(
                window.video_path,
                window.frame_num,
                window.points,
                window.bboxes,
            )
            save_dir = frames_root / item.ts_stem / "parts"
            save_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_dir / f"edge_{item.place}.jpg"), edge_img)
    finally:
        generator.close()
    return time.perf_counter() - t0


def create_edge_parts(
    synced_data_dir: str,
    edge_config_path: str,
    save_root_dir: str,
    num_samples: int | None = None,
    edge_result_root_dir: str | None = None,
    profile: bool = False,
    workers: int = _DEFAULT_WORKERS,
) -> None:
    data_dir = Path(synced_data_dir)
    meta = parse_sync_meta(data_dir)
    buffer_num = int(meta.get("buffer_num", 30))
    edge_root = edge_result_root_dir or meta.get("edge_result_root_dir")
    if not edge_root:
        raise KeyError(
            "edge_result_root_dir is required (vis config or sync _meta.txt)"
        )

    sync_files = list_sync_timestamp_files(data_dir)
    if not sync_files:
        raise FileNotFoundError(f"No sync pointer txt files under {data_dir}")
    if num_samples is not None:
        sync_files = sync_files[:num_samples]

    places = list(meta.get("places") or [])
    frames_root = Path(save_root_dir) / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    schedules = build_mov_schedules(sync_files)
    if not places:
        places = sorted({key[0] for key in schedules})

    n_workers = max(1, int(workers))
    job_list = list(schedules.values())
    wall0 = time.perf_counter()
    job_seconds: list[float] = []

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [
            pool.submit(
                _process_mov_schedule,
                schedule,
                edge_config_path,
                str(edge_root),
                buffer_num,
                frames_root,
            )
            for schedule in job_list
        ]
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"Edge parts (MOV x{n_workers})",
        ):
            job_seconds.append(fut.result())

    sync_stems = [p.stem for p in sync_files]
    _ensure_edge_placeholders_for_timestamps(frames_root, sync_stems, places)

    if profile:
        _print_wall_summary(
            wall_s=time.perf_counter() - wall0,
            n_ts=len(sync_files),
            n_mov=len(job_list),
            workers=n_workers,
            job_seconds=job_seconds,
        )


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create edge visualization parts")
    parser.add_argument(
        "--synced_data_dir", type=str, default="miru2026/data/tmp_synced"
    )
    parser.add_argument(
        "--edge_config_path",
        type=str,
        default="miru2026/vis_tool/config/edge_vis_config.yaml",
    )
    parser.add_argument("--save_root_dir", type=str, default="miru2026/data/tmp_vis")
    parser.add_argument(
        "--edge_result_root_dir",
        type=str,
        default=None,
        help="Columnar edge root (overrides sync _meta.txt)",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="If set, only process the first N synced files",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=_DEFAULT_WORKERS,
        help="Max concurrent MOV workers (default: 8)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Print wall-clock timing summary",
    )
    return parser.parse_args()


def main() -> None:
    args = get_args()
    create_edge_parts(
        synced_data_dir=args.synced_data_dir,
        edge_config_path=args.edge_config_path,
        save_root_dir=args.save_root_dir,
        num_samples=args.num_samples,
        edge_result_root_dir=args.edge_result_root_dir,
        profile=args.profile,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

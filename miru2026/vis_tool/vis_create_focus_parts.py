#!/usr/bin/env python3
"""Create focus overlays and top-K patches from crs maps + base images."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from tqdm import tqdm
from vis_tool.aggregation.agg_vis_generator import FocusPartsGenerator
from vis_tool.aggregation.components.focus import FocusAreaCandidate
from vis_tool.sync_txt_loader import (
    SyncEdgeLoader,
    list_sync_timestamp_files,
    parse_sync_meta,
)

_PLACEHOLDER_BGR = (255, 255, 255)
_DEFAULT_WORKERS = 8

_WORKER: dict = {}


def _placeholder(height: int, width: int) -> np.ndarray:
    return np.full((height, width, 3), _PLACEHOLDER_BGR, dtype=np.uint8)


def _list_ts_dirs(frames_root: Path, num_samples: int | None) -> list[Path]:
    dirs = sorted(
        p
        for p in frames_root.iterdir()
        if p.is_dir()
        and p.name.isdigit()
        and (p / "parts" / "trajectory_base.jpg").is_file()
    )
    if num_samples is not None:
        dirs = dirs[:num_samples]
    return dirs


def _load_present_and_crs(
    parts: Path, places: list[str]
) -> tuple[set[str], dict[str, np.ndarray]]:
    present = set(places)
    metrics_path = parts / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        present = set(metrics.get("present_places") or places)

    crs_map_dict: dict[str, np.ndarray] = {}
    for place in places:
        if place not in present:
            continue
        crs_path = parts / f"crs_{place}.npy"
        if crs_path.is_file():
            crs_map_dict[place] = np.load(str(crs_path))
    return present, crs_map_dict


def _ensure_top_placeholders_for_timestamps(
    frames_root: Path,
    ts_stems: list[str],
    top_k: int,
) -> None:
    """Fill missing top01..top0K with blank images (same pattern as edge parts)."""
    ref_img = None
    for stem in ts_stems:
        parts = frames_root / stem / "parts"
        if not parts.is_dir():
            continue
        for i in range(1, top_k + 1):
            path = parts / f"top{i:02d}.jpg"
            if path.is_file():
                ref_img = cv2.imread(str(path))
                if ref_img is not None:
                    break
        if ref_img is not None:
            break
    if ref_img is None:
        h, w = 525, 525
    else:
        h, w = int(ref_img.shape[0]), int(ref_img.shape[1])
    blank = _placeholder(h, w)
    for stem in ts_stems:
        parts = frames_root / stem / "parts"
        if not parts.is_dir():
            continue
        for i in range(1, top_k + 1):
            top_path = parts / f"top{i:02d}.jpg"
            if not top_path.is_file():
                cv2.imwrite(str(top_path), blank)


def _precompute_focus_schedule(
    ts_dirs: list[Path],
    places: list[str],
    focus_gen: FocusPartsGenerator,
) -> list[list[tuple[str, int, int, float]]]:
    """Compute focus areas for every timestamp from full-window crs accumulation.

    Returns picklable tuples (place, y, x, score) per timestamp. Selection follows
    the same rule as FocusPartsGenerator.process_timestamp (update when
    frame_num % update_frequency == 1).
    """
    freq = int(focus_gen.focus_area_update_frequency)
    selector = focus_gen.focus_area_selector
    accumulated: dict[str, np.ndarray] = {}
    current_focus: list[FocusAreaCandidate] = []
    schedule: list[list[tuple[str, int, int, float]]] = []

    for i, ts_dir in enumerate(tqdm(ts_dirs, desc="Focus select")):
        frame_num = i + 1
        parts = ts_dir / "parts"
        present, crs_map_dict = _load_present_and_crs(parts, places)

        for place, crs_map in crs_map_dict.items():
            if place not in accumulated:
                accumulated[place] = crs_map.copy()
            else:
                accumulated[place] = accumulated[place] + crs_map

        if frame_num % freq == 1:
            candidate_maps = {
                place: risk_map
                for place, risk_map in accumulated.items()
                if place in present
            }
            current_focus = selector.select_topk(candidate_maps)
            accumulated = {}

        schedule.append(
            [(fa.place, int(fa.y), int(fa.x), float(fa.score)) for fa in current_focus]
        )

    return schedule


def _init_draw_worker(
    agg_config_path: str, edge_root: str, buffer_num: int
) -> None:
    _WORKER["gen"] = FocusPartsGenerator(agg_config_path)
    _WORKER["loader"] = SyncEdgeLoader(edge_root, buffer_num=buffer_num)
    _WORKER["places"] = list(_WORKER["gen"].places)


def _draw_one_timestamp(
    payload: tuple[str, str, list[tuple[str, int, int, float]]],
) -> str:
    ts_dir_s, sync_file_s, focus_tuples = payload
    ts_dir = Path(ts_dir_s)
    parts = ts_dir / "parts"
    focus_gen: FocusPartsGenerator = _WORKER["gen"]
    loader: SyncEdgeLoader = _WORKER["loader"]
    places: list[str] = _WORKER["places"]

    present, _crs = _load_present_and_crs(parts, places)
    focus_areas = [
        FocusAreaCandidate(place=p, y=y, x=x, score=s)
        for p, y, x, s in focus_tuples
        if p in present
    ]

    trajectory_base = cv2.imread(str(parts / "trajectory_base.jpg"))
    if trajectory_base is None:
        raise ValueError(f"Failed to read {parts / 'trajectory_base.jpg'}")

    heatmap_base_dict: dict[str, np.ndarray] = {}
    for place in present:
        hm = cv2.imread(str(parts / f"heatmap_base_{place}.jpg"))
        if hm is None:
            raise ValueError(f"Failed to read heatmap_base_{place}.jpg")
        heatmap_base_dict[place] = hm

    windows = loader.load_timestamp_file(Path(sync_file_s))
    array_input = {
        place: (w.points, w.bboxes)
        for place, w in windows.items()
        if place in present
    }
    track_data_dict = focus_gen.track_preparer.set_track_data_from_arrays(array_input)

    trajectory_img, heatmap_img_dict, focus_area_outputs = (
        focus_gen.draw_with_focus_areas(
            focus_areas,
            trajectory_base,
            heatmap_base_dict,
            track_data_dict,
            present_places=present,
        )
    )

    cv2.imwrite(str(parts / "trajectory_img.jpg"), trajectory_img)
    for place, img in heatmap_img_dict.items():
        cv2.imwrite(str(parts / f"heatmap_img_{place}.jpg"), img)
    for place in places:
        hm_path = parts / f"heatmap_img_{place}.jpg"
        if not hm_path.is_file():
            base = parts / f"heatmap_base_{place}.jpg"
            if base.is_file():
                img = cv2.imread(str(base))
                cv2.imwrite(
                    str(hm_path),
                    img if img is not None else _placeholder(256, 256),
                )
            else:
                cv2.imwrite(str(hm_path), _placeholder(256, 256))

    for old in parts.glob("top*.jpg"):
        old.unlink()
    for i, (_place, focus_img, _score) in enumerate(focus_area_outputs):
        cv2.imwrite(str(parts / f"top{i + 1:02d}.jpg"), focus_img)

    return ts_dir.name


def create_focus_parts(
    synced_data_dir: str,
    agg_config_path: str,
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

    frames_root = Path(save_root_dir) / "frames"
    ts_dirs = _list_ts_dirs(frames_root, num_samples)
    if not ts_dirs:
        raise FileNotFoundError(
            f"No trajectory_base.jpg under {frames_root} (run agg_parts first)"
        )

    sync_by_stem = {p.stem: p for p in list_sync_timestamp_files(data_dir)}
    for ts_dir in ts_dirs:
        if ts_dir.name not in sync_by_stem:
            raise FileNotFoundError(f"No sync pointer for timestamp {ts_dir.name}")

    wall0 = time.perf_counter()
    focus_gen = FocusPartsGenerator(agg_config_path)
    places = list(focus_gen.places)
    schedule = _precompute_focus_schedule(ts_dirs, places, focus_gen)
    t_select = time.perf_counter() - wall0

    payloads = [
        (str(ts_dir), str(sync_by_stem[ts_dir.name]), schedule[i])
        for i, ts_dir in enumerate(ts_dirs)
    ]
    n_workers = max(1, int(workers))
    t_draw0 = time.perf_counter()

    if n_workers == 1:
        _init_draw_worker(agg_config_path, str(edge_root), buffer_num)
        for payload in tqdm(payloads, desc="Focus draw"):
            _draw_one_timestamp(payload)
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_draw_worker,
            initargs=(agg_config_path, str(edge_root), buffer_num),
        ) as pool:
            futures = [pool.submit(_draw_one_timestamp, p) for p in payloads]
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Focus draw (ts x{n_workers})",
            ):
                fut.result()

    top_k = int(focus_gen.config.focus.top_k)
    _ensure_top_placeholders_for_timestamps(
        frames_root, [p.name for p in ts_dirs], top_k
    )

    if profile:
        n = len(ts_dirs)
        wall = time.perf_counter() - wall0
        draw_s = time.perf_counter() - t_draw0
        print(f"\n=== focus parts wall timing ===")
        print(f"  timestamps  {n}")
        print(f"  workers     {n_workers}")
        print(f"  select      {t_select:.2f}s")
        print(f"  draw        {draw_s:.2f}s  ({draw_s / max(n, 1):.3f}s/ts)")
        print(f"  wall        {wall:.2f}s  ({wall / max(n, 1):.3f}s/ts)")
        print(f"  projected_4801  ~{wall / max(n, 1) * 4801 / 3600:.1f} h\n")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create focus visualization parts")
    parser.add_argument(
        "--synced_data_dir", type=str, default="miru2026/data/tmp_synced"
    )
    parser.add_argument(
        "--agg_config_path",
        type=str,
        default="miru2026/vis_tool/config/agg_vis_config.yaml",
    )
    parser.add_argument("--save_root_dir", type=str, default="miru2026/data/tmp_vis")
    parser.add_argument("--edge_result_root_dir", type=str, default=None)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--workers", type=int, default=_DEFAULT_WORKERS)
    parser.add_argument("--profile", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = get_args()
    create_focus_parts(
        synced_data_dir=args.synced_data_dir,
        agg_config_path=args.agg_config_path,
        save_root_dir=args.save_root_dir,
        num_samples=args.num_samples,
        edge_result_root_dir=args.edge_result_root_dir,
        profile=args.profile,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

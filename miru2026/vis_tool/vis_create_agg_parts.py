#!/usr/bin/env python3
"""Create per-timestamp core aggregation parts (trajectory/risk/heatmap/crs/metrics)."""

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
from vis_tool.aggregation.agg_vis_generator import AggPartsGenerator
from vis_tool.sync_txt_loader import (
    SyncEdgeLoader,
    list_sync_timestamp_files,
    parse_sync_meta,
)

_PLACEHOLDER_BGR = (255, 255, 255)
_DEFAULT_WORKERS = 8

# Per-process state for ProcessPool workers.
_WORKER: dict = {}


def _print_wall_summary(wall_s: float, n_ts: int, workers: int) -> None:
    print(f"\n=== agg parts wall timing ===")
    print(f"  timestamps  {n_ts}")
    print(f"  workers     {workers}")
    print(f"  wall        {wall_s:.2f}s  ({wall_s / max(n_ts, 1):.3f}s/ts)")
    print(
        f"  projected_4801  ~{wall_s / max(n_ts, 1) * 4801 / 3600:.1f} h "
        f"(from wall s/ts)\n"
    )


def _placeholder(height: int, width: int) -> np.ndarray:
    return np.full((height, width, 3), _PLACEHOLDER_BGR, dtype=np.uint8)


def _is_pointer_sync_dir(data_dir: Path) -> bool:
    meta = data_dir / "_meta.txt"
    if meta.is_file():
        return True
    txts = list_sync_timestamp_files(data_dir)
    jsons = list(data_dir.glob("*.json"))
    return bool(txts) and not jsons


def _write_core_outputs(
    save_dir: Path,
    places: list[str],
    timestamp: float,
    trajectory_img: np.ndarray,
    heatmap_img_dict: dict[str, np.ndarray],
    crs_map_dict: dict[str, np.ndarray],
    num_people_dict: dict[str, int],
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_dir / "trajectory_base.jpg"), trajectory_img)
    for place, heatmap_img in heatmap_img_dict.items():
        cv2.imwrite(str(save_dir / f"heatmap_base_{place}.jpg"), heatmap_img)
        np.save(str(save_dir / f"crs_{place}.npy"), crs_map_dict[place])

    # Placeholders for missing places (heatmap/crs).
    ref_hm = next(iter(heatmap_img_dict.values()), None)
    hm_h, hm_w = (256, 256) if ref_hm is None else ref_hm.shape[:2]
    for place in places:
        hm_path = save_dir / f"heatmap_base_{place}.jpg"
        if not hm_path.is_file():
            cv2.imwrite(str(hm_path), _placeholder(hm_h, hm_w))
        crs_path = save_dir / f"crs_{place}.npy"
        if not crs_path.is_file():
            np.save(str(crs_path), np.zeros((1, 1), dtype=np.float64))

    metrics = {
        "timestamp": float(timestamp),
        "num_people": {p: int(num_people_dict.get(p, 0)) for p in places},
        "risk_sum": {
            p: float(np.sum(crs_map_dict[p])) if p in crs_map_dict else 0.0
            for p in places
        },
        "present_places": sorted(crs_map_dict.keys()),
    }
    (save_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _init_worker(agg_config_path: str, edge_root: str, buffer_num: int) -> None:
    _WORKER["generator"] = AggPartsGenerator(agg_config_path)
    _WORKER["loader"] = SyncEdgeLoader(edge_root, buffer_num=buffer_num)
    _WORKER["places"] = list(_WORKER["generator"].places)


def _process_sync_file(payload: tuple[str, str]) -> str:
    sync_file_s, frames_root_s = payload
    sync_file = Path(sync_file_s)
    frames_root = Path(frames_root_s)
    generator: AggPartsGenerator = _WORKER["generator"]
    loader: SyncEdgeLoader = _WORKER["loader"]
    places: list[str] = _WORKER["places"]

    windows = loader.load_timestamp_file(sync_file)
    timestamp = float(sync_file.stem)
    trajectory_img, heatmap_img_dict, crs_map_dict, num_people_dict = (
        generator.generate_core_from_windows(windows)
    )
    save_dir = frames_root / sync_file.stem / "parts"
    _write_core_outputs(
        save_dir,
        places,
        timestamp,
        trajectory_img,
        heatmap_img_dict,
        crs_map_dict,
        num_people_dict,
    )
    return sync_file.stem


def create_agg_parts(
    synced_data_dir: str,
    agg_config_path: str,
    save_root_dir: str,
    num_samples: int | None = None,
    edge_result_root_dir: str | None = None,
    profile: bool = False,
    workers: int = _DEFAULT_WORKERS,
) -> None:
    frames_root = Path(save_root_dir) / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)
    data_dir = Path(synced_data_dir)

    if not _is_pointer_sync_dir(data_dir):
        _create_agg_parts_from_json(
            data_dir=data_dir,
            agg_config_path=agg_config_path,
            frames_root=frames_root,
            num_samples=num_samples,
        )
        return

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

    n_workers = max(1, int(workers))
    payloads = [(str(p), str(frames_root)) for p in sync_files]
    wall0 = time.perf_counter()

    if n_workers == 1:
        _init_worker(agg_config_path, str(edge_root), buffer_num)
        for payload in tqdm(payloads, desc="Agg parts"):
            _process_sync_file(payload)
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(agg_config_path, str(edge_root), buffer_num),
        ) as pool:
            futures = [pool.submit(_process_sync_file, payload) for payload in payloads]
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Agg parts (ts x{n_workers})",
            ):
                fut.result()

    if profile:
        _print_wall_summary(
            wall_s=time.perf_counter() - wall0,
            n_ts=len(sync_files),
            workers=n_workers,
        )


def _create_agg_parts_from_json(
    data_dir: Path,
    agg_config_path: str,
    frames_root: Path,
    num_samples: int | None,
) -> None:
    generator = AggPartsGenerator(agg_config_path)
    json_files = sorted(p for p in data_dir.glob("*.json") if p.name != "_meta.json")
    if not json_files:
        raise FileNotFoundError(f"No json files under {data_dir}")
    if num_samples is not None:
        json_files = json_files[:num_samples]
    for json_file in tqdm(json_files, desc="Agg parts"):
        with json_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        timestamp = float(json_file.stem)
        trajectory_img, heatmap_img_dict, crs_map_dict, num_people_dict = (
            generator.generate_core_from_json_data(data)
        )
        _write_core_outputs(
            frames_root / json_file.stem / "parts",
            list(generator.places),
            timestamp,
            trajectory_img,
            heatmap_img_dict,
            crs_map_dict,
            num_people_dict,
        )


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create core aggregation parts")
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
    create_agg_parts(
        synced_data_dir=args.synced_data_dir,
        agg_config_path=args.agg_config_path,
        save_root_dir=args.save_root_dir,
        num_samples=args.num_samples,
        edge_result_root_dir=args.edge_result_root_dir,
        profile=args.profile,
        workers=args.workers,
    )


if __name__ == "__main__":
    # Required for some platforms with ProcessPoolExecutor spawn.
    main()

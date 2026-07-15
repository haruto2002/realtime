#!/usr/bin/env python3
"""Create per-timestamp visualization parts from pointer sync + columnar edge."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from tqdm import tqdm
from vis_tool.aggregation.agg_vis_generator import AggPartsGenerator
from vis_tool.edge.edge_vis_generator import EdgePartsGenerator
from vis_tool.sync_txt_loader import (
    SyncEdgeLoader,
    list_sync_timestamp_files,
    parse_sync_meta,
)


def _print_profile_summary(totals: dict[str, float], n: int) -> None:
    if n <= 0:
        return
    order = [
        "load",
        "agg_track",
        "agg_trajectory",
        "agg_risk",
        "agg_heatmap",
        "agg_graph",
        "agg_focus",
        "edge_video",
        "edge_draw",
        "imwrite",
        "other",
        "total",
    ]
    print(f"\n=== parts timing summary (n={n}) ===")
    total = totals.get("total", sum(v for k, v in totals.items() if k != "total"))
    for key in order:
        if key not in totals:
            continue
        sec = totals[key]
        avg = sec / n
        pct = 100.0 * sec / total if total > 0 else 0.0
        print(f"  {key:16s}  sum={sec:8.2f}s  avg={avg:7.3f}s/ts  ({pct:5.1f}%)")
    extras = [k for k in totals if k not in order]
    for key in sorted(extras):
        sec = totals[key]
        print(f"  {key:16s}  sum={sec:8.2f}s  avg={sec / n:7.3f}s/ts")
    print(
        f"  {'projected_4801':16s}  ~{totals.get('total', total) / n * 4801 / 3600:.1f} h "
        f"(from avg total)\n"
    )

# Match dashboard_config.yaml gap_color (BGR white).
_PLACEHOLDER_BGR = (255, 255, 255)
_DEFAULT_EDGE_HW = (1080, 1920)  # approx 8K * edge scale 0.25
_DEFAULT_GRAPH_HW = (1080, 1920)


def _placeholder(height: int, width: int) -> np.ndarray:
    return np.full((height, width, 3), _PLACEHOLDER_BGR, dtype=np.uint8)


def _ref_shape(
    images: dict[str, np.ndarray], default_hw: tuple[int, int]
) -> tuple[int, int]:
    for img in images.values():
        if img is not None and getattr(img, "size", 0) > 0:
            return int(img.shape[0]), int(img.shape[1])
    return default_hw


def _ensure_place_parts(
    save_dir: Path,
    places: list[str],
    heatmap_img_dict: dict[str, np.ndarray],
    graph_img_dict: dict[str, np.ndarray],
    edge_img_dict: dict[str, np.ndarray],
    place_crop_shapes: dict[str, tuple[int, int]],
) -> None:
    """Write gap-color placeholders for places missing from this timestamp."""
    hm_h, hm_w = _ref_shape(heatmap_img_dict, (256, 256))
    graph_h, graph_w = _ref_shape(graph_img_dict, _DEFAULT_GRAPH_HW)
    edge_h, edge_w = _ref_shape(edge_img_dict, _DEFAULT_EDGE_HW)

    for place in places:
        heatmap_path = save_dir / f"heatmap_img_{place}.jpg"
        if not heatmap_path.is_file():
            h, w = place_crop_shapes.get(place, (hm_h, hm_w))
            cv2.imwrite(str(heatmap_path), _placeholder(h, w))

        graph_path = save_dir / f"graph_{place}.jpg"
        if not graph_path.is_file():
            cv2.imwrite(str(graph_path), _placeholder(graph_h, graph_w))

        edge_path = save_dir / f"edge_{place}.jpg"
        if not edge_path.is_file():
            cv2.imwrite(str(edge_path), _placeholder(edge_h, edge_w))


def _is_pointer_sync_dir(data_dir: Path) -> bool:
    meta = data_dir / "_meta.txt"
    if meta.is_file():
        return True
    # Heuristic: numeric .txt sync pointers without JSON.
    txts = list_sync_timestamp_files(data_dir)
    jsons = list(data_dir.glob("*.json"))
    return bool(txts) and not jsons


def create_parts(
    synced_data_dir: str,
    agg_config_path: str,
    edge_config_path: str,
    save_root_dir: str,
    num_samples: int | None = None,
    edge_result_root_dir: str | None = None,
    profile: bool = False,
) -> None:
    generator = AggPartsGenerator(agg_config_path)
    edge_generator = EdgePartsGenerator(edge_config_path)

    frames_root = Path(save_root_dir) / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    data_dir = Path(synced_data_dir)
    if _is_pointer_sync_dir(data_dir):
        create_parts_from_pointers(
            data_dir=data_dir,
            generator=generator,
            edge_generator=edge_generator,
            frames_root=frames_root,
            num_samples=num_samples,
            edge_result_root_dir=edge_result_root_dir,
            profile=profile,
        )
        return

    create_parts_from_json(
        data_dir=data_dir,
        generator=generator,
        edge_generator=edge_generator,
        frames_root=frames_root,
        num_samples=num_samples,
    )


def create_parts_from_pointers(
    data_dir: Path,
    generator: AggPartsGenerator,
    edge_generator: EdgePartsGenerator,
    frames_root: Path,
    num_samples: int | None,
    edge_result_root_dir: str | None,
    profile: bool = False,
) -> None:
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

    loader = SyncEdgeLoader(edge_root, buffer_num=buffer_num)
    totals: dict[str, float] = {}
    n_done = 0
    for sync_file in tqdm(sync_files, desc="Visualizing all data"):
        t_all = time.perf_counter()
        step: dict[str, float] = {} if profile else None

        t0 = time.perf_counter()
        windows = loader.load_timestamp_file(sync_file)
        if step is not None:
            step["load"] = time.perf_counter() - t0

        file_name = sync_file.stem
        timestamp = float(file_name)
        trajectory_img, heatmap_img_dict, focus_area_outputs, graph_img_dict = (
            generator.generate_parts_from_windows(windows, timestamp, profile=step)
        )

        edge_img_dict: dict[str, np.ndarray] = {}
        for place, window in windows.items():
            edge_img = edge_generator.generate_parts_from_arrays(
                window.video_path,
                window.frame_num,
                window.points,
                window.bboxes,
                profile=step,
            )
            edge_img_dict[place] = edge_img

        t0 = time.perf_counter()
        save_dir = frames_root / f"{file_name}" / "parts"
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(f"{save_dir}/trajectory_img.jpg", trajectory_img)
        for place, heatmap_img in heatmap_img_dict.items():
            cv2.imwrite(f"{save_dir}/heatmap_img_{place}.jpg", heatmap_img)
        for i, (place, focus_areas_img, score) in enumerate(focus_area_outputs):
            cv2.imwrite(f"{save_dir}/top{i + 1:02d}.jpg", focus_areas_img)
        for place, graph_img in graph_img_dict.items():
            cv2.imwrite(f"{save_dir}/graph_{place}.jpg", graph_img)
        for place, edge_img in edge_img_dict.items():
            cv2.imwrite(f"{save_dir}/edge_{place}.jpg", edge_img)

        place_crop_shapes = {
            place: (int(img.shape[0]), int(img.shape[1]))
            for place, img in generator.trajectory_displayer.crop_places(
                trajectory_img
            ).items()
        }
        _ensure_place_parts(
            save_dir,
            places=list(generator.places),
            heatmap_img_dict=heatmap_img_dict,
            graph_img_dict=graph_img_dict,
            edge_img_dict=edge_img_dict,
            place_crop_shapes=place_crop_shapes,
        )
        if step is not None:
            step["imwrite"] = time.perf_counter() - t0
            step["total"] = time.perf_counter() - t_all
            known = sum(v for k, v in step.items() if k != "total")
            step["other"] = max(0.0, step["total"] - known)
            for k, v in step.items():
                totals[k] = totals.get(k, 0.0) + v
            n_done += 1

    if profile and n_done:
        _print_profile_summary(totals, n_done)


def create_parts_from_json(
    data_dir: Path,
    generator: AggPartsGenerator,
    edge_generator: EdgePartsGenerator,
    frames_root: Path,
    num_samples: int | None,
) -> None:
    """Legacy path: per-timestamp JSON with embedded frames."""
    json_files = sorted(p for p in data_dir.glob("*.json") if p.name != "_meta.json")
    if not json_files:
        raise FileNotFoundError(f"No json files under {data_dir}")
    if num_samples is not None:
        json_files = json_files[:num_samples]
    for json_file in tqdm(json_files, desc="Visualizing all data"):
        with json_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        file_name = json_file.stem
        timestamp = float(file_name)
        trajectory_img, heatmap_img_dict, focus_area_outputs, graph_img_dict = (
            generator.generate_parts(data, timestamp)
        )
        save_dir = frames_root / f"{file_name}" / "parts"
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(f"{save_dir}/trajectory_img.jpg", trajectory_img)
        for place, heatmap_img in heatmap_img_dict.items():
            cv2.imwrite(f"{save_dir}/heatmap_img_{place}.jpg", heatmap_img)
        for i, (place, focus_areas_img, score) in enumerate(focus_area_outputs):
            cv2.imwrite(f"{save_dir}/top{i + 1:02d}.jpg", focus_areas_img)
        for place, graph_img in graph_img_dict.items():
            cv2.imwrite(f"{save_dir}/graph_{place}.jpg", graph_img)

        edge_img_dict: dict[str, np.ndarray] = {}
        for place, place_data in data.items():
            if not (isinstance(place_data, dict) and "frames" in place_data):
                continue
            edge_img = edge_generator.generate_parts(
                place_data["video_path"],
                place_data["frame_num"],
                place_data["frames"],
            )
            edge_img_dict[place] = edge_img
            cv2.imwrite(f"{save_dir}/edge_{place}.jpg", edge_img)

        place_crop_shapes = {
            place: (int(img.shape[0]), int(img.shape[1]))
            for place, img in generator.trajectory_displayer.crop_places(
                trajectory_img
            ).items()
        }
        _ensure_place_parts(
            save_dir,
            places=list(generator.places),
            heatmap_img_dict=heatmap_img_dict,
            graph_img_dict=graph_img_dict,
            edge_img_dict=edge_img_dict,
            place_crop_shapes=place_crop_shapes,
        )


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--synced_data_dir", type=str, default="miru2026/data/tmp_synced"
    )
    parser.add_argument(
        "--agg_config_path",
        type=str,
        default="miru2026/vis_tool/config/agg_vis_config.yaml",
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
        "--profile",
        action="store_true",
        help="Print per-stage timing summary for parts generation",
    )
    return parser.parse_args()


def main() -> None:
    args = get_args()
    create_parts(
        args.synced_data_dir,
        args.agg_config_path,
        args.edge_config_path,
        args.save_root_dir,
        args.num_samples,
        edge_result_root_dir=args.edge_result_root_dir,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create per-timestamp visualization parts from synced JSON."""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from tqdm import tqdm
from vis_tool.aggregation.agg_vis_generator import AggPartsGenerator
from vis_tool.edge.edge_vis_generator import EdgePartsGenerator

# Match dashboard_config.yaml gap_color (BGR white).
_PLACEHOLDER_BGR = (255, 255, 255)
_DEFAULT_EDGE_HW = (1080, 1920)  # approx 8K * edge scale 0.25
_DEFAULT_GRAPH_HW = (1080, 1920)
_META_FILENAME = "_meta.json"
_DEFAULT_BUFFER_NUM = 30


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


def _load_sync_meta(data_dir: Path) -> dict:
    meta_path = data_dir / _META_FILENAME
    if not meta_path.is_file():
        return {"buffer_num": _DEFAULT_BUFFER_NUM, "slim_json": False}
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        return {"buffer_num": _DEFAULT_BUFFER_NUM, "slim_json": False}
    meta.setdefault("buffer_num", _DEFAULT_BUFFER_NUM)
    meta.setdefault("slim_json", False)
    return meta


def _expand_slim_frames(
    data: dict,
    buffers: dict[str, deque],
    buffer_num: int,
    slim_json: bool,
) -> dict:
    """Rebuild per-place frame buffers for slim synced JSON.

    Legacy full-buffer JSON (frames length > 1, or slim_json=false) is left as-is,
    while the rolling state is refreshed from the embedded window.
    Missing places clear their rolling buffer so a later reappearance starts fresh.
    """
    seen_places: set[str] = set()
    for place, place_data in data.items():
        if not (isinstance(place_data, dict) and "frames" in place_data):
            continue
        seen_places.add(place)
        frames = place_data["frames"]
        if not isinstance(frames, list) or not frames:
            continue

        if place not in buffers:
            buffers[place] = deque(maxlen=buffer_num)

        # Full embedded buffer (legacy / slim_json=false): use as-is.
        if (not slim_json) or len(frames) > 1:
            buffers[place].clear()
            buffers[place].extend(frames)
            place_data["frames"] = list(buffers[place])
            continue

        # Slim: append the latest frame(s) into the rolling window.
        for frame in frames:
            buffers[place].append(frame)
        place_data["frames"] = list(buffers[place])

    for place in list(buffers.keys()):
        if place not in seen_places:
            del buffers[place]
    return data


def create_parts(
    synced_data_dir: str,
    agg_config_path: str,
    edge_config_path: str,
    save_root_dir: str,
    num_samples: int | None = None,
) -> None:
    generator = AggPartsGenerator(agg_config_path)
    edge_generator = EdgePartsGenerator(edge_config_path)

    frames_root = Path(save_root_dir) / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    data_dir = Path(synced_data_dir)
    meta = _load_sync_meta(data_dir)
    buffer_num = int(meta.get("buffer_num", _DEFAULT_BUFFER_NUM))
    slim_json = bool(meta.get("slim_json", False))
    place_buffers: dict[str, deque] = {}

    json_files = sorted(
        p for p in data_dir.glob("*.json") if p.name != _META_FILENAME
    )
    if not json_files:
        raise FileNotFoundError(f"No json files under {data_dir}")
    if num_samples is not None:
        json_files = json_files[:num_samples]
    for json_file in tqdm(json_files, desc="Visualizing all data"):
        with json_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        data = _expand_slim_frames(data, place_buffers, buffer_num, slim_json)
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
        "--num_samples",
        type=int,
        default=None,
        help="If set, only process the first N synced json files",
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
    )


if __name__ == "__main__":
    main()

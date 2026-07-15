from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent / "miru2026"))

from vis_tool.aggregation.agg_vis_generator import load_agg_vis_config
from vis_tool.aggregation.components.risk import CrowdRiskScore
from vis_tool.aggregation.components.risk_vis import HeatmapDisplayer
from vis_tool.aggregation.components.trajectory import MapDisplayer
from vis_tool.aggregation.components.utils import (
    TrackPreparer,
    load_ground_region,
    load_map_config,
)
from vis_tool.edge.edge_vis_generator import (
    EdgeDrawConfig,
    _scale_bbox,
    _scale_points,
    build_point_tails,
    draw_bbox,
    draw_point,
    draw_point_tails,
    load_edge_draw_config,
)

from processor.components import Detector, Tracker


def setup_models(
    path2cfg: str,
    enable_point: bool = True,
    enable_bbox: bool = True,
) -> tuple[list[Detector], list[Tracker]]:
    """edge.yaml の detectors/trackers は [point, bbox] の順を想定。"""
    if not enable_point and not enable_bbox:
        raise ValueError(
            "enable_point と enable_bbox の少なくとも一方を True にしてください"
        )
    cfg = OmegaConf.load(path2cfg)
    detectors: list[Detector] = []
    trackers: list[Tracker] = []
    # index 0: point (P2P), index 1: bbox (YOLO)
    if enable_point:
        detectors.append(instantiate(cfg.detectors[0]))
        trackers.append(instantiate(cfg.trackers[0]))
    if enable_bbox:
        detectors.append(instantiate(cfg.detectors[1]))
        trackers.append(instantiate(cfg.trackers[1]))
    return detectors, trackers


def convert_tracks_to_objects(tracks) -> dict:
    objects = {"point": [], "bbox": []}
    for track_type, track_list in tracks:
        if track_type == "point":
            for track in track_list:
                x, y = track.point
                objects["point"].append(
                    {"id": int(track.track_id), "x": float(x), "y": float(y)}
                )
        elif track_type == "bbox":
            for track in track_list:
                x1, y1, x2, y2 = track.tlbr
                objects["bbox"].append(
                    {
                        "id": int(track.track_id),
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                    }
                )
        else:
            raise ValueError(f"Invalid track type: {track_type}")
    return objects


def filter_points_outside_bboxes(objects: dict) -> dict:
    """Drop points that lie inside any bbox (inclusive bounds). Bboxes unchanged."""
    bboxes = objects.get("bbox", [])
    points = objects.get("point", [])
    if not bboxes or not points:
        return objects

    filtered_points = []
    for p in points:
        x, y = p["x"], p["y"]
        inside = False
        for b in bboxes:
            if b["x1"] <= x <= b["x2"] and b["y1"] <= y <= b["y2"]:
                inside = True
                break
        if not inside:
            filtered_points.append(p)

    return {"point": filtered_points, "bbox": bboxes}


def filter_point_dets_outside_bboxes(
    point_dets: np.ndarray, bbox_dets: np.ndarray
) -> np.ndarray:
    """Drop point detections whose (x, y) lie inside any bbox."""
    if len(point_dets) == 0 or len(bbox_dets) == 0:
        return point_dets
    keep = np.ones(len(point_dets), dtype=bool)
    for i, det in enumerate(point_dets):
        x, y = float(det[0]), float(det[1])
        for b in bbox_dets:
            if float(b[0]) <= x <= float(b[2]) and float(b[1]) <= y <= float(b[3]):
                keep[i] = False
                break
    return point_dets[keep]


def dets_to_dict(
    dets: list[np.ndarray], enable_point: bool, enable_bbox: bool
) -> dict:
    """Convert detector outputs to a serializable {point, bbox} dict."""
    out: dict = {"point": [], "bbox": []}
    idx = 0
    if enable_point:
        arr = dets[idx]
        idx += 1
        if arr.size:
            out["point"] = arr.tolist()
    if enable_bbox:
        arr = dets[idx]
        if arr.size:
            out["bbox"] = arr.tolist()
    return out


def process_frame(
    frame: np.ndarray,
    detectors: list[Detector],
    trackers: list[Tracker],
    enable_point: bool,
    enable_bbox: bool,
):
    dets = [detector.infer(frame) for detector in detectors]
    # detectors/trackers order is [point?, bbox?] matching setup_models
    if enable_point and enable_bbox:
        dets[0] = filter_point_dets_outside_bboxes(dets[0], dets[1])
    tracks = [
        tracker.update(tracker.convert_to_tracker_inputs(det))
        for tracker, det in zip(trackers, dets)
    ]
    return dets, tracks


def maybe_scale(image: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def get_bbox_color(label_id: int) -> tuple[int, int, int]:
    return (
        int((37 * label_id) % 255),
        int((17 * label_id) % 255),
        int((29 * label_id) % 255),
    )


def draw_dets_frame(
    frame: np.ndarray,
    dets_dict: dict,
    scale: float,
    vis_bbox: bool = True,
) -> np.ndarray:
    vis = frame.copy()
    for det in dets_dict.get("point", []):
        x, y = float(det[0]), float(det[1])
        cv2.circle(vis, (int(x), int(y)), 15, (0, 0, 255), -1)
    if vis_bbox:
        for det in dets_dict.get("bbox", []):
            x1, y1, x2, y2 = map(int, det[:4])
            label = int(det[4]) if len(det) > 4 else 0
            cv2.rectangle(vis, (x1, y1), (x2, y2), get_bbox_color(label), 2)
    return maybe_scale(vis, scale)


def draw_tracks_frame(
    frame: np.ndarray,
    frame_buffer: list[dict],
    config: EdgeDrawConfig,
    vis_bbox: bool = True,
) -> np.ndarray:
    """Draw tails / bbox / points on a copy of the current frame (edge_vis style)."""
    vis = maybe_scale(frame.copy(), config.scale)
    scale = config.scale

    latest = frame_buffer[-1]["objects"]
    draw_point_tails(
        vis,
        build_point_tails(frame_buffer, scale=scale),
        line_thickness=config.tail_line_thickness,
    )
    if vis_bbox:
        draw_bbox(
            vis,
            _scale_bbox(latest["bbox"], scale),
            line_thickness=config.bbox_line_thickness,
        )
    draw_point(
        vis,
        _scale_points(latest["point"], scale),
        point_size=config.point_size,
    )
    return vis


def setup_map_vis(
    path2agg_cfg: str, place: str = "WorldPorters"
) -> tuple[TrackPreparer, MapDisplayer, CrowdRiskScore, HeatmapDisplayer, str]:
    cfg = load_agg_vis_config(path2agg_cfg)
    map_config = load_map_config(Path(cfg.map_config_dir) / f"{place}.yaml")
    map_config_dict = {place: map_config}
    region_polygon = load_ground_region(
        Path(cfg.map_config_dir).parent / "ground_region.txt"
    )
    track_preparer = TrackPreparer(map_config_dict, region_polygon=region_polygon)
    map_displayer = MapDisplayer(cfg.map_img_file, map_config_dict, cfg.map_draw_style)
    risk_scorer = CrowdRiskScore(
        map_config=map_config,
        vec_span=cfg.risk.vec_span,
        grid_size=cfg.risk.grid_size,
        R=cfg.risk.R,
        mode=cfg.risk.mode,
    )
    heatmap_displayer = HeatmapDisplayer(
        grid_size=cfg.risk.grid_size,
        max_score=cfg.heatmap.max_score,
        min_score=cfg.heatmap.min_score,
        resize_method=cfg.heatmap.resize_method,
    )
    return track_preparer, map_displayer, risk_scorer, heatmap_displayer, place


def draw_map_and_heatmap(
    frame_buffer: list[dict],
    track_preparer: TrackPreparer,
    map_displayer: MapDisplayer,
    risk_scorer: CrowdRiskScore,
    heatmap_displayer: HeatmapDisplayer,
    place: str,
    vis_bbox: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Project tracks onto the map, crop the place region, and overlay risk heatmap."""
    track_data_dict = track_preparer.set_track_data({place: frame_buffer})
    if not vis_bbox:
        track_data_dict[place]["bbox"] = {}
    trajectory_img = map_displayer.draw(track_data_dict)
    map_crop = map_displayer.crop_places(trajectory_img)[place]

    point_tracks = track_data_dict[place]["point"]
    if point_tracks:
        crs_map = np.clip(risk_scorer.run(point_tracks), 0, None)
    else:
        crs_map = np.zeros(
            (risk_scorer.y_grid_num, risk_scorer.x_grid_num), dtype=np.float64
        )
    heatmap = heatmap_displayer.draw_heatmap(map_crop.copy(), crs_map)
    return map_crop, heatmap


def save_results(path: Path, meta: dict, frames: dict[int, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "frames": {str(k): v for k, v in sorted(frames.items())},
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    tmp_path.replace(path)


def load_results(
    path: Path,
    video_file: Path,
    enable_point: bool,
    enable_bbox: bool,
    num_frames: int,
) -> dict[int, dict] | None:
    """Return cached frames dict if compatible; otherwise None."""
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except json.JSONDecodeError:
        print(f"Warning: corrupt cache ignored: {path}")
        return None

    meta = payload.get("meta", {})
    if Path(meta.get("video", "")) != video_file:
        print(f"Cache video mismatch ({meta.get('video')} != {video_file}), recomputing")
        return None
    if bool(meta.get("enable_point")) != enable_point:
        print("Cache enable_point mismatch, recomputing")
        return None
    if bool(meta.get("enable_bbox")) != enable_bbox:
        print("Cache enable_bbox mismatch, recomputing")
        return None

    frames = {int(k): v for k, v in payload.get("frames", {}).items()}
    if len(frames) < num_frames:
        print(
            f"Cache has {len(frames)} frames but need {num_frames}, recomputing"
        )
        return None
    print(f"Loaded cached dets/tracks from {path} ({len(frames)} frames)")
    return frames


def main():
    video_file = Path("samples/vid/yokohama_2020508/worldporter.MOV")
    path2cfg = "miru2026/config/edge/edge.yaml"
    path2vis_cfg = "miru2026/vis_tool/config/edge_vis_config.yaml"
    path2agg_cfg = "miru2026/vis_tool/config/agg_vis_config.yaml"
    place = "WorldPorters"
    buffer_num = 30
    max_frames = 60  # set e.g. 300 for a short smoke test
    enable_point = True  # P2P point detection / tracking
    enable_bbox = True  # YOLO bbox (vehicles); used to drop points inside boxes
    vis_bbox = False  # draw vehicle boxes in dets / tracks / map visualizations
    force_recompute = False  # True でキャッシュを無視して再計算

    vis_config = load_edge_draw_config(path2vis_cfg)
    track_preparer, map_displayer, risk_scorer, heatmap_displayer, place = (
        setup_map_vis(path2agg_cfg, place)
    )

    file_name = video_file.stem
    out_root = Path(f"tmp/{file_name}")
    results_path = out_root / "results.json"
    frame_save_dir = out_root / "frames"
    dets_save_dir = out_root / "dets"
    tracks_save_dir = out_root / "tracks"
    map_save_dir = out_root / "map"
    heatmap_save_dir = out_root / "heatmap"
    for d in (
        frame_save_dir,
        dets_save_dir,
        tracks_save_dir,
        map_save_dir,
        heatmap_save_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    video_capture = cv2.VideoCapture(str(video_file))
    if not video_capture.isOpened():
        raise ValueError(f"Failed to open video: {video_file}")

    total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames is not None:
        total_frames = min(total_frames, max_frames)

    cached = None if force_recompute else load_results(
        results_path, video_file, enable_point, enable_bbox, total_frames
    )
    use_cache = cached is not None

    detectors, trackers = None, None
    if not use_cache:
        detectors, trackers = setup_models(
            path2cfg, enable_point=enable_point, enable_bbox=enable_bbox
        )

    frame_buffer: deque[dict] = deque(maxlen=buffer_num)
    results: dict[int, dict] = {}
    frame_id = 0
    desc = f"Vis {file_name}" if use_cache else f"Tracking {file_name}"
    pbar = tqdm(total=total_frames, desc=desc)
    while True:
        ret, frame = video_capture.read()
        if not ret:
            break
        frame_id += 1

        if use_cache:
            entry = cached[frame_id]
            dets_dict = entry["dets"]
            objects = entry["objects"]
        else:
            dets, tracks = process_frame(
                frame, detectors, trackers, enable_point, enable_bbox
            )
            dets_dict = dets_to_dict(dets, enable_point, enable_bbox)
            objects = filter_points_outside_bboxes(convert_tracks_to_objects(tracks))
            results[frame_id] = {"dets": dets_dict, "objects": objects}

        frame_buffer.append({"objects": objects})
        buffer_list = list(frame_buffer)

        cv2.imwrite(
            f"{frame_save_dir}/{frame_id:04d}.jpg",
            maybe_scale(frame, vis_config.scale),
        )
        cv2.imwrite(
            f"{dets_save_dir}/{frame_id:04d}.jpg",
            draw_dets_frame(frame, dets_dict, vis_config.scale, vis_bbox=vis_bbox),
        )
        cv2.imwrite(
            f"{tracks_save_dir}/{frame_id:04d}.jpg",
            draw_tracks_frame(frame, buffer_list, vis_config, vis_bbox=vis_bbox),
        )
        map_crop, heatmap = draw_map_and_heatmap(
            buffer_list,
            track_preparer,
            map_displayer,
            risk_scorer,
            heatmap_displayer,
            place,
            vis_bbox=vis_bbox,
        )
        cv2.imwrite(f"{map_save_dir}/{frame_id:04d}.jpg", map_crop)
        cv2.imwrite(f"{heatmap_save_dir}/{frame_id:04d}.jpg", heatmap)

        pbar.update(1)
        if max_frames is not None and frame_id >= max_frames:
            break

    pbar.close()
    video_capture.release()

    if not use_cache:
        save_results(
            results_path,
            meta={
                "video": str(video_file),
                "enable_point": enable_point,
                "enable_bbox": enable_bbox,
                "num_frames": frame_id,
            },
            frames=results,
        )
        print(f"Saved dets/tracks cache to {results_path}")

    print(
        f"Saved {frame_id} frames to "
        f"{frame_save_dir}, {dets_save_dir}, {tracks_save_dir}, "
        f"{map_save_dir}, {heatmap_save_dir}"
    )


if __name__ == "__main__":
    main()

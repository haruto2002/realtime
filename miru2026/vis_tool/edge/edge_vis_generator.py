from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class EdgeDrawConfig:
    scale: float = 0.25
    point_size: int = 4
    bbox_line_thickness: int = 3
    tail_line_thickness: int = 2


def load_edge_draw_config(path: str | Path) -> EdgeDrawConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return EdgeDrawConfig(
        scale=float(data.get("scale", 0.25)),
        point_size=int(data.get("point_size", 4)),
        bbox_line_thickness=int(data.get("bbox_line_thickness", 3)),
        tail_line_thickness=int(data.get("tail_line_thickness", 2)),
    )


def get_color(track_id: int):
    return (
        int((37 * track_id) % 255),
        int((17 * track_id) % 255),
        int((29 * track_id) % 255),
    )


def _scale_bbox(bbox_data: list[dict], scale: float) -> list[dict]:
    if scale == 1.0:
        return bbox_data
    return [
        {
            **b,
            "x1": b["x1"] * scale,
            "y1": b["y1"] * scale,
            "x2": b["x2"] * scale,
            "y2": b["y2"] * scale,
        }
        for b in bbox_data
    ]


def _scale_points(point_data: list[dict], scale: float) -> list[dict]:
    if scale == 1.0:
        return point_data
    return [{**p, "x": p["x"] * scale, "y": p["y"] * scale} for p in point_data]


def draw_bbox(frame, bbox_data, line_thickness: int = 10):
    for data in bbox_data:
        track_id = int(data["id"])
        x1, y1, x2, y2 = data["x1"], data["y1"], data["x2"], data["y2"]
        color = get_color(track_id)
        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            color=color,
            thickness=line_thickness,
        )


def draw_point(frame, point_data, point_size: int = 10):
    for data in point_data:
        track_id = int(data["id"])
        x, y = data["x"], data["y"]
        color = get_color(track_id)
        cv2.circle(frame, (int(x), int(y)), point_size, color, -1)


def build_point_tails(
    frames: list[dict], scale: float = 1.0
) -> dict[int, list[tuple[float, float]]]:
    """Build per-id point history for IDs present in the latest buffer frame."""
    if not frames:
        return {}
    latest_ids = {int(p["id"]) for p in frames[-1]["objects"]["point"]}
    tails: dict[int, list[tuple[float, float]]] = {tid: [] for tid in latest_ids}
    for frame in frames:
        by_id = {int(p["id"]): p for p in frame["objects"]["point"]}
        for tid in latest_ids:
            if tid in by_id:
                tails[tid].append((by_id[tid]["x"] * scale, by_id[tid]["y"] * scale))
    return tails


def draw_point_tails(
    frame,
    track_history: dict[int, list[tuple[float, float]]],
    line_thickness: int = 4,
):
    for track_id, points in track_history.items():
        if len(points) < 2:
            continue
        color = get_color(track_id)
        pts = np.array([[int(x), int(y)] for x, y in points], dtype=np.int32)
        cv2.polylines(
            frame, [pts], isClosed=False, color=color, thickness=line_thickness
        )


class EdgePartsGenerator:
    def __init__(self, config: EdgeDrawConfig | str | Path | None = None):
        if config is None:
            self.config = EdgeDrawConfig()
        elif isinstance(config, EdgeDrawConfig):
            self.config = config
        else:
            self.config = load_edge_draw_config(config)

    def generate_parts(
        self,
        video_path: str,
        frame_num: int,
        frames: list[dict],
    ) -> np.ndarray:
        """Seek video to frame_num (1-indexed) and draw tails + latest detections."""
        config = self.config
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        # edge frame_num is 1-indexed; OpenCV POS_FRAMES is 0-indexed
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(frame_num - 1, 0))
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise ValueError(f"Failed to read frame {frame_num} from {video_path}")

        scale = config.scale
        if scale != 1.0:
            frame = cv2.resize(
                frame,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )

        latest = frames[-1]["objects"]
        draw_point_tails(
            frame,
            build_point_tails(frames, scale=scale),
            line_thickness=config.tail_line_thickness,
        )
        draw_bbox(
            frame,
            _scale_bbox(latest["bbox"], scale),
            line_thickness=config.bbox_line_thickness,
        )
        draw_point(
            frame,
            _scale_points(latest["point"], scale),
            point_size=config.point_size,
        )
        return frame

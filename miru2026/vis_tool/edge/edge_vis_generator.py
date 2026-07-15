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


def build_point_tails_from_array(
    points: np.ndarray, scale: float = 1.0
) -> dict[int, list[tuple[float, float]]]:
    """points: (N, 4) frame,id,x,y with window-local ascending frames."""
    if points.size == 0:
        return {}
    latest_f = float(points[:, 0].max())
    latest_ids = {
        int(r[1]) for r in points if abs(float(r[0]) - latest_f) < 1e-6
    }
    tails: dict[int, list[tuple[float, float]]] = {tid: [] for tid in latest_ids}
    order = np.argsort(points[:, 0], kind="mergesort")
    for idx in order:
        frame, tid, x, y = points[idx]
        tid_i = int(tid)
        if tid_i in latest_ids:
            tails[tid_i].append((float(x) * scale, float(y) * scale))
    return tails


def draw_points_array(frame, points: np.ndarray, point_size: int = 10) -> None:
    """points rows: id, x, y (already scaled)."""
    for row in points:
        track_id = int(row[0])
        color = get_color(track_id)
        cv2.circle(frame, (int(row[1]), int(row[2])), point_size, color, -1)


def draw_bboxes_array(frame, bboxes: np.ndarray, line_thickness: int = 10) -> None:
    """bboxes rows: id, x1, y1, x2, y2 (already scaled)."""
    for row in bboxes:
        track_id = int(row[0])
        color = get_color(track_id)
        cv2.rectangle(
            frame,
            (int(row[1]), int(row[2])),
            (int(row[3]), int(row[4])),
            color=color,
            thickness=line_thickness,
        )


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

    def generate_parts_from_arrays(
        self,
        video_path: str,
        frame_num: int,
        points: np.ndarray,
        bboxes: np.ndarray,
        profile: dict | None = None,
    ) -> np.ndarray:
        """Seek video to frame_num; draw from columnar arrays (window-local frames)."""
        import time

        config = self.config
        t0 = time.perf_counter()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(frame_num - 1, 0))
        ret, frame = cap.read()
        cap.release()
        if profile is not None:
            profile["edge_video"] = profile.get("edge_video", 0.0) + (
                time.perf_counter() - t0
            )
        if not ret:
            raise ValueError(f"Failed to read frame {frame_num} from {video_path}")

        t0 = time.perf_counter()
        scale = config.scale
        if scale != 1.0:
            frame = cv2.resize(
                frame,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )

        draw_point_tails(
            frame,
            build_point_tails_from_array(points, scale=scale),
            line_thickness=config.tail_line_thickness,
        )
        latest_f = None
        if points.size:
            latest_f = float(points[:, 0].max())
        if bboxes.size:
            bf = float(bboxes[:, 0].max())
            latest_f = bf if latest_f is None else max(latest_f, bf)
        if latest_f is not None:
            if bboxes.size:
                latest_bb = bboxes[np.abs(bboxes[:, 0] - latest_f) < 1e-6][:, 1:].copy()
                if scale != 1.0 and latest_bb.size:
                    latest_bb[:, 1:5] *= scale
                draw_bboxes_array(
                    frame, latest_bb, line_thickness=config.bbox_line_thickness
                )
            if points.size:
                latest_pt = points[np.abs(points[:, 0] - latest_f) < 1e-6][:, 1:].copy()
                if scale != 1.0 and latest_pt.size:
                    latest_pt[:, 1:3] *= scale
                draw_points_array(frame, latest_pt, point_size=config.point_size)
        if profile is not None:
            profile["edge_draw"] = profile.get("edge_draw", 0.0) + (
                time.perf_counter() - t0
            )
        return frame

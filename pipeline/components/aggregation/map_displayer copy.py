import json
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import yaml

TrackData = dict[str, dict[int, np.ndarray]]


@dataclass
class DrawStyle:
    head_radius: int = 5
    trail_radius: int = 1
    rect_width: int = 40
    rect_height: int = 20
    line_thickness: int = 2


def project_points(points: np.ndarray, homography_matrix: np.ndarray) -> np.ndarray:
    points = cv2.perspectiveTransform(points.reshape(-1, 1, 2), homography_matrix)
    return points.reshape(-1, 2)


def get_color(label_id: int) -> tuple[int, int, int]:
    return (
        int((37 * label_id) % 255),
        int((17 * label_id) % 255),
        int((29 * label_id) % 255),
    )


def create_rectangle(
    center_point: np.ndarray,
    angle: float,
    rect_width: int,
    rect_height: int,
) -> np.ndarray:
    rect_corners = np.array(
        [
            [-rect_width / 2, -rect_height / 2],
            [rect_width / 2, -rect_height / 2],
            [rect_width / 2, rect_height / 2],
            [-rect_width / 2, rect_height / 2],
        ]
    )
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)
    rot_matrix = np.array([[cos_angle, -sin_angle], [sin_angle, cos_angle]])
    rotated_corners = rect_corners @ rot_matrix.T
    final_corners = rotated_corners + np.array([center_point[0], center_point[1]])
    return np.round(final_corners).astype(np.int32).reshape((-1, 1, 2))


def draw_tracks(
    output_img: np.ndarray,
    data: TrackData,
    to_map_coords: Callable[[np.ndarray], np.ndarray],
    style: DrawStyle = DrawStyle(),
    scale: float = 1.0,
) -> np.ndarray:
    for label_id, points in data["point"].items():
        color = get_color(label_id)
        map_points = to_map_coords(points)
        for map_point in map_points[:-1]:
            x, y = int(map_point[0] * scale), int(map_point[1] * scale)
            cv2.circle(
                output_img,
                (x, y),
                radius=int(style.trail_radius),
                color=color,
                thickness=-1,
            )
        cv2.circle(
            output_img,
            (int(map_points[-1][0] * scale), int(map_points[-1][1] * scale)),
            radius=int(style.head_radius),
            color=color,
            thickness=-1,
        )

    for label_id, boxes in data["bbox"].items():
        color = get_color(label_id)
        map_center_points = to_map_coords(boxes)
        for map_center_point in map_center_points[:-1]:
            x, y = int(map_center_point[0] * scale), int(map_center_point[1] * scale)
            cv2.circle(
                output_img,
                (x, y),
                radius=int(style.trail_radius),
                color=color,
                thickness=-1,
            )
        cv2.circle(
            output_img,
            (
                int(map_center_points[-1][0] * scale),
                int(map_center_points[-1][1] * scale),
            ),
            radius=int(style.head_radius),
            color=color,
            thickness=-1,
        )
        angle = np.arctan2(
            map_center_points[-1][1] - map_center_points[0][1],
            map_center_points[-1][0] - map_center_points[0][0],
        )
        rect_corners = create_rectangle(
            map_center_points[-1] * scale,
            angle,
            rect_width=int(style.rect_width),
            rect_height=int(style.rect_height),
        )
        cv2.polylines(
            output_img,
            [rect_corners],
            isClosed=True,
            color=color,
            thickness=int(style.line_thickness),
        )

    return output_img


def draw_map_border(
    output_img: np.ndarray, config: "MapConfig", scale: float = 1.0
) -> np.ndarray:
    if config.original_map_size is None:
        return output_img

    top_left = (
        int(config.all_map_left_top_coor[0] * scale),
        int(config.all_map_left_top_coor[1] * scale),
    )
    bottom_right = (
        int(
            config.all_map_left_top_coor[0] + config.original_map_size[0] * config.scale
        ),
        int(
            config.all_map_left_top_coor[1] + config.original_map_size[1] * config.scale
        ),
    )
    cv2.rectangle(output_img, top_left, bottom_right, (0, 255, 0), 5)
    return output_img


@dataclass
class MapConfig:
    path2homography_matrix: Path
    original_map_size: list[float] | None = None
    all_map_left_top_coor: list[float] = field(default_factory=lambda: [0.0, 0.0])
    scale: float = 1.0
    draw_style: DrawStyle = field(default_factory=DrawStyle)
    draw_map_border: bool = False
    homography_matrix: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.homography_matrix = np.loadtxt(self.path2homography_matrix)

    def to_map_coords(self, points: np.ndarray) -> np.ndarray:
        bev_points = project_points(points, self.homography_matrix)
        return bev_points * self.scale + np.array(self.all_map_left_top_coor)


class MapDisplayer:
    def __init__(
        self,
        path2all_map: str,
        path2config_dir: str,
        places: list[str],
        scale: float = 1.0,
    ):
        all_map_img = cv2.imread(path2all_map)
        if all_map_img is None:
            raise FileNotFoundError(
                f"All map image file does not exist: {path2all_map}"
            )
        self.all_map_img = all_map_img

        config_dir = Path(path2config_dir)
        self.config_dict = {
            place: self.load_config(config_dir / f"{place}.yaml") for place in places
        }
        self.scale = scale

    def load_config(self, path2map_config: Path) -> MapConfig:
        with path2map_config.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        data["path2homography_matrix"] = Path(data["path2homography_matrix"])

        if "draw_style" in data:
            data["draw_style"] = DrawStyle(**data["draw_style"])

        return MapConfig(**data)

    def run(self, data_dict: dict[str, TrackData]) -> np.ndarray:
        output_img = self.all_map_img.copy()
        output_img = cv2.resize(
            output_img,
            (
                int(output_img.shape[1] * self.scale),
                int(output_img.shape[0] * self.scale),
            ),
        )
        for place, data in data_dict.items():
            config = self.config_dict[place]
            output_img = draw_tracks(
                output_img,
                data,
                config.to_map_coords,
                style=config.draw_style,
                scale=self.scale,
            )
            if config.draw_map_border:
                output_img = draw_map_border(output_img, config, scale=self.scale)
        return output_img


class TimeSyncDisplayer(MapDisplayer):
    def __init__(
        self,
        path2all_map: str,
        path2config_dir: str,
        places: list[str],
        tail_frame_num: int = 30,
        scale: float = 1.0,
        sync_freq: float = 1.0,
    ):
        super().__init__(path2all_map, path2config_dir, places, scale=scale)
        self.tail_frame_num = tail_frame_num
        self.sync_freq = sync_freq
        self.window_name = "map"

        self.pending_data: dict[float, dict[str, list[dict]]] = {}

        self.synced_queue: queue.Queue[Tuple[float, dict[str, list[dict]]]] = (
            queue.Queue()
        )

        self.queue_full_flushes = 0
        self.frames_dropped_on_queue_flush = 0
        self._stop = threading.Event()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def request_stop(self) -> None:
        self._stop.set()

    def submit(
        self, timestamp: float, camera_id: str, data: list[dict], camera_ids: set[str]
    ) -> bool:
        if timestamp not in self.pending_data:
            self.pending_data[timestamp] = {}
        self.pending_data[timestamp][camera_id] = data
        if len(self.pending_data[timestamp]) == len(camera_ids):
            try:
                self.synced_queue.put_nowait((timestamp, self.pending_data[timestamp]))
            except queue.Full:
                dropped = self._flush_display_queue()
                self.queue_full_flushes += 1
                self.frames_dropped_on_queue_flush += dropped
                try:
                    self.synced_queue.put_nowait(
                        (timestamp, self.pending_data[timestamp])
                    )
                except queue.Full:
                    raise RuntimeError(
                        "Failed to put item into display queue even after flushing"
                    )
            del self.pending_data[timestamp]
            return True
        return False

    def _flush_display_queue(self) -> int:
        n = 0
        while True:
            try:
                self.synced_queue.get_nowait()
                n += 1
            except queue.Empty:
                break
        return n

    def run_loop(self):
        try:
            while not self._stop.is_set():
                try:
                    timestamp, multi_camera_data = self.synced_queue.get(timeout=0.05)
                except queue.Empty:
                    continue

                track_data_dict = {
                    place: self.set_track_data(data)
                    for place, data in multi_camera_data.items()
                    if place in self.config_dict.keys()
                }
                output_img = self.run(track_data_dict)

                cv2.imshow(self.window_name, output_img)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    self._stop.set()
                    break
        finally:
            cv2.destroyAllWindows()

    def run_loop_to_save_data(self):
        frame_count = 0
        try:
            while not self._stop.is_set():
                try:
                    timestamp, multi_camera_data = self.synced_queue.get(timeout=0.05)
                except queue.Empty:
                    continue

                frame_count += 1
                with open(
                    f"received_synced_data/{frame_count:06d}_{int(timestamp)}.json",
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(multi_camera_data, f, ensure_ascii=False, indent=2)

                track_data_dict = {
                    place: self.set_track_data(data)
                    for place, data in multi_camera_data.items()
                    if place in self.config_dict.keys()
                }
                output_img = self.run(track_data_dict)

                cv2.imshow(self.window_name, output_img)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    self._stop.set()
                    break
        finally:
            cv2.destroyAllWindows()

    def set_track_data(
        self,
        target_data: list[dict],
    ) -> dict[str, dict[int, np.ndarray]]:
        point_existing_ids, box_existing_ids = self.get_existing_ids(target_data)
        track_data: dict[str, dict[int, list]] = {
            "point": {id: [] for id in point_existing_ids},
            "bbox": {id: [] for id in box_existing_ids},
        }
        for data in target_data:
            point_data = data["objects"]["point"]
            box_data = data["objects"]["bbox"]
            for point in point_data:
                if point["id"] in point_existing_ids:
                    x, y = point["x"], point["y"]
                    coord = [x, y]
                    track_data["point"][point["id"]].append(coord)
            for box in box_data:
                if box["id"] in box_existing_ids:
                    x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
                    coord = [(x1 + x2) / 2, (y1 + y2) / 2]
                    track_data["bbox"][box["id"]].append(coord)

        track_data_with_array: dict[str, dict[int, np.ndarray]] = {
            "point": {
                id: np.array(points) for id, points in track_data["point"].items()
            },
            "bbox": {id: np.array(boxes) for id, boxes in track_data["bbox"].items()},
        }
        return track_data_with_array

    def get_existing_ids(self, target_data: list[dict]) -> tuple[set[int], set[int]]:
        latest_data = target_data[-1]
        point_existing_ids = set()
        bbox_existing_ids = set()
        for obj in latest_data["objects"]["point"]:
            point_existing_ids.add(obj["id"])
        for obj in latest_data["objects"]["bbox"]:
            bbox_existing_ids.add(obj["id"])
        return point_existing_ids, bbox_existing_ids

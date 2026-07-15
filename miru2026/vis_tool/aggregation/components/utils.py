from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from matplotlib.path import Path as MplPath


@dataclass
class MapConfig:
    path2homography_matrix: Path
    original_map_size: list[float] | None = None
    all_map_left_top_coor: list[float] = field(default_factory=lambda: [0.0, 0.0])
    scale: float = 1.0
    homography_matrix: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.homography_matrix = np.loadtxt(self.path2homography_matrix)

    def to_map_coords(self, points: np.ndarray) -> np.ndarray:
        bev_points = project_points(points, self.homography_matrix)
        return bev_points * self.scale + np.array(self.all_map_left_top_coor)


def project_points(points: np.ndarray, homography_matrix: np.ndarray) -> np.ndarray:
    points = cv2.perspectiveTransform(points.reshape(-1, 1, 2), homography_matrix)
    return points.reshape(-1, 2)


def load_map_config(path2cfg: Path) -> MapConfig:
    with path2cfg.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return MapConfig(**cfg)


def load_ground_region(path: Path | str) -> np.ndarray:
    """Load ground region polygon vertices as (N, 2) float array."""
    polygon = np.loadtxt(path, delimiter=",", dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1] != 2:
        raise ValueError(f"Expected Nx2 polygon coordinates in {path}, got {polygon.shape}")
    return polygon


def points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Return boolean mask of points inside or on the boundary of polygon."""
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    path = MplPath(polygon)
    # Small radius so boundary points are treated as inside.
    return path.contains_points(points, radius=1e-9)


class TrackPreparer:
    def __init__(
        self,
        map_config_dict: dict[str, MapConfig],
        region_polygon: np.ndarray | None = None,
    ):
        self.map_config_dict = map_config_dict
        self.places = set(map_config_dict.keys())
        self.region_polygon = region_polygon

    def set_track_data(
        self, target_data: dict[str, list[dict]]
    ) -> dict[str, dict[str, dict[int, np.ndarray]]]:
        assert set(target_data.keys()).issubset(self.places), (
            f"target_data keys ({target_data.keys()}) are not a subset of expected places ({self.places})"
        )
        return {
            place: self.set_place_track_data(
                self.map_config_dict[place], target_data[place]
            )
            for place in target_data.keys()
        }

    def set_place_track_data(
        self, map_config: MapConfig, target_data: list[dict]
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
                id: map_config.to_map_coords(np.array(points))
                for id, points in track_data["point"].items()
            },
            "bbox": {
                id: map_config.to_map_coords(np.array(boxes))
                for id, boxes in track_data["bbox"].items()
            },
        }
        if self.region_polygon is not None:
            track_data_with_array = self._filter_by_polygon(track_data_with_array)
        return track_data_with_array

    def _filter_by_polygon(
        self, track_data: dict[str, dict[int, np.ndarray]]
    ) -> dict[str, dict[int, np.ndarray]]:
        assert self.region_polygon is not None
        filtered: dict[str, dict[int, np.ndarray]] = {"point": {}, "bbox": {}}
        for kind in ("point", "bbox"):
            for tid, coords in track_data[kind].items():
                mask = points_in_polygon(coords, self.region_polygon)
                if mask.any():
                    filtered[kind][tid] = coords[mask]
        return filtered

    def get_existing_ids(self, target_data: list[dict]) -> tuple[set[int], set[int]]:
        latest_data = target_data[-1]
        point_existing_ids = set()
        bbox_existing_ids = set()
        for obj in latest_data["objects"]["point"]:
            point_existing_ids.add(obj["id"])
        for obj in latest_data["objects"]["bbox"]:
            bbox_existing_ids.add(obj["id"])
        return point_existing_ids, bbox_existing_ids

    def set_track_data_from_arrays(
        self, windows: dict[str, tuple[np.ndarray, np.ndarray]]
    ) -> dict[str, dict[str, dict[int, np.ndarray]]]:
        """Build tracks from columnar windows: place -> (points Nx4, bboxes Mx6)."""
        assert set(windows.keys()).issubset(self.places), (
            f"window keys ({windows.keys()}) are not a subset of expected places ({self.places})"
        )
        return {
            place: self.set_place_track_data_arrays(
                self.map_config_dict[place], points, bboxes
            )
            for place, (points, bboxes) in windows.items()
        }

    def set_place_track_data_arrays(
        self,
        map_config: MapConfig,
        points: np.ndarray,
        bboxes: np.ndarray,
    ) -> dict[str, dict[int, np.ndarray]]:
        """points: (N,4) frame,id,x,y ; bboxes: (M,6) frame,id,x1,y1,x2,y2."""
        if points.size == 0:
            points = np.zeros((0, 4), dtype=np.float64)
        if bboxes.size == 0:
            bboxes = np.zeros((0, 6), dtype=np.float64)

        latest_f = -1.0
        if points.size:
            latest_f = max(latest_f, float(points[:, 0].max()))
        if bboxes.size:
            latest_f = max(latest_f, float(bboxes[:, 0].max()))
        if latest_f < 0:
            return {"point": {}, "bbox": {}}

        point_ids = {
            int(r[1]) for r in points if abs(float(r[0]) - latest_f) < 1e-6
        }
        bbox_ids = {
            int(r[1]) for r in bboxes if abs(float(r[0]) - latest_f) < 1e-6
        }

        track_data: dict[str, dict[int, list]] = {
            "point": {tid: [] for tid in point_ids},
            "bbox": {tid: [] for tid in bbox_ids},
        }

        if points.size:
            order = np.argsort(points[:, 0], kind="mergesort")
            for idx in order:
                frame, tid, x, y = points[idx]
                tid_i = int(tid)
                if tid_i in point_ids:
                    track_data["point"][tid_i].append([float(x), float(y)])

        if bboxes.size:
            order = np.argsort(bboxes[:, 0], kind="mergesort")
            for idx in order:
                frame, tid, x1, y1, x2, y2 = bboxes[idx]
                tid_i = int(tid)
                if tid_i in bbox_ids:
                    track_data["bbox"][tid_i].append(
                        [(float(x1) + float(x2)) / 2, (float(y1) + float(y2)) / 2]
                    )

        track_data_with_array: dict[str, dict[int, np.ndarray]] = {
            "point": {
                tid: map_config.to_map_coords(np.array(coords))
                for tid, coords in track_data["point"].items()
                if coords
            },
            "bbox": {
                tid: map_config.to_map_coords(np.array(coords))
                for tid, coords in track_data["bbox"].items()
                if coords
            },
        }
        if self.region_polygon is not None:
            track_data_with_array = self._filter_by_polygon(track_data_with_array)
        return track_data_with_array

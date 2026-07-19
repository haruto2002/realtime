#!/usr/bin/env python3
"""Load pointer sync files and assemble edge frame windows as ndarrays."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_columnar import EdgeVideoStore, edge_video_dir

_META_FILENAME = "_meta.txt"
_DEFAULT_BUFFER_NUM = 30


@dataclass
class PlaceFrameWindow:
    place: str
    video_path: str
    frame_num: int
    points: np.ndarray  # (N, 4): frame, id, x, y
    bboxes: np.ndarray  # (M, 6): frame, id, x1, y1, x2, y2


def parse_sync_meta(synced_data_dir: str | Path) -> dict:
    path = Path(synced_data_dir) / _META_FILENAME
    meta = {
        "buffer_num": _DEFAULT_BUFFER_NUM,
        "edge_result_root_dir": None,
        "sync_freq_sec": 1,
        "format_version": 1,
    }
    if not path.is_file():
        return meta
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key, value = key.strip(), value.strip()
        if key == "buffer_num":
            meta["buffer_num"] = int(value)
        elif key == "sync_freq_sec":
            meta["sync_freq_sec"] = int(value)
        elif key == "edge_result_root_dir":
            meta["edge_result_root_dir"] = value
        elif key == "format_version":
            meta["format_version"] = int(value)
        elif key == "places":
            meta["places"] = [p.strip() for p in value.split(",") if p.strip()]
    return meta


def list_sync_timestamp_files(synced_data_dir: str | Path) -> list[Path]:
    root = Path(synced_data_dir)
    files = sorted(
        p
        for p in root.glob("*.txt")
        if p.name != _META_FILENAME and p.stem.isdigit()
    )
    return files


def parse_sync_pointer_file(path: Path) -> list[tuple[str, str, int, str]]:
    """Return list of (place, edge_video, frame_num, video_path)."""
    rows: list[tuple[str, str, int, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 3)
        if len(parts) != 4:
            raise ValueError(f"Bad sync pointer line in {path}: {line!r}")
        place, edge_video, frame_s, video_path = parts
        rows.append((place, edge_video, int(frame_s), video_path))
    return rows


def _list_place_videos(edge_root: Path, place: str) -> list[str]:
    place_dir = edge_root / place
    if not place_dir.is_dir():
        return []
    names = []
    for child in sorted(place_dir.iterdir()):
        if child.is_dir() and (child / "point.idx.bin").is_file():
            names.append(child.name)
    return names


def _collect_frame_refs(
    videos: list[str],
    video_name: str,
    frame_num: int,
    buffer_num: int,
    nframes_of: dict[str, int],
) -> list[tuple[str, int]]:
    """Oldest-first (video_name, frame_num) refs spanning clips if needed."""
    if video_name not in videos:
        raise KeyError(f"Video {video_name} not found in place video list")
    vi = videos.index(video_name)
    needed: list[tuple[str, int]] = []
    v_i, f = vi, frame_num
    for _ in range(buffer_num):
        needed.append((videos[v_i], f))
        f -= 1
        while f < 1:
            v_i -= 1
            if v_i < 0:
                break
            f = nframes_of[videos[v_i]]
        if v_i < 0:
            break
    needed.reverse()
    return needed


def _read_refs_as_arrays(
    edge_root: Path,
    place: str,
    refs: list[tuple[str, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Read refs; reindex frame column to 1..len(refs) for window-local order."""
    if not refs:
        return (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0, 6), dtype=np.float64),
        )

    point_parts: list[np.ndarray] = []
    bbox_parts: list[np.ndarray] = []
    # Group contiguous frames within the same video for fewer seeks.
    i = 0
    local_frame = 1
    while i < len(refs):
        video = refs[i][0]
        j = i
        while j < len(refs) and refs[j][0] == video:
            j += 1
        f0 = refs[i][1]
        f1 = refs[j - 1][1]
        store = EdgeVideoStore.open(edge_video_dir(edge_root, place, video))
        pts = store.read_points(f0, f1)
        bbs = store.read_bboxes(f0, f1)
        # Map original frame numbers in this chunk to local window frame ids.
        frame_map = {refs[k][1]: local_frame + (k - i) for k in range(i, j)}
        if pts.size:
            mapped = pts.copy()
            for src, dst in frame_map.items():
                mapped[pts[:, 0] == src, 0] = dst
            point_parts.append(mapped)
        if bbs.size:
            mapped_b = bbs.copy()
            for src, dst in frame_map.items():
                mapped_b[bbs[:, 0] == src, 0] = dst
            bbox_parts.append(mapped_b)
        local_frame += j - i
        i = j

    points = (
        np.vstack(point_parts)
        if point_parts
        else np.zeros((0, 4), dtype=np.float64)
    )
    bboxes = (
        np.vstack(bbox_parts)
        if bbox_parts
        else np.zeros((0, 6), dtype=np.float64)
    )
    return points, bboxes


class SyncEdgeLoader:
    """Cache place video lists / nframes while loading many timestamps."""

    def __init__(self, edge_root: str | Path, buffer_num: int):
        self.edge_root = Path(edge_root)
        self.buffer_num = int(buffer_num)
        self._videos: dict[str, list[str]] = {}
        self._nframes: dict[str, dict[str, int]] = {}

    def _ensure_place(self, place: str) -> None:
        if place in self._videos:
            return
        videos = _list_place_videos(self.edge_root, place)
        nframes: dict[str, int] = {}
        for name in videos:
            store = EdgeVideoStore.open(edge_video_dir(self.edge_root, place, name))
            nframes[name] = store.nframes
        self._videos[place] = videos
        self._nframes[place] = nframes

    def load_place_window(
        self,
        place: str,
        edge_video: str,
        frame_num: int,
        video_path: str,
    ) -> PlaceFrameWindow:
        """Load a single place window from sync pointer fields."""
        self._ensure_place(place)
        videos = self._videos[place]
        nframes_of = self._nframes[place]
        refs = _collect_frame_refs(
            videos, edge_video, int(frame_num), self.buffer_num, nframes_of
        )
        points, bboxes = _read_refs_as_arrays(self.edge_root, place, refs)
        return PlaceFrameWindow(
            place=place,
            video_path=video_path,
            frame_num=int(frame_num),
            points=points,
            bboxes=bboxes,
        )

    def load_timestamp_file(self, path: Path) -> dict[str, PlaceFrameWindow]:
        rows = parse_sync_pointer_file(path)
        windows: dict[str, PlaceFrameWindow] = {}
        for place, edge_video, frame_num, video_path in rows:
            windows[place] = self.load_place_window(
                place, edge_video, frame_num, video_path
            )
        return windows


@dataclass(frozen=True)
class MovScheduleItem:
    ts_stem: str
    place: str
    edge_video: str
    frame_num: int
    video_path: str


def build_mov_schedules(
    sync_files: list[Path],
) -> dict[tuple[str, str], list[MovScheduleItem]]:
    """Group sync pointers by (place, edge_video), sorted by frame then ts."""
    schedules: dict[tuple[str, str], list[MovScheduleItem]] = {}
    for sync_file in sync_files:
        ts_stem = sync_file.stem
        for place, edge_video, frame_num, video_path in parse_sync_pointer_file(
            sync_file
        ):
            key = (place, edge_video)
            schedules.setdefault(key, []).append(
                MovScheduleItem(
                    ts_stem=ts_stem,
                    place=place,
                    edge_video=edge_video,
                    frame_num=int(frame_num),
                    video_path=video_path,
                )
            )
    for key, items in schedules.items():
        items.sort(key=lambda x: (x.frame_num, x.ts_stem))
    return schedules

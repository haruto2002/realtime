#!/usr/bin/env python3
"""Columnar edge detection format: per-video point.txt / bbox.txt + frame indexes."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np

POINT_HEADER = "# point_txt 1\n# frame id x y\n"
BBOX_HEADER = "# bbox_txt 1\n# frame id x1 y1 x2 y2\n"
IDX_MAGIC = b"EIDX"
IDX_VERSION = 1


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


def edge_video_dir(edge_root: str | Path, place: str, video: str) -> Path:
    return Path(edge_root) / place / video


def write_frame_index(path: str | Path, offsets: list[int], end_offset: int) -> None:
    """Write little-endian index: magic, version, nframes, start[nframes], end_offset."""
    path = Path(path)
    nframes = len(offsets)
    with path.open("wb") as f:
        f.write(IDX_MAGIC)
        f.write(struct.pack("<II", IDX_VERSION, nframes))
        if nframes:
            f.write(struct.pack(f"<{nframes}Q", *offsets))
        f.write(struct.pack("<Q", end_offset))


def read_frame_index(path: str | Path) -> tuple[list[int], int]:
    """Return (start_offsets per 1-based frame, end_offset after last frame)."""
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != IDX_MAGIC:
            raise ValueError(f"Bad index magic in {path}: {magic!r}")
        version, nframes = struct.unpack("<II", f.read(8))
        if version != IDX_VERSION:
            raise ValueError(f"Unsupported index version {version} in {path}")
        offsets: list[int] = []
        if nframes:
            offsets = list(struct.unpack(f"<{nframes}Q", f.read(8 * nframes)))
        (end_offset,) = struct.unpack("<Q", f.read(8))
    return offsets, end_offset


@dataclass
class EdgeVideoStore:
    """Readable columnar edge store for one video clip."""

    root: Path
    nframes: int
    point_offsets: list[int]
    point_end: int
    bbox_offsets: list[int]
    bbox_end: int

    @classmethod
    def open(cls, root: str | Path) -> EdgeVideoStore:
        root = Path(root)
        point_offsets, point_end = read_frame_index(root / "point.idx.bin")
        bbox_offsets, bbox_end = read_frame_index(root / "bbox.idx.bin")
        if len(point_offsets) != len(bbox_offsets):
            raise ValueError(f"Index length mismatch under {root}")
        return cls(
            root=root,
            nframes=len(point_offsets),
            point_offsets=point_offsets,
            point_end=point_end,
            bbox_offsets=bbox_offsets,
            bbox_end=bbox_end,
        )

    def _read_range(
        self,
        data_name: str,
        offsets: list[int],
        end_offset: int,
        frame_start: int,
        frame_end: int,
        n_cols: int,
    ) -> np.ndarray:
        """Read inclusive 1-based frame range as float64 array (N, n_cols)."""
        if self.nframes == 0 or frame_start > frame_end:
            return np.zeros((0, n_cols), dtype=np.float64)
        frame_start = max(1, frame_start)
        frame_end = min(self.nframes, frame_end)
        if frame_start > frame_end:
            return np.zeros((0, n_cols), dtype=np.float64)

        start = offsets[frame_start - 1]
        end = (
            offsets[frame_end]
            if frame_end < self.nframes
            else end_offset
        )
        if end <= start:
            return np.zeros((0, n_cols), dtype=np.float64)

        path = self.root / data_name
        with path.open("rb") as f:
            f.seek(start)
            raw = f.read(end - start)
        text = raw.decode("utf-8")
        if not text.strip():
            return np.zeros((0, n_cols), dtype=np.float64)
        rows = np.loadtxt(StringIO(text), dtype=np.float64, ndmin=2)
        if rows.size == 0:
            return np.zeros((0, n_cols), dtype=np.float64)
        if rows.shape[1] != n_cols:
            raise ValueError(
                f"{path}: expected {n_cols} cols, got {rows.shape[1]} in frames "
                f"{frame_start}-{frame_end}"
            )
        return rows

    def read_points(self, frame_start: int, frame_end: int) -> np.ndarray:
        return self._read_range(
            "point.txt",
            self.point_offsets,
            self.point_end,
            frame_start,
            frame_end,
            n_cols=4,
        )

    def read_bboxes(self, frame_start: int, frame_end: int) -> np.ndarray:
        return self._read_range(
            "bbox.txt",
            self.bbox_offsets,
            self.bbox_end,
            frame_start,
            frame_end,
            n_cols=6,
        )


class ColumnarEdgeWriter:
    """Stream frames into point.txt / bbox.txt and build indexes."""

    def __init__(self, out_dir: str | Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._point_path = self.out_dir / "point.txt"
        self._bbox_path = self.out_dir / "bbox.txt"
        self._point = self._point_path.open("wb")
        self._bbox = self._bbox_path.open("wb")
        self._point.write(POINT_HEADER.encode("utf-8"))
        self._bbox.write(BBOX_HEADER.encode("utf-8"))
        self.point_offsets: list[int] = []
        self.bbox_offsets: list[int] = []
        self.nframes = 0

    def write_frame(self, frame_id: str | int, objects: dict) -> None:
        objects = filter_points_outside_bboxes(objects)
        frame_num = int(frame_id)
        # Fill gaps with empty frames so index slot i always means frame i+1.
        while self.nframes + 1 < frame_num:
            self.point_offsets.append(self._point.tell())
            self.bbox_offsets.append(self._bbox.tell())
            self.nframes += 1
        if frame_num != self.nframes + 1:
            raise ValueError(
                f"Unexpected frame id {frame_id}, expected {self.nframes + 1}"
            )

        self.point_offsets.append(self._point.tell())
        self.bbox_offsets.append(self._bbox.tell())
        for p in objects.get("point", []):
            line = f"{frame_num} {int(p['id'])} {float(p['x'])} {float(p['y'])}\n"
            self._point.write(line.encode("utf-8"))
        for b in objects.get("bbox", []):
            line = (
                f"{frame_num} {int(b['id'])} "
                f"{float(b['x1'])} {float(b['y1'])} "
                f"{float(b['x2'])} {float(b['y2'])}\n"
            )
            self._bbox.write(line.encode("utf-8"))
        self.nframes += 1

    def close(self) -> None:
        point_end = self._point.tell()
        bbox_end = self._bbox.tell()
        self._point.close()
        self._bbox.close()
        write_frame_index(self.out_dir / "point.idx.bin", self.point_offsets, point_end)
        write_frame_index(self.out_dir / "bbox.idx.bin", self.bbox_offsets, bbox_end)
        meta_path = self.out_dir / "meta.txt"
        meta_path.write_text(
            f"format_version: 1\nnframes: {self.nframes}\n",
            encoding="utf-8",
        )

    def __enter__(self) -> ColumnarEdgeWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

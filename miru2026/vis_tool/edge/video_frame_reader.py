"""Reusable VideoCapture with forward grab for sequential frame access."""

from __future__ import annotations

import cv2
import numpy as np


class VideoFrameReader:
    """Keep one VideoCapture per path; prefer grab() when seeking forward."""

    def __init__(self, max_grab_ahead: int = 120) -> None:
        self.max_grab_ahead = int(max_grab_ahead)
        self._caps: dict[str, cv2.VideoCapture] = {}
        # Next 0-indexed frame that read() would return.
        self._next_idx: dict[str, int] = {}

    def read_frame(self, video_path: str, frame_num: int) -> np.ndarray:
        """Return BGR frame. frame_num is 1-indexed (edge sync convention)."""
        path = str(video_path)
        target = max(int(frame_num) - 1, 0)
        cap = self._caps.get(path)
        next_idx = self._next_idx.get(path)

        need_seek = (
            cap is None
            or not cap.isOpened()
            or next_idx is None
            or target < next_idx
            or (target - next_idx) > self.max_grab_ahead
        )

        if need_seek:
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise ValueError(f"Failed to open video: {path}")
            self._caps[path] = cap
            if target > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ret, frame = cap.read()
            if not ret or frame is None:
                raise ValueError(f"Failed to read frame {frame_num} from {path}")
            self._next_idx[path] = target + 1
            return frame

        assert cap is not None and next_idx is not None
        for _ in range(target - next_idx):
            if not cap.grab():
                raise ValueError(f"Failed to grab toward frame {frame_num} in {path}")
        ret, frame = cap.read()
        if not ret or frame is None:
            raise ValueError(f"Failed to read frame {frame_num} from {path}")
        self._next_idx[path] = target + 1
        return frame

    def close(self) -> None:
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()
        self._next_idx.clear()

    def __enter__(self) -> VideoFrameReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

from __future__ import annotations

import queue
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from hydra.utils import instantiate

from processor.components import Tracker
from vis_tool.dashboard import Dashboard
from vis_tool.components.utils import MapConfig


def _detections_to_array(detections: dict) -> np.ndarray:
    """MQTT detections.point -> Nx3 float32 (x, y, score)."""
    points = detections.get("point") or []
    if not points:
        return np.empty((0, 3), dtype=np.float32)
    rows = []
    for p in points:
        rows.append([float(p["x"]), float(p["y"]), float(p.get("score", 1.0))])
    return np.asarray(rows, dtype=np.float32)


def project_dets_to_map(dets: np.ndarray, map_config: MapConfig) -> np.ndarray:
    """Project sensor-frame point dets to map coords, keeping scores.

    Input:  Nx3 (x, y, score) in camera/crop coordinates
    Output: Nx3 (mx, my, score) in all_map native coordinates
    """
    if dets.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    xy = dets[:, :2]
    mapped = map_config.to_map_coords(xy)
    out = np.empty((mapped.shape[0], 3), dtype=np.float32)
    out[:, :2] = mapped.astype(np.float32)
    out[:, 2] = dets[:, 2]
    return out


class TimeSyncDisplayer:
    """Receive detection MQTT frames, track on the map, write place video."""

    def __init__(
        self,
        dashboard: Dashboard,
        tracker,
        tail_frame_num: int = 30,
        output_video: str | None = None,
        output_fps: float = 29.97,
        place: str = "worldporter",
        show_window: bool = False,
        idle_timeout_s: float = 5.0,
    ):
        self.dashboard = (
            instantiate(dashboard) if not isinstance(dashboard, Dashboard) else dashboard
        )
        self.tracker: Tracker = (
            instantiate(tracker) if not isinstance(tracker, Tracker) else tracker
        )
        self.tail_frame_num = tail_frame_num
        self.window_name = "dashboard"
        self.output_video = output_video
        self.output_fps = float(output_fps)
        self.place = place
        self.show_window = show_window
        self.idle_timeout_s = float(idle_timeout_s)

        if self.place not in self.dashboard.map_config_dict:
            raise KeyError(
                f"place={self.place!r} not in dashboard places "
                f"{list(self.dashboard.map_config_dict)}"
            )
        self.map_config = self.dashboard.map_config_dict[self.place]

        self.pending_data: dict[float, dict[str, list[dict]]] = {}
        self.synced_queue: queue.Queue[Tuple[float, dict[str, list[dict]]]] = (
            queue.Queue()
        )

        self.queue_full_flushes = 0
        self.frames_dropped_on_queue_flush = 0
        self._stop = threading.Event()
        self._writer: Optional[cv2.VideoWriter] = None
        self._n_written = 0
        self._last_frame_at: Optional[float] = None

        # track_id -> recent map-space positions (for trail drawing)
        self._trails: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=self.tail_frame_num)
        )
        self._t_proj = 0.0
        self._t_track = 0.0
        self._t_draw = 0.0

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

    def _ensure_writer(self, frame) -> None:
        if self._writer is not None or not self.output_video:
            return
        path = Path(self.output_video)
        path.parent.mkdir(parents=True, exist_ok=True)
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(path), fourcc, self.output_fps, (w, h))
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter: {path}")
        print(f"[agg] writing map video -> {path}  ({w}x{h} @ {self.output_fps}fps)")

    def _close_writer(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            if self.output_video:
                print(f"[agg] wrote {self.output_video}  frames={self._n_written}")

    def _latest_message(self, multi_camera_data: dict[str, list[dict]]) -> dict:
        if self.place not in multi_camera_data:
            raise KeyError(
                f"No MQTT data for place={self.place!r}; "
                f"got cameras={list(multi_camera_data)}"
            )
        msgs = multi_camera_data[self.place]
        if not msgs:
            raise RuntimeError(f"Empty message buffer for place={self.place}")
        return msgs[-1]

    def _update_trails(self, tracks) -> dict:
        """Update trail history from tracker outputs; return TrackData for render."""
        live_ids = set()
        for t in tracks:
            tid = int(t.track_id)
            live_ids.add(tid)
            x, y = t.point
            self._trails[tid].append([float(x), float(y)])

        # Drop trails for IDs that disappeared (optional: keep until maxlen ages out)
        stale = [tid for tid in self._trails if tid not in live_ids]
        for tid in stale:
            del self._trails[tid]

        point_dict = {
            tid: np.asarray(list(pts), dtype=np.float64)
            for tid, pts in self._trails.items()
            if len(pts) > 0
        }
        return {
            self.place: {
                "point": point_dict,
                "bbox": {},
            }
        }

    def run_loop(self):
        try:
            while not self._stop.is_set():
                try:
                    timestamp, multi_camera_data = self.synced_queue.get(timeout=0.05)
                except queue.Empty:
                    if (
                        self._last_frame_at is not None
                        and self.idle_timeout_s > 0
                        and (time.monotonic() - self._last_frame_at)
                        >= self.idle_timeout_s
                    ):
                        print(
                            f"[agg] idle timeout ({self.idle_timeout_s}s); stopping"
                        )
                        self._stop.set()
                        break
                    continue

                msg = self._latest_message(multi_camera_data)
                detections = msg.get("detections")
                if detections is None:
                    # Backward compat: ignore legacy tracked-object payloads
                    detections = {"point": [], "bbox": []}

                t0 = time.perf_counter()
                dets_cam = _detections_to_array(detections)
                dets_map = project_dets_to_map(dets_cam, self.map_config)
                t1 = time.perf_counter()

                track_in = self.tracker.convert_to_tracker_inputs(dets_map)
                _track_type, tracks = self.tracker.update(track_in)
                t2 = time.perf_counter()

                track_data = self._update_trails(tracks)
                frame = self.dashboard.trajectory_displayer.render_place(
                    self.place, track_data
                )
                t3 = time.perf_counter()

                if frame.size == 0:
                    raise RuntimeError(
                        f"Empty crop for place={self.place}; check map_config bounds"
                    )

                self._ensure_writer(frame)
                if self._writer is not None:
                    self._writer.write(frame)
                    self._n_written += 1
                self._last_frame_at = time.monotonic()

                self._t_proj += t1 - t0
                self._t_track += t2 - t1
                self._t_draw += t3 - t2

                if self.show_window:
                    cv2.imshow(self.window_name, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        self._stop.set()
                        break

                if self._n_written > 0 and self._n_written % 30 == 0:
                    print(
                        f"[agg] frames={self._n_written}  "
                        f"ts={timestamp:.3f}  place={self.place}  "
                        f"dets={len(dets_cam)} tracks={len(tracks)}  "
                        f"proj={(t1 - t0) * 1e3:.1f}  "
                        f"track={(t2 - t1) * 1e3:.1f}  "
                        f"draw={(t3 - t2) * 1e3:.1f} ms"
                    )
        finally:
            if self._n_written:
                n = self._n_written
                print(
                    f"[agg] done frames={n}  "
                    f"avg proj={self._t_proj / n * 1e3:.1f}  "
                    f"track={self._t_track / n * 1e3:.1f}  "
                    f"draw={self._t_draw / n * 1e3:.1f} ms"
                )
            self._close_writer()
            if self.show_window:
                cv2.destroyAllWindows()

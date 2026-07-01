from __future__ import annotations

import queue
import threading
from typing import Tuple

import cv2

from vis_tool.dashboard import Dashboard


class TimeSyncDisplayer:
    def __init__(
        self,
        dashboard: Dashboard,
        tail_frame_num: int = 30,
    ):
        self.dashboard = dashboard
        self.tail_frame_num = tail_frame_num
        self.window_name = "dashboard"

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
                output_img, _, _, _ = self.dashboard.display(
                    multi_camera_data, timestamp
                )

                cv2.imshow(self.window_name, output_img)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    self._stop.set()
                    break
        finally:
            cv2.destroyAllWindows()

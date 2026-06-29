import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from pipeline.components.edge.timer import TimeCounter


@dataclass
class ReaderStats:
    read_latest_frame_id: int = 0
    read_frames: int = 0
    read_fail: int = 0
    restarts: int = 0
    queue_full_flushes: int = 0
    frames_dropped_on_queue_flush: int = 0


class FFmpegVideoReader:
    def __init__(
        self,
        time_counter: TimeCounter,
        source: str,
        size: Tuple[int, int],
        ffmpeg_path: str = "ffmpeg",
        output_fps: Optional[float] = None,
        transport: Optional[str] = None,
        frame_queue_maxsize: int = 0,
        flush_on_queue_full: bool = True,
    ):
        self.time_counter = time_counter
        self.source = source
        self.is_rtsp = source.lower().startswith(("rtsp://", "rtsps://"))
        self.w, self.h = size
        self.ffmpeg_path = ffmpeg_path
        self.output_fps = output_fps
        self.transport = transport
        self.frame_queue_maxsize = frame_queue_maxsize

        self.frame_bytes = self.w * self.h * 3  # bgr24

        self._lock = threading.Lock()
        self._stop = threading.Event()

        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None

        # latest（最新フレーム1枚）
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._latest_seq: int = 0

        # 順次取得。満杯のときはキューを空にしてから最新1枚だけ入れ直す（バックプレッシャーで詰まらない）
        self._frame_queue: Optional[queue.Queue[Tuple[np.ndarray, int, float]]] = None
        if frame_queue_maxsize > 0:
            self._frame_queue = queue.Queue(maxsize=frame_queue_maxsize)
        self.flush_on_queue_full = flush_on_queue_full

        self.stats = ReaderStats()

    # -------- public --------

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._terminate_ffmpeg()
        if self._thread:
            self._thread.join(timeout=3.0)

    def get_latest(self) -> Tuple[Optional[np.ndarray], int, float]:
        with self._lock:
            return self._latest_frame, self._latest_seq, self._latest_ts

    def get_next(self) -> Tuple[Optional[np.ndarray], Optional[int], Optional[float]]:
        if self._frame_queue is None:
            raise RuntimeError(
                "To use get_next, please set frame_queue_maxsize to 1 or higher."
            )
        try:
            frame, seq, ts = self._frame_queue.get(timeout=0.2)
            return frame, seq, ts
        except queue.Empty:
            return None, None, None

    # -------- internal --------
    def _read_exact(self, stream, n: int) -> bytes:
        """
        パイプからちょうど n バイト読む（複数回の read にまたがる場合も連結）
        """
        parts: list[bytes] = []
        remaining = n
        while remaining > 0:
            chunk = stream.read(remaining)
            if not chunk:
                break
            parts.append(chunk)
            remaining -= len(chunk)
        return b"".join(parts)

    def _build_ffmpeg_cmd(self) -> list:
        vf = f"scale={self.w}:{self.h}"
        if self.output_fps is not None and self.output_fps > 0:
            vf = f"{vf},fps={self.output_fps}"

        cmd = [
            self.ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "error",
        ]

        if self.is_rtsp:
            if self.transport is None:
                raise ValueError("transport is required for RTSP source")
            cmd += [
                "-rtsp_transport",
                self.transport,
                "-fflags",
                "nobuffer",
                "-flags",
                "low_delay",
                "-probesize",
                "32",
                "-analyzeduration",
                "0",
            ]
        else:
            cmd += ["-re"]

            # ファイル存在チェックを入れたい場合
            if not Path(self.source).exists():
                raise FileNotFoundError(f"Video file not found: {self.source}")

        cmd += [
            "-i",
            self.source,
            "-an",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-vf",
            vf,
            "pipe:1",
        ]

        return cmd

    def _spawn_ffmpeg(self) -> None:
        self._terminate_ffmpeg()
        cmd = self._build_ffmpeg_cmd()
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=10**8,
        )
        self.stats.restarts += 1

    def _terminate_ffmpeg(self) -> None:
        proc = self._proc
        self._proc = None
        if not proc:
            return
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _reader_loop(self) -> None:
        while not self._stop.is_set():
            start_ts = time.perf_counter()
            if self._proc is None:
                self._spawn_ffmpeg()
                time.sleep(0.5)

            proc = self._proc
            if proc is None:
                continue

            if proc.poll() is not None:
                self._print_ffmpeg_error(proc)
                self._spawn_ffmpeg()
                time.sleep(0.5)
                continue

            try:
                raw = (
                    self._read_exact(proc.stdout, self.frame_bytes)
                    if proc.stdout
                    else b""
                )
            except Exception:
                raw = b""

            if len(raw) < self.frame_bytes:
                self.stats.read_fail += 1
                self._spawn_ffmpeg()
                time.sleep(0.5)
                continue

            arrived_ts = time.perf_counter()
            frame = (
                np.frombuffer(raw, dtype=np.uint8).reshape((self.h, self.w, 3)).copy()
            )
            loaded_ts = time.perf_counter()

            if self._latest_ts is not None:
                interval = loaded_ts - self._latest_ts
                fps = (1.0 / interval) if interval > 0 else None
            else:
                fps = None

            with self._lock:
                self._latest_frame = frame
                self._latest_ts = loaded_ts
                self._latest_seq += 1
                self.stats.read_latest_frame_id = self._latest_seq
                self.stats.read_frames += 1
                seq = self._latest_seq
                if seq == 1:
                    print("Start reading frame!")

            self._put_frame_queue((frame, seq, loaded_ts))
            end_ts = time.perf_counter()

            ts_logger = self.time_counter.add(seq)
            ts_logger.frame_reader.start = start_ts
            ts_logger.frame_reader.arrived = arrived_ts
            ts_logger.frame_reader.loaded = loaded_ts
            ts_logger.frame_reader.end = end_ts
            ts_logger.frame_read_fps = fps

        self._terminate_ffmpeg()

    def _put_frame_queue(self, item: tuple[np.ndarray, int, float]) -> None:
        # キューを使用しない場合
        if self._frame_queue is None:
            return

        # キューが空いてれば入れる
        try:
            self._frame_queue.put_nowait(item)
            return
        except queue.Full:
            pass

        # キューが満杯のとき、
        # flush_on_queue_full が False ならブロックして待つ
        if not self.flush_on_queue_full:
            while not self._stop.is_set():
                try:
                    self._frame_queue.put(item, timeout=0.2)
                    return
                except queue.Full:
                    continue
            return

        # flush_on_queue_full が True ならキューを空にしてから入れる
        print(f"Flush frame queue ({self.stats.queue_full_flushes + 1})")
        dropped = self._flush_frame_queue()
        self.stats.queue_full_flushes += 1
        self.stats.frames_dropped_on_queue_flush += dropped
        try:
            self._frame_queue.put_nowait(item)
        except queue.Full:
            raise RuntimeError(
                "Failed to put item into frame queue even after flushing"
            )

    def _flush_frame_queue(self) -> int:
        if self._frame_queue is None:
            return 0
        n = 0
        while True:
            try:
                self._frame_queue.get_nowait()
                n += 1
            except queue.Empty:
                break
        return n

    def _print_ffmpeg_error(self, proc: subprocess.Popen) -> None:
        try:
            if proc.stderr:
                err = proc.stderr.read().decode("utf-8", errors="ignore").strip()
                if err:
                    print("[FFMPEG-ERR]", err)
        except Exception:
            pass


class CV2VideoReader:
    def __init__(
        self,
        time_counter: TimeCounter,
        source: str,
        size: Tuple[int, int],
        ffmpeg_path: str = "ffmpeg",
        output_fps: Optional[float] = None,
        transport: Optional[str] = None,
        frame_queue_maxsize: int = 0,
        flush_on_queue_full: bool = True,
    ):
        self.time_counter = time_counter
        self.source = source
        self.is_rtsp = source.lower().startswith(("rtsp://", "rtsps://"))
        self.w, self.h = size
        self.ffmpeg_path = ffmpeg_path
        self.output_fps = output_fps
        self.transport = transport
        self.frame_queue_maxsize = frame_queue_maxsize

        self._lock = threading.Lock()
        self._stop = threading.Event()

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._prev_ffmpeg_capture_options: Optional[str] = None

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._latest_seq: int = 0

        self._frame_queue: Optional[queue.Queue[Tuple[np.ndarray, int, float]]] = None
        if frame_queue_maxsize > 0:
            self._frame_queue = queue.Queue(maxsize=frame_queue_maxsize)
        self.flush_on_queue_full = flush_on_queue_full

        self.stats = ReaderStats()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._release_capture()
        if self._thread:
            self._thread.join(timeout=3.0)

    def get_latest(self) -> Tuple[Optional[np.ndarray], int, float]:
        with self._lock:
            return self._latest_frame, self._latest_seq, self._latest_ts

    def get_next(self) -> Tuple[Optional[np.ndarray], Optional[int], Optional[float]]:
        if self._frame_queue is None:
            raise RuntimeError(
                "To use get_next, please set frame_queue_maxsize to 1 or higher."
            )
        try:
            frame, seq, ts = self._frame_queue.get(timeout=0.2)
            return frame, seq, ts
        except queue.Empty:
            return None, None, None

    def _configure_ffmpeg_capture_options(self) -> None:
        if not self.is_rtsp:
            return
        if self.transport is None:
            raise ValueError("transport is required for RTSP source")
        self._prev_ffmpeg_capture_options = os.environ.get(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS"
        )
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            f"rtsp_transport;{self.transport}|fflags;nobuffer|flags;low_delay"
        )

    def _restore_ffmpeg_capture_options(self) -> None:
        if not self.is_rtsp:
            return
        if self._prev_ffmpeg_capture_options is None:
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
        else:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                self._prev_ffmpeg_capture_options
            )
        self._prev_ffmpeg_capture_options = None

    def _open_capture(self) -> cv2.VideoCapture:
        self._release_capture()

        if not self.is_rtsp and not Path(self.source).exists():
            raise FileNotFoundError(f"Video file not found: {self.source}")

        self._configure_ffmpeg_capture_options()
        cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        if self.is_rtsp:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            self._restore_ffmpeg_capture_options()
            raise RuntimeError(f"Failed to open video source: {self.source}")

        self._cap = cap
        self.stats.restarts += 1
        return cap

    def _release_capture(self) -> None:
        cap = self._cap
        self._cap = None
        if cap is not None:
            cap.release()
        self._restore_ffmpeg_capture_options()

    def _resolve_target_fps(self, cap: cv2.VideoCapture) -> Optional[float]:
        if self.output_fps is not None and self.output_fps > 0:
            return self.output_fps
        if self.is_rtsp:
            return None
        native_fps = cap.get(cv2.CAP_PROP_FPS)
        if native_fps and native_fps > 0:
            return native_fps
        return 30.0

    def _reader_loop(self) -> None:
        target_fps: Optional[float] = None
        next_frame_ts = 0.0

        while not self._stop.is_set():
            start_ts = time.perf_counter()

            if self._cap is None or not self._cap.isOpened():
                try:
                    self._open_capture()
                    target_fps = self._resolve_target_fps(self._cap)
                    next_frame_ts = 0.0
                except Exception as exc:
                    print(f"[CV2-ERR] {exc}")
                    self.stats.read_fail += 1
                    time.sleep(0.5)
                    continue
                time.sleep(0.5)

            cap = self._cap
            if cap is None or not cap.isOpened():
                continue

            if target_fps is not None and target_fps > 0 and next_frame_ts > 0:
                wait = next_frame_ts - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)

            ret, raw_frame = cap.read()
            arrived_ts = time.perf_counter()

            if not ret or raw_frame is None:
                self.stats.read_fail += 1
                self._release_capture()
                time.sleep(0.5)
                continue

            frame = cv2.resize(raw_frame, (self.w, self.h))
            loaded_ts = time.perf_counter()

            if self._latest_ts > 0:
                interval = loaded_ts - self._latest_ts
                fps = (1.0 / interval) if interval > 0 else None
            else:
                fps = None

            with self._lock:
                self._latest_frame = frame
                self._latest_ts = loaded_ts
                self._latest_seq += 1
                self.stats.read_latest_frame_id = self._latest_seq
                self.stats.read_frames += 1
                seq = self._latest_seq
                if seq == 1:
                    print("Start reading frame!")

            self._put_frame_queue((frame, seq, loaded_ts))
            end_ts = time.perf_counter()

            ts_logger = self.time_counter.add(seq)
            ts_logger.frame_reader.start = start_ts
            ts_logger.frame_reader.arrived = arrived_ts
            ts_logger.frame_reader.loaded = loaded_ts
            ts_logger.frame_reader.end = end_ts
            ts_logger.frame_read_fps = fps

            if target_fps is not None and target_fps > 0:
                frame_interval = 1.0 / target_fps
                if next_frame_ts <= 0:
                    next_frame_ts = loaded_ts + frame_interval
                else:
                    next_frame_ts += frame_interval

        self._release_capture()

    def _put_frame_queue(self, item: tuple[np.ndarray, int, float]) -> None:
        if self._frame_queue is None:
            return

        try:
            self._frame_queue.put_nowait(item)
            return
        except queue.Full:
            pass

        if not self.flush_on_queue_full:
            while not self._stop.is_set():
                try:
                    self._frame_queue.put(item, timeout=0.2)
                    return
                except queue.Full:
                    continue
            return

        print(f"Flush frame queue ({self.stats.queue_full_flushes + 1})")
        dropped = self._flush_frame_queue()
        self.stats.queue_full_flushes += 1
        self.stats.frames_dropped_on_queue_flush += dropped
        try:
            self._frame_queue.put_nowait(item)
        except queue.Full:
            raise RuntimeError(
                "Failed to put item into frame queue even after flushing"
            )

    def _flush_frame_queue(self) -> int:
        if self._frame_queue is None:
            return 0
        n = 0
        while True:
            try:
                self._frame_queue.get_nowait()
                n += 1
            except queue.Empty:
                break
        return n

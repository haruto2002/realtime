"""cutout.pth で従来 BGR 経路と NV12 経路の速度比較.

cv2  (従来): VideoCapture(CPU decode) -> BGR resize -> P2PNetDetector
nv12 (新):   GStreamer HW decode -> packed NV12 -> P2PNetNV12Detector

使い方:
    uv run python bench_nv12.py --method both
    uv run python bench_nv12.py --method nv12 --warmup 30 --bench 60
    uv run python bench_nv12.py --method cv2  --cv2-warmup 3 --cv2-bench 15
"""

from __future__ import annotations

import argparse
import time

import cv2
import gi
import numpy as np
import torch

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from processor.detector.p2pnet import P2PNetDetector  # noqa: E402
from processor.detector.p2pnet_nv12 import P2PNetNV12Detector  # noqa: E402

SOURCE = "worldporter.MOV"
CFG = "processor/modules/detector/p2pnet/conf/p2p.yaml"
WEIGHT = "weights/p2pnet/cutout.pth"


def build_pipeline(path: str, w: int, h: int):
    """HW デコード + VIC リサイズ + NV12 出力の appsink パイプライン."""
    Gst.init(None)
    desc = (
        f"filesrc location={path} ! qtdemux ! h265parse ! nvv4l2decoder ! "
        f"nvvidconv ! video/x-raw,format=NV12,width={w},height={h} ! "
        f"appsink name=sink max-buffers=1 drop=true sync=false"
    )
    pipe = Gst.parse_launch(desc)
    sink = pipe.get_by_name("sink")
    pipe.set_state(Gst.State.PLAYING)
    return pipe, sink


class Nv12Grabber:
    """appsink から packed NV12 を pull (host numpy, 再利用バッファ)."""

    def __init__(self, sink, w: int, h: int):
        self.sink = sink
        self.w = w
        self.h = h
        self.nbytes = w * h * 3 // 2
        self._buf = np.empty(self.nbytes, dtype=np.uint8)

    def pull(self, timeout_s: float = 2.0) -> np.ndarray | None:
        sample = self.sink.emit("try-pull-sample", int(timeout_s * Gst.SECOND))
        if sample is None:
            return None
        buf = sample.get_buffer()
        ok, mapinfo = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            assert mapinfo.size >= self.nbytes, (
                f"buffer {mapinfo.size} < expected NV12 {self.nbytes}"
            )
            self._buf[:] = np.frombuffer(
                mapinfo.data, dtype=np.uint8, count=self.nbytes
            )
        finally:
            buf.unmap(mapinfo)
        return self._buf


def bench_nv12(det: P2PNetNV12Detector, h: int, w: int, n_warmup: int, n_bench: int):
    pipe, sink = build_pipeline(SOURCE, w, h)
    grabber = Nv12Grabber(sink, w, h)

    t_pull = t_infer = 0.0
    last_nv12 = last_res = None
    count = 0

    for i in range(n_warmup + n_bench):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        nv12 = grabber.pull()
        if nv12 is None:
            print("[nv12] EOS / no frame")
            break
        t1 = time.perf_counter()

        res = det.infer(nv12)
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        if i >= n_warmup:
            t_pull += t1 - t0
            t_infer += t2 - t1
            count += 1
            last_nv12, last_res = nv12.copy(), res

    pipe.set_state(Gst.State.NULL)

    if count:
        e2e = (t_pull + t_infer) / count
        print(
            f"[nv12] frames={count}  "
            f"pull={t_pull / count * 1e3:.1f}ms  "
            f"infer(pre+model)={t_infer / count * 1e3:.1f}ms  "
            f"e2e={e2e * 1e3:.1f}ms ({1 / e2e:.1f} fps)"
        )
        print(f"[nv12] last frame detections: {last_res.shape[0]}")

    if last_nv12 is not None:
        # 可視化用に NV12 -> BGR (CPU, OpenCV)
        yuv = last_nv12.reshape(h * 3 // 2, w)
        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
        cv2.imwrite("output_nv12.jpg", det.display_result(bgr, last_res))
        print("[nv12] wrote output_nv12.jpg")


def bench_cv2(det: P2PNetDetector, h: int, w: int, n_warmup: int, n_bench: int):
    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        print(f"[cv2] cannot open {SOURCE}")
        return

    t_read = t_resize = t_infer = 0.0
    last_bgr = last_res = None
    count = 0

    for i in range(n_warmup + n_bench):
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            print("[cv2] EOS / read failed")
            break
        t1 = time.perf_counter()

        bgr = cv2.resize(frame, (w, h))
        t2 = time.perf_counter()

        res = det.infer(bgr)
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        if i >= n_warmup:
            t_read += t1 - t0
            t_resize += t2 - t1
            t_infer += t3 - t2
            count += 1
            last_bgr, last_res = bgr, res

    cap.release()

    if count:
        e2e = (t_read + t_resize + t_infer) / count
        print(
            f"[cv2 ] frames={count}  "
            f"read(decode)={t_read / count * 1e3:.1f}ms  "
            f"resize={t_resize / count * 1e3:.1f}ms  "
            f"infer(pre+model)={t_infer / count * 1e3:.1f}ms  "
            f"e2e={e2e * 1e3:.1f}ms ({1 / e2e:.1f} fps)"
        )
        print(f"[cv2 ] last frame detections: {last_res.shape[0]}")

    if last_bgr is not None:
        cv2.imwrite("output_cv2.jpg", det.display_result(last_bgr, last_res))
        print("[cv2 ] wrote output_cv2.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["nv12", "cv2", "both"], default="both")
    parser.add_argument("--weight", default=WEIGHT)
    parser.add_argument("--cfg", default=CFG)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--threshold", type=float, default=0.5)
    # GStreamer / cv2 が吐くフレームサイズ (= detector.img_size)
    parser.add_argument(
        "--frame-size", type=int, nargs=2, default=[1080, 1920], metavar=("H", "W")
    )
    # モデル入力サイズ (= detector.input_size, 128 の倍数に丸められる)
    parser.add_argument(
        "--input-size", type=int, nargs=2, default=[1080, 1920], metavar=("H", "W")
    )
    parser.add_argument("--warmup", type=int, default=30, help="nv12 warmup")
    parser.add_argument("--bench", type=int, default=60, help="nv12 bench frames")
    parser.add_argument("--cv2-warmup", type=int, default=3)
    parser.add_argument("--cv2-bench", type=int, default=15)
    args = parser.parse_args()

    h, w = int(args.frame_size[0]), int(args.frame_size[1])
    input_size = [int(args.input_size[0]), int(args.input_size[1])]
    common = dict(
        cfg_path=args.cfg,
        weight_path=args.weight,
        device="cuda:0",
        dtype=args.dtype,
        threshold=args.threshold,
        img_size=[h, w],
        input_size=input_size,
    )

    if args.method in ("nv12", "both"):
        print(f"[setup] loading P2PNetNV12Detector ({args.weight}) ...")
        nv12_det = P2PNetNV12Detector(**common)
        bench_nv12(nv12_det, h, w, args.warmup, args.bench)

    if args.method in ("cv2", "both"):
        print(f"[setup] loading P2PNetDetector ({args.weight}) ...")
        cv2_det = P2PNetDetector(**common)
        bench_cv2(cv2_det, h, w, args.cv2_warmup, args.cv2_bench)


if __name__ == "__main__":
    main()

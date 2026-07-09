"""NVMM/NV12 取得のプロトタイプ (Path A) と従来 cv2 法の比較計測.

nv12 (本版): GStreamer で nvv4l2decoder(HW) + nvvidconv(VIC) で 8K->4K + NV12 出力
      -> NV12(12.4MB) を GPU へ転送 -> GPU 上で NV12->BGR(uint8) 変換
      -> fused エンジンへ直接投入
cv2  (従来): cv2.VideoCapture(=ffmpeg CPU デコード) -> BGR -> CPU resize
      -> trt_det.infer (H2D + fused エンジン)

色変換は BT.709 フルレンジ (ソースが yuvj420p のため)。

使い方:
    uv run python tmp.py --method both
    uv run python tmp.py --method nv12 --warmup 100 --bench 100
    uv run python tmp.py --method cv2  --cv2-warmup 3 --cv2-bench 20
"""

import argparse
import time

import cv2
import gi
import numpy as np
import torch

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from processor.detector.p2pnet_trt import P2PNetTRTDetector  # noqa: E402

SOURCE = "worldporter.MOV"

# BT.709 フルレンジ YUV(0-255) -> RGB 係数
_A_V_R = 1.5748
_A_U_G = 0.1873
_A_V_G = 0.4681
_A_U_B = 1.8556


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
    """appsink から NV12 を pull し、再利用 pinned バッファ経由で GPU に載せる."""

    def __init__(self, sink, w: int, h: int, device):
        self.sink = sink
        self.w = w
        self.h = h
        self.device = device
        self.nbytes = w * h * 3 // 2
        # pinned staging (H2D 高速化のため使い回す)
        self._staging = torch.empty(self.nbytes, dtype=torch.uint8, pin_memory=True)
        self._staging_np = self._staging.numpy()

    def pull_to_gpu(self, timeout_s: float = 2.0):
        """1 フレーム取得して NV12 の 1D uint8 GPU テンソルを返す (EOS 時 None)."""
        sample = self.sink.emit("try-pull-sample", int(timeout_s * Gst.SECOND))
        if sample is None:
            return None
        buf = sample.get_buffer()
        ok, mapinfo = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            assert mapinfo.size >= self.nbytes, (
                f"buffer {mapinfo.size} < expected NV12 {self.nbytes} (stride padding?)"
            )
            self._staging_np[:] = np.frombuffer(
                mapinfo.data, dtype=np.uint8, count=self.nbytes
            )
        finally:
            buf.unmap(mapinfo)
        return self._staging.to(self.device, non_blocking=True)


def nv12_to_bgr_uint8(nv12_1d: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """NV12(packed, GPU uint8 1D) -> (1,H,W,3) uint8 BGR (BT.709 full-range)."""
    y_size = h * w
    y = nv12_1d[:y_size].view(h, w).float()
    uv = nv12_1d[y_size:].view(h // 2, w // 2, 2).float()
    u = uv[..., 0] - 128.0
    v = uv[..., 1] - 128.0
    # クロマを最近傍で 2x アップサンプル
    u = u.repeat_interleave(2, 0).repeat_interleave(2, 1)
    v = v.repeat_interleave(2, 0).repeat_interleave(2, 1)
    r = y + _A_V_R * v
    g = y - _A_U_G * u - _A_V_G * v
    b = y + _A_U_B * u
    bgr = torch.stack([b, g, r], dim=-1).clamp_(0, 255).to(torch.uint8)
    return bgr.unsqueeze(0)  # (1,H,W,3)


def infer_from_gpu_bgr(det: P2PNetTRTDetector, bgr_uint8: torch.Tensor) -> np.ndarray:
    """GPU 上の (1,H,W,3) uint8 BGR を fused エンジンへ直接投入して推論."""
    assert det.fused_preprocess, "この経路は fused エンジン専用"
    # bgr_uint8 は呼び出し側 (デフォルト) ストリームで生成されるため、
    # det.stream がその完了を待ってからコピー/実行する (ストリーム競合回避)。
    det.stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(det.stream):
        det.buffers[det.input_name].copy_(bgr_uint8, non_blocking=True)
        det.context.execute_async_v3(det.stream.cuda_stream)
    det.stream.synchronize()
    scores = det.buffers["scores"][0]
    points = det.buffers["points"][0]
    return det.post_process(scores, points)


def bench_nv12(trt_det, device, h, w, n_warmup, n_bench):
    """GStreamer(HW) + NV12 -> GPU 変換 -> fused エンジン経路の計測."""
    pipe, sink = build_pipeline(SOURCE, w, h)
    grabber = Nv12Grabber(sink, w, h, device)

    t_pull = t_conv = t_infer = 0.0
    last_bgr = last_res = None
    count = 0

    for i in range(n_warmup + n_bench):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        nv12 = grabber.pull_to_gpu()
        if nv12 is None:
            print("[nv12] EOS / no frame")
            break
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        bgr = nv12_to_bgr_uint8(nv12, h, w)
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        res = infer_from_gpu_bgr(trt_det, bgr)
        t3 = time.perf_counter()

        if i >= n_warmup:
            t_pull += t1 - t0
            t_conv += t2 - t1
            t_infer += t3 - t2
            count += 1
            last_bgr, last_res = bgr, res

    pipe.set_state(Gst.State.NULL)

    if count:
        e2e = (t_pull + t_conv + t_infer) / count
        print(
            f"[nv12] frames={count}  "
            f"pull={t_pull / count * 1e3:.1f}ms  "
            f"nv12->bgr={t_conv / count * 1e3:.1f}ms  "
            f"infer(H2D+engine)={t_infer / count * 1e3:.1f}ms  "
            f"e2e={e2e * 1e3:.1f}ms ({1 / e2e:.1f} fps)"
        )
        print(f"[nv12] last frame detections: {last_res.shape[0]}")

    if last_bgr is not None:
        frame = np.ascontiguousarray(last_bgr[0].cpu().numpy())  # (H,W,3) BGR
        cv2.imwrite("output_nv12.jpg", trt_det.display_result(frame, last_res))
        print("[nv12] wrote output_nv12.jpg")


def bench_cv2(trt_det, h, w, n_warmup, n_bench):
    """従来法: cv2.VideoCapture(ffmpeg CPU デコード) -> resize -> infer の計測."""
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

        res = trt_det.infer(bgr)  # 内部で H2D + fused エンジン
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
            f"infer(H2D+engine)={t_infer / count * 1e3:.1f}ms  "
            f"e2e={e2e * 1e3:.1f}ms ({1 / e2e:.1f} fps)"
        )
        print(f"[cv2 ] last frame detections: {last_res.shape[0]}")

    if last_bgr is not None:
        cv2.imwrite("output_cv2.jpg", trt_det.display_result(last_bgr, last_res))
        print("[cv2 ] wrote output_cv2.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", choices=["nv12", "cv2", "both"], default="both"
    )
    parser.add_argument("--engine", default="weights/p2pnet/cutout_fhd_fused.engine")
    parser.add_argument(
        "--trt-img-size", type=int, nargs=2, default=[1080, 1920], metavar=("H", "W")
    )
    parser.add_argument("--warmup", type=int, default=100, help="nv12 のウォームアップ数")
    parser.add_argument("--bench", type=int, default=100, help="nv12 の計測フレーム数")
    # cv2 は 8K HEVC を CPU デコードするため重い -> 既定を小さく
    parser.add_argument("--cv2-warmup", type=int, default=3)
    parser.add_argument("--cv2-bench", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    h, w = int(args.trt_img_size[0]), int(args.trt_img_size[1])

    # 検出点を表示フレームに合わせるため raw=trt にする (プロトタイプ用)
    trt_det = P2PNetTRTDetector(
        engine_path=args.engine,
        device="cuda:0",
        threshold=0.5,
        raw_img_size=[h, w],
        trt_img_size=[h, w],
    )

    if args.method in ("nv12", "both"):
        bench_nv12(trt_det, device, h, w, args.warmup, args.bench)
    if args.method in ("cv2", "both"):
        bench_cv2(trt_det, h, w, args.cv2_warmup, args.cv2_bench)


if __name__ == "__main__":
    main()

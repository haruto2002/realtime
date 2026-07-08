"""Stage-by-stage benchmark for the P2PNet TensorRT path."""

import argparse
import time

import numpy as np
import torch

from processor.detector.p2pnet_trt import P2PNetTRTDetector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="weights/p2pnet/cutout_8k.engine")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--img-size", type=int, nargs=2, default=[4320, 7680])
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    detector = P2PNetTRTDetector(
        engine_path=args.engine,
        device=args.device,
        threshold=0.5,
        img_size=args.img_size,
    )

    frame = np.random.randint(
        0, 255, (args.img_size[0], args.img_size[1], 3), dtype=np.uint8
    )

    t_pre, t_inf, t_post = [], [], []
    for i in range(args.warmup + args.iters):
        torch.cuda.synchronize()
        s = time.perf_counter()
        inp = detector.preprocess(frame)
        in_buf = detector.buffers[detector.input_name]
        in_buf.copy_(inp)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.cuda.stream(detector.stream):
            detector.context.execute_async_v3(detector.stream.cuda_stream)
        detector.stream.synchronize()
        t1 = time.perf_counter()

        scores = detector.buffers["scores"][0]
        points = detector.buffers["points"][0]
        result = detector.post_process(scores, points)
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        if i >= args.warmup:
            t_pre.append((t0 - s) * 1000)
            t_inf.append((t1 - t0) * 1000)
            t_post.append((t2 - t1) * 1000)

    def stat(name, xs):
        xs = np.array(xs)
        print(
            f"  {name:12s} mean={xs.mean():7.2f} ms  min={xs.min():7.2f}  max={xs.max():7.2f}"
        )

    total = np.array(t_pre) + np.array(t_inf) + np.array(t_post)
    print(f"[bench-trt] img={tuple(args.img_size)} resize={detector.resize_size}")
    stat("preprocess", t_pre)
    stat("inference", t_inf)
    stat("postprocess", t_post)
    stat("TOTAL", total)
    print(f"  approx FPS = {1000.0 / total.mean():.2f}")


if __name__ == "__main__":
    main()

"""Stage-by-stage benchmark for the PyTorch P2PNet path.

Times preprocess / inference / postprocess separately so we can see which part
dominates before optimizing. Run on the GPU box:

    uv run python bench_p2pnet.py --img-size 4320 7680 --iters 30
"""

import argparse
import time

import numpy as np
import torch

from processor.detector.p2pnet import P2PNetDetector


def cuda_sync(device):
    if torch.cuda.is_available() and "cuda" in str(device):
        torch.cuda.synchronize()


# uv run python bench_p2pnet.py --img-size 2160 3840 --iters 100 --warmup 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg", default="processor/modules/detector/p2pnet/conf/p2p.yaml"
    )
    parser.add_argument("--weight", default="weights/p2pnet/cutout.pth")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--img-size", type=int, nargs=2, default=[4320, 7680])
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    detector = P2PNetDetector(
        cfg_path=args.cfg,
        weight_path=args.weight,
        device=args.device,
        dtype=args.dtype,
        threshold=0.5,
        img_size=args.img_size,
    )

    frame = np.random.randint(
        0, 255, (args.img_size[0], args.img_size[1], 3), dtype=np.uint8
    )

    # Monkey-patch-free staged timing: replicate infer() internals.
    t_pre, t_inf, t_post = [], [], []
    n_dets = 0

    for i in range(args.warmup + args.iters):
        cuda_sync(args.device)
        s = time.perf_counter()
        inp = detector.preprocess(frame)
        cuda_sync(args.device)
        t0 = time.perf_counter()

        with torch.no_grad(), torch.autocast(args.device, dtype=detector.dtype):
            outputs = detector.detector(inp)
            scores = torch.softmax(outputs["pred_logits"], dim=-1)[0, :, 1]
            points = outputs["pred_points"][0]
        cuda_sync(args.device)
        t1 = time.perf_counter()

        result = detector.post_process(scores, points)
        cuda_sync(args.device)
        t2 = time.perf_counter()

        if i >= args.warmup:
            t_pre.append((t0 - s) * 1000)
            t_inf.append((t1 - t0) * 1000)
            t_post.append((t2 - t1) * 1000)
            n_dets = result.shape[0]

    def stat(name, xs):
        xs = np.array(xs)
        print(
            f"  {name:12s} mean={xs.mean():7.2f} ms  min={xs.min():7.2f}  max={xs.max():7.2f}"
        )

    total = np.array(t_pre) + np.array(t_inf) + np.array(t_post)
    print(
        f"[bench] img={tuple(args.img_size)} resize={detector.resize_size} dtype={args.dtype}"
    )
    print(f"[bench] anchor points N (last) dets={n_dets}")
    stat("preprocess", t_pre)
    stat("inference", t_inf)
    stat("postprocess", t_post)
    stat("TOTAL", total)
    print(f"  approx FPS = {1000.0 / total.mean():.2f}")


if __name__ == "__main__":
    main()

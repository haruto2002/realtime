"""P2PNet / YOLO の推論速度ベンチマーク。

bench.jpg を指定解像度(デフォルト 8K)に拡大し、各 detector 設定で
warmup 後の平均推論時間と FPS を計測する。存在しない weight / engine は
スキップする。最後に P2PNet + YOLO を直列 / 並列で回した場合の
フレームあたり時間も計測する。

使い方:
    uv run python bench_infer.py
    uv run python bench_infer.py --yolo-trt          # yolo26x.engine を使用
    uv run python bench_infer.py --img-size 2160 3840
"""

import argparse
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

_REPO_ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="P2PNet / YOLO inference benchmark")
    parser.add_argument(
        "--img-size", type=int, nargs=2, default=[4320, 7680], metavar=("H", "W")
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--yolo-trt",
        action="store_true",
        help="force use_trt=true for the YOLO config (requires yolo26x.engine)",
    )
    return parser.parse_args()


def load_image(height: int, width: int) -> np.ndarray:
    path = _REPO_ROOT / "bench.jpg"
    assert path.exists(), f"Benchmark image not found: {path}"
    img = cv2.imread(str(path))
    return cv2.resize(img, (width, height))


def build(cfg_path: str, overrides: dict | None = None):
    cfg = OmegaConf.load(_REPO_ROOT / cfg_path)
    if overrides:
        for key, value in overrides.items():
            OmegaConf.update(cfg, key, value)
    return instantiate(cfg)


def bench_fn(name: str, fn, warmup: int, iters: int):
    times = []
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        if i >= warmup:
            times.append(dt * 1000)
    arr = np.array(times)
    print(
        f"{name:<42s} mean {arr.mean():7.1f} ms | median {np.median(arr):7.1f} ms | "
        f"min {arr.min():7.1f} ms | {1000.0 / arr.mean():5.2f} FPS",
        flush=True,
    )
    return arr.mean()


def main():
    args = parse_args()
    h, w = args.img_size
    image = load_image(h, w)
    print(f"input frame: {image.shape[1]}x{image.shape[0]} (WxH), BGR uint8")
    print(f"warmup={args.warmup}, iters={args.iters}\n")

    detectors = {}

    candidates = [
        (
            "P2PNet PyTorch FP16 (compile)",
            "tokyo_detect/conf/p2p.yaml",
            {"detector.img_size": [h, w]},
            _REPO_ROOT / "weights/p2pnet/cutout.pth",
        ),
        (
            "P2PNet TensorRT FP16",
            "tokyo_detect/conf/p2p_trt.yaml",
            {"detector.img_size": [h, w]},
            _REPO_ROOT / "weights/p2pnet/cutout_8k.engine",
        ),
        (
            "P2PNet TRT INT8 (fused preprocess)",
            "tokyo_detect/conf/p2p_trt.yaml",
            {
                "detector.img_size": [h, w],
                "detector.engine_path": "weights/p2pnet/cutout_8k_int8.engine",
            },
            _REPO_ROOT / "weights/p2pnet/cutout_8k_int8.engine",
        ),
        (
            "YOLO26x .pt FP16" if not args.yolo_trt else "YOLO26x TensorRT engine",
            "tokyo_detect/conf/yolo.yaml",
            {"detector.use_trt": args.yolo_trt},
            _REPO_ROOT
            / (
                "weights/yolo26/yolo26x.engine"
                if args.yolo_trt
                else "weights/yolo26/yolo26x.pt"
            ),
        ),
    ]

    for name, cfg_path, overrides, required in candidates:
        if not required.exists():
            print(f"{name:<42s} SKIP (missing {required.relative_to(_REPO_ROOT)})")
            continue
        try:
            det = build(cfg_path, overrides)
            bench_fn(name, lambda: det.infer(image), args.warmup, args.iters)
            detectors[name] = det
        except Exception:
            print(f"{name:<42s} FAILED")
            traceback.print_exc()

    # combined P2PNet + YOLO: serial vs parallel (mirrors MotProcessor)
    p2p_priority = [
        "P2PNet TRT INT8 (fused preprocess)",
        "P2PNet TensorRT FP16",
        "P2PNet PyTorch FP16 (compile)",
    ]
    p2p = next((detectors[n] for n in p2p_priority if n in detectors), None)
    yolo = next((detectors[k] for k in detectors if "YOLO" in k), None)

    if p2p is not None and yolo is not None:
        print()
        bench_fn(
            "P2PNet + YOLO serial",
            lambda: [p2p.infer(image), yolo.infer(image)],
            args.warmup,
            args.iters,
        )
        pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="detector")
        bench_fn(
            "P2PNet + YOLO parallel (2 streams)",
            lambda: list(pool.map(lambda d: d.infer(image), [p2p, yolo])),
            args.warmup,
            args.iters,
        )
        pool.shutdown(wait=False)


if __name__ == "__main__":
    main()

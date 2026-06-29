"""Smoke test / benchmark for the P2PNet TensorRT backend (run on the GPU box).

Prereq:
    1. uv run python export_p2pnet_onnx.py --img-size 4320 7680 \
           --out weights/p2pnet/cutout_8k.onnx --device cpu
    2. uv run python build_p2pnet_engine.py \
           --onnx weights/p2pnet/cutout_8k.onnx \
           --engine weights/p2pnet/cutout_8k.engine --fp16
    3. uv run python debug_trt.py
"""

import time

import numpy as np

from processor.detector.p2pnet_trt import P2PNetTRTDetector

if __name__ == "__main__":
    detector = P2PNetTRTDetector(
        engine_path="weights/p2pnet/cutout_8k.engine",
        device="cuda:0",
        threshold=0.5,
        img_size=[4320, 7680],
    )

    frame = np.random.randint(0, 255, (4320, 7680, 3), dtype=np.uint8)

    # warmup
    for _ in range(3):
        detector.infer(frame)

    n = 0
    while True:
        if n % 10 == 0:
            s = time.time()
        n += 1
        dets = detector.infer(frame)
        if n % 10 == 0:
            e = time.time()
            print(
                f"Time taken: {(e - s) / 10 * 1000:.2f} ms | dets: {dets.shape}"
            )

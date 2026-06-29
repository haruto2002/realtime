import time

import numpy as np

from processor.detector.p2pnet import P2PNetDetector

if __name__ == "__main__":
    detector_a = P2PNetDetector(
        cfg_path="processor/modules/detector/p2pnet/conf/p2p.yaml",
        weight_path="weights/p2pnet/cutout.pth",
        device="cuda:0",
        dtype="float16",
        threshold=0.5,
        img_size=[2160, 3840],
    )
    # detector_b = P2PNetDetector(
    #     cfg_path="processor/modules/detector/p2pnet/conf/p2p.yaml",
    #     weight_path="weights/p2pnet/cutout.pth",
    #     device="cuda:0",
    #     dtype="float16",
    #     threshold=0.5,
    #     img_size=[2160, 3840],
    # )
    frame = np.random.randint(0, 255, (4320, 7680, 3), dtype=np.uint8)
    n = 0
    while True:
        if n % 10 == 0:
            s = time.time()
        n += 1
        dets_a = detector_a.infer(frame)
        if n % 10 == 0:
            e = time.time()
            print(f"Time taken: {(e - s) / 10 * 1000} ms")

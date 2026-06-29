"""Compare PyTorch vs optimized TensorRT P2PNet outputs."""

import argparse

import cv2
import numpy as np
import torch

from processor.detector.p2pnet import P2PNetDetector
from processor.detector.p2pnet_trt import P2PNetTRTDetector

# BGR
_COLOR_MATCHED_TRT = (0, 0, 255)  # red
_COLOR_UNMATCHED_TRT = (255, 0, 0)  # blue
_COLOR_UNMATCHED_TORCH = (0, 255, 0)  # green


def match_detections(torch_dets, trt_dets, tol=15.0):
    """Greedy nearest-neighbor matching from torch to trt.

    Returns:
        matched count, set of matched torch indices, set of matched trt indices
    """
    n_torch = len(torch_dets)
    n_trt = len(trt_dets)
    matched_torch: set[int] = set()
    matched_trt: set[int] = set()

    if n_torch == 0 or n_trt == 0:
        return 0, matched_torch, matched_trt

    pa = torch_dets[:, :2]
    pb = trt_dets[:, :2]
    used_trt = np.zeros(n_trt, dtype=bool)

    for i, p in enumerate(pa):
        d = np.linalg.norm(pb - p, axis=1)
        d[used_trt] = np.inf
        j = int(np.argmin(d))
        if d[j] < tol:
            used_trt[j] = True
            matched_torch.add(i)
            matched_trt.add(j)

    return len(matched_torch), matched_torch, matched_trt


def _circle_radius(img: np.ndarray) -> int:
    return max(3, min(img.shape[:2]) // 400)


def visualize_match(
    img: np.ndarray,
    res_torch: np.ndarray,
    res_trt: np.ndarray,
    matched_torch: set[int],
    matched_trt: set[int],
    out_path: str,
):
    """Draw matched/unmatched detections on a copy of img."""
    vis = img.copy()
    r = _circle_radius(img)

    for i, (x, y, *_score) in enumerate(res_torch):
        if i not in matched_torch:
            cv2.circle(vis, (int(x), int(y)), r, _COLOR_UNMATCHED_TORCH, -1)

    for i, (x, y, *_score) in enumerate(res_trt):
        if i not in matched_trt:
            cv2.circle(vis, (int(x), int(y)), r, _COLOR_UNMATCHED_TRT, -1)

    for i, (x, y, *_score) in enumerate(res_trt):
        if i in matched_trt:
            cv2.circle(vis, (int(x), int(y)), r, _COLOR_MATCHED_TRT, -1)

    legend_y = 30
    cv2.putText(
        vis,
        "red: matched trt  blue: unmatched trt  green: unmatched torch",
        (10, legend_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        "red: matched trt  blue: unmatched trt  green: unmatched torch",
        (10, legend_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    cv2.imwrite(out_path, vis)
    print(f"[vis] wrote {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-size", type=int, nargs=2, default=[4320, 7680])
    parser.add_argument("--engine", default="weights/p2pnet/cutout_8k.engine")
    parser.add_argument("--image", default="bench.jpg")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--tol", type=float, default=15.0, help="Match tolerance in pixels"
    )
    args = parser.parse_args()

    img = cv2.imread(args.image)
    img = cv2.resize(
        img, (args.img_size[1], args.img_size[0]), interpolation=cv2.INTER_LINEAR
    )

    torch_det = P2PNetDetector(
        cfg_path="processor/modules/detector/p2pnet/conf/p2p.yaml",
        weight_path="weights/p2pnet/cutout.pth",
        device="cuda:0",
        dtype="float16",
        threshold=args.threshold,
        img_size=args.img_size,
    )
    res_torch = torch_det.infer(img)
    print(f"[torch] dets={res_torch.shape[0]}")

    img_copy = img.copy()
    det_vis = torch_det.display_result(img_copy, res_torch)
    cv2.imwrite("baseline_torch.jpg", det_vis)

    del torch_det
    torch.cuda.empty_cache()

    trt_det = P2PNetTRTDetector(
        engine_path=args.engine,
        device="cuda:0",
        threshold=args.threshold,
        img_size=args.img_size,
    )
    res_trt = trt_det.infer(img)
    print(f"[trt]   dets={res_trt.shape[0]}")

    m, matched_torch, matched_trt = match_detections(res_torch, res_trt, tol=args.tol)
    print(f"[match] matched={m} / torch={len(res_torch)} trt={len(res_trt)}")
    if len(res_torch):
        print(
            f"[match] recall={m / len(res_torch):.3f}  "
            f"precision={m / max(len(res_trt), 1):.3f}  tol={args.tol}px"
        )

    trt_name = args.engine.split("/")[-1].split(".")[0]
    out_path = f"{trt_name}_TP{m}_FP{len(res_trt) - m}_FN{len(res_torch) - m}.jpg"

    visualize_match(
        img,
        res_torch,
        res_trt,
        matched_torch,
        matched_trt,
        out_path,
    )


if __name__ == "__main__":
    main()

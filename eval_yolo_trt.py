"""YOLO26 TensorRT evaluation: speed + accuracy vs PyTorch baseline (IoU matching).

Mirrors the P2PNet evaluation flow:
  - validate_trt.py  -> accuracy (baseline vs candidate, with a match threshold)
  - bench_p2pnet.py  -> inference latency

For YOLO, bounding boxes are matched with IoU (default 0.5) instead of pixel
distance. The PyTorch ``.pt`` model is the reference (like P2PNet torch baseline).

Examples:
    uv run python eval_yolo_trt.py --model-size l
    uv run python eval_yolo_trt.py --all-sizes --fhd-input
    uv run python eval_yolo_trt.py --model-size l --iou 0.75
"""

from __future__ import annotations

import argparse
import gc
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import subprocess
import sys

from processor.detector.yolo26 import LABEL_MAP_ID_TO_NAME

_REPO = Path(__file__).resolve().parent
_WDIR = _REPO / "weights/yolo26"
_DEFAULT_OUT_DIR = _REPO / "trt_out" / "yolo"

# BGR
_COLOR_TP = (0, 255, 0)
_COLOR_FP = (0, 0, 255)
_COLOR_FN = (255, 0, 0)

VEHICLE_CLASSES = [1, 2, 3, 5, 6, 7]
ALL_SIZES = ["n", "s", "m", "l", "x"]


def parse_args():
    p = argparse.ArgumentParser(description="YOLO26 TRT speed & IoU accuracy eval")
    p.add_argument("--model-size", default="l", choices=ALL_SIZES)
    p.add_argument("--all-sizes", action="store_true", help="evaluate n/s/m/l/x")
    p.add_argument("--image", default="bench.jpg")
    p.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        default=None,
        metavar=("H", "W"),
        help="resize bench image to HxW (default: native resolution)",
    )
    p.add_argument(
        "--fhd-input",
        action="store_true",
        help="also benchmark FHD engines on 1920x1080 resized input",
    )
    p.add_argument(
        "--qfhd-input",
        action="store_true",
        help="also benchmark QFHD engines on 960x540 resized input (FHD 1/4)",
    )
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5, help="IoU threshold for matching")
    p.add_argument("--classes", type=int, nargs="*", default=VEHICLE_CLASSES)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument(
        "--save-vis",
        action="store_true",
        help="save detection visualizations under --out-dir",
    )
    p.add_argument(
        "--out-dir",
        default=str(_DEFAULT_OUT_DIR),
        help="output directory for visualizations (default: trt_out/yolo)",
    )
    p.add_argument(
        "--vis-only",
        action="store_true",
        help="skip speed benchmark; only run inference and save visualizations",
    )
    return p.parse_args()


def load_image(path: Path, img_size: tuple[int, int] | None) -> np.ndarray:
    img = cv2.imread(str(path))
    assert img is not None, f"failed to read image: {path}"
    if img_size is not None:
        h, w = img_size
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    return img


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def filter_classes(dets: np.ndarray, classes: list[int]) -> np.ndarray:
    if dets.size == 0:
        return dets.reshape(0, 6)
    mask = np.isin(dets[:, 4], classes)
    return dets[mask]


def match_boxes(
    ref: np.ndarray, pred: np.ndarray, iou_thresh: float
) -> tuple[int, float, float]:
    tp, recall, precision, _, _ = match_boxes_detailed(ref, pred, iou_thresh)
    return tp, recall, precision


def match_boxes_detailed(
    ref: np.ndarray, pred: np.ndarray, iou_thresh: float
) -> tuple[int, float, float, set[int], set[int]]:
    n_ref, n_pred = len(ref), len(pred)
    if n_ref == 0:
        return 0, 0.0, (0.0 if n_pred == 0 else 0.0), set(), set()
    if n_pred == 0:
        return 0, 0.0, 0.0, set(), set()

    matched_ref: set[int] = set()
    matched_pred: set[int] = set()
    order = np.argsort(-pred[:, 5])

    for j in order:
        best_iou = 0.0
        best_i = -1
        cls_j = int(pred[j, 4])
        for i in range(n_ref):
            if i in matched_ref or int(ref[i, 4]) != cls_j:
                continue
            iou = box_iou(ref[i, :4], pred[j, :4])
            if iou > best_iou:
                best_iou = iou
                best_i = i
        if best_i >= 0 and best_iou >= iou_thresh:
            matched_ref.add(best_i)
            matched_pred.add(int(j))

    tp = len(matched_pred)
    recall = tp / n_ref
    precision = tp / n_pred
    return tp, recall, precision, matched_ref, matched_pred


def _box_color(label_id: int) -> tuple[int, int, int]:
    lid = int(label_id)
    return (int((37 * lid) % 255), int((17 * lid) % 255), int((29 * lid) % 255))


def _line_thickness(image: np.ndarray) -> int:
    return max(2, min(image.shape[:2]) // 600)


def draw_detections(image: np.ndarray, dets: np.ndarray) -> np.ndarray:
    vis = image.copy()
    thick = _line_thickness(vis)
    for left, top, right, bottom, label, score in dets:
        x1, y1, x2, y2 = map(int, [left, top, right, bottom])
        color = _box_color(label)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
        name = LABEL_MAP_ID_TO_NAME.get(int(label), str(int(label)))
        cv2.putText(
            vis,
            f"{name} {score:.2f}",
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
    return vis


def visualize_iou_match(
    image: np.ndarray,
    ref: np.ndarray,
    pred: np.ndarray,
    iou_thresh: float,
) -> np.ndarray:
    _, _, _, matched_ref, matched_pred = match_boxes_detailed(ref, pred, iou_thresh)
    vis = image.copy()
    thick = _line_thickness(vis)

    for i, (left, top, right, bottom, _label, _score) in enumerate(ref):
        if i in matched_ref:
            continue
        x1, y1, x2, y2 = map(int, [left, top, right, bottom])
        cv2.rectangle(vis, (x1, y1), (x2, y2), _COLOR_FN, thick)

    for j, (left, top, right, bottom, label, score) in enumerate(pred):
        x1, y1, x2, y2 = map(int, [left, top, right, bottom])
        color = _COLOR_TP if j in matched_pred else _COLOR_FP
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
        name = LABEL_MAP_ID_TO_NAME.get(int(label), str(int(label)))
        cv2.putText(
            vis,
            f"{name} {score:.2f}",
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        vis,
        "green=TP  red=FP  blue=FN (vs PyTorch baseline)",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return vis


def vis_slug(label: str) -> str:
    return (
        label.lower()
        .replace("pytorch fp16 (.pt)", "pytorch_fp16")
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(".", "")
    )


def save_visualization(
    image: np.ndarray,
    *,
    out_dir: Path,
    model_size: str,
    section_tag: str,
    label: str,
    ref: np.ndarray,
    pred: np.ndarray,
    is_baseline: bool,
    iou_thresh: float,
    recall: float,
) -> Path:
    out_dir = out_dir / f"yolo26{model_size}" / section_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    vis = draw_detections(image, pred) if is_baseline else visualize_iou_match(
        image, ref, pred, iou_thresh
    )
    out_path = out_dir / f"{vis_slug(label)}_dets{len(pred)}_recall{recall:.2f}.jpg"
    cv2.imwrite(str(out_path), vis)
    return out_path


def release_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


class InferRunner:
    """Lightweight YOLO runner for eval (no square imgsz warmup)."""

    def __init__(
        self,
        weight_path: Path,
        device: str,
        conf: float,
        classes: list[int],
        img_long_side: int | None,
        half: bool = True,
    ):
        self.weight_path = weight_path
        self.is_engine = weight_path.suffix == ".engine"
        self.device = device
        self.is_cuda = "cuda" in str(device)
        self.conf = conf
        self.classes = classes
        self.img_long_side = img_long_side
        self.half = half and self.is_cuda
        self.model = YOLO(str(weight_path), task="detect")
        if not self.is_engine:
            self.model.to(device)

    def _imgsz_kwargs(self) -> dict:
        if self.is_engine:
            return {}
        if self.img_long_side is None:
            return {}
        return {"imgsz": self.img_long_side}

    def infer(self, image: np.ndarray) -> np.ndarray:
        if not self.is_engine and self.img_long_side is None:
            self.img_long_side = max(image.shape[:2])
        result = self.model(
            image,
            conf=self.conf,
            classes=self.classes,
            device=self.device,
            half=self.half,
            verbose=False,
            **self._imgsz_kwargs(),
        )[0]
        if len(result.boxes) == 0:
            return np.empty((0, 6), dtype=np.float32)
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        scores = result.boxes.conf.detach().cpu().numpy()
        labels = result.boxes.cls.detach().cpu().numpy()
        return np.concatenate(
            [boxes, labels[:, None], scores[:, None]], axis=1, dtype=np.float32
        )


def build_pt_runner(
    model_size: str,
    device: str,
    conf: float,
    classes: list[int],
    img_long_side: int | None,
) -> InferRunner:
    return InferRunner(
        _WDIR / f"yolo26{model_size}.pt",
        device,
        conf,
        classes,
        img_long_side,
    )


def build_engine_runner(
    model_size: str,
    device: str,
    conf: float,
    classes: list[int],
    engine_res: str,
    engine_int8: bool,
    img_long_side: int | None,
) -> InferRunner:
    return InferRunner(
        engine_path(model_size, engine_res, engine_int8),
        device,
        conf,
        classes,
        img_long_side,
    )


@dataclass
class EvalRow:
    name: str
    exists: bool
    n_ref: int = 0
    n_pred: int = 0
    tp: int = 0
    recall: float = 0.0
    precision: float = 0.0
    mean_ms: float = float("nan")
    median_ms: float = float("nan")
    fps: float = float("nan")


def bench_detector(
    runner: InferRunner, image: np.ndarray, warmup: int, iters: int
) -> tuple[float, float]:
    for _ in range(warmup):
        runner.infer(image)
    if runner.is_cuda:
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if runner.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        runner.infer(image)
        if runner.is_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times)
    return float(arr.mean()), float(np.median(arr))


def engine_candidates(model_size: str) -> list[tuple[str, str | None, bool]]:
    return [
        ("PyTorch FP16 (.pt)", None, False),
        ("4K FP16", "4K", False),
        ("FHD FP16", "FHD", False),
        ("QFHD FP16", "QFHD", False),
        ("4K INT8", "4K", True),
        ("FHD INT8", "FHD", True),
        ("QFHD INT8", "QFHD", True),
    ]


def section_pt_imgsz(section: str) -> int:
    """PyTorch letterbox long side for this eval section."""
    return {"8k": 3840, "fhd": 1920, "qfhd": 960}[section]


def engine_path(model_size: str, res: str, int8: bool) -> Path:
    name = f"yolo26{model_size}_{res}"
    if int8:
        name += "_int8"
    return _WDIR / f"{name}.engine"


def evaluate_section(
    *,
    title: str,
    image: np.ndarray,
    model_size: str,
    device: str,
    conf: float,
    classes: list[int],
    iou_thresh: float,
    img_long_side: int | None,
    warmup: int,
    iters: int,
    section_tag: str = "8k",
    save_vis: bool = False,
    out_dir: Path | None = None,
    vis_only: bool = False,
) -> tuple[list[EvalRow], int]:
    print(f"\n{'=' * 72}")
    print(title)
    print(f"image shape (HxW): {image.shape[:2]}  IoU>={iou_thresh}  classes={classes}")
    print(f"PyTorch baseline imgsz (long side): {img_long_side}")
    print(f"{'=' * 72}")

    pt_path = _WDIR / f"yolo26{model_size}.pt"
    if not pt_path.exists():
        print(f"baseline .pt missing: {pt_path}")
        return [], 0

    baseline = build_pt_runner(model_size, device, conf, classes, img_long_side)
    ref = filter_classes(baseline.infer(image), classes)
    n_ref = len(ref)
    print(f"[baseline .pt] dets={n_ref}")
    del baseline
    release_cuda()

    rows: list[EvalRow] = []
    header = (
        f"{'model':<22} {'exist':>5} {'dets':>5} {'TP':>4} "
        f"{'recall':>7} {'prec':>7} {'mean_ms':>8} {'FPS':>6}"
    )
    print(header)
    print("-" * len(header))

    if save_vis and out_dir is not None:
        print(f"[vis] saving to {out_dir / f'yolo26{model_size}' / section_tag}")

    for label, res, int8 in engine_candidates(model_size):
        if res is None:
            exists = pt_path.exists()
            if not exists:
                print(f"{label:<22} {'NO':>5}")
                rows.append(EvalRow(name=label, exists=False))
                continue
            det = build_pt_runner(model_size, device, conf, classes, img_long_side)
        else:
            path = engine_path(model_size, res, int8)
            exists = path.exists()
            if not exists:
                print(f"{label:<22} {'NO':>5}")
                rows.append(EvalRow(name=label, exists=False))
                continue
            det = build_engine_runner(
                model_size, device, conf, classes, res, int8, img_long_side
            )

        if vis_only:
            mean_ms, median_ms = float("nan"), float("nan")
            pred = filter_classes(det.infer(image), classes)
        else:
            mean_ms, median_ms = bench_detector(det, image, warmup, iters)
            pred = filter_classes(det.infer(image), classes)

        if res is None:
            tp, recall, precision = len(pred), 1.0, 1.0
        else:
            tp, recall, precision = match_boxes(ref, pred, iou_thresh)

        if save_vis and out_dir is not None:
            out_path = save_visualization(
                image,
                out_dir=out_dir,
                model_size=model_size,
                section_tag=section_tag,
                label=label,
                ref=ref,
                pred=pred,
                is_baseline=res is None,
                iou_thresh=iou_thresh,
                recall=recall,
            )
            print(f"[vis] {out_path.relative_to(out_dir)}")

        row = EvalRow(
            name=label,
            exists=True,
            n_ref=n_ref,
            n_pred=len(pred),
            tp=tp,
            recall=recall,
            precision=precision,
            mean_ms=mean_ms,
            median_ms=median_ms,
            fps=(1000.0 / mean_ms if mean_ms == mean_ms else float("nan")),
        )
        rows.append(row)
        if not vis_only:
            print(
                f"{label:<22} {'YES':>5} {row.n_pred:>5} {row.tp:>4} "
                f"{row.recall:>7.3f} {row.precision:>7.3f} "
                f"{row.mean_ms:>8.1f} {row.fps:>6.2f}"
            )
        else:
            print(
                f"{label:<22} {'YES':>5} {row.n_pred:>5} {row.tp:>4} "
                f"{row.recall:>7.3f} {row.precision:>7.3f}"
            )
        del det
        release_cuda()

    return rows, n_ref


def run_eval(args, model_size: str) -> dict:
    img_path = _REPO / args.image
    img_size = tuple(args.img_size) if args.img_size else None
    image_8k = load_image(img_path, img_size)

    print(f"\n{'#' * 72}")
    print(f"YOLO26{model_size} TRT evaluation")
    print(f"reference image: {img_path}  conf={args.conf}  device={args.device}")

    rows_8k, n_ref_8k = evaluate_section(
        title="8K / native input",
        image=image_8k,
        model_size=model_size,
        device=args.device,
        conf=args.conf,
        classes=args.classes,
        iou_thresh=args.iou,
        img_long_side=section_pt_imgsz("8k"),
        warmup=args.warmup,
        iters=args.iters,
        section_tag="8k",
        save_vis=args.save_vis,
        out_dir=Path(args.out_dir),
        vis_only=args.vis_only,
    )

    rows_fhd: list[EvalRow] = []
    n_ref_fhd = 0
    if args.fhd_input:
        image_fhd = cv2.resize(image_8k, (1920, 1080))
        rows_fhd, n_ref_fhd = evaluate_section(
            title="FHD input (1920x1080)",
            image=image_fhd,
            model_size=model_size,
            device=args.device,
            conf=args.conf,
            classes=args.classes,
            iou_thresh=args.iou,
            img_long_side=section_pt_imgsz("fhd"),
            warmup=args.warmup,
            iters=args.iters,
            section_tag="fhd",
            save_vis=args.save_vis,
            out_dir=Path(args.out_dir),
            vis_only=args.vis_only,
        )

    rows_qfhd: list[EvalRow] = []
    n_ref_qfhd = 0
    if args.qfhd_input:
        image_qfhd = cv2.resize(image_8k, (960, 540))
        rows_qfhd, n_ref_qfhd = evaluate_section(
            title="QFHD input (960x540, FHD 1/4)",
            image=image_qfhd,
            model_size=model_size,
            device=args.device,
            conf=args.conf,
            classes=args.classes,
            iou_thresh=args.iou,
            img_long_side=section_pt_imgsz("qfhd"),
            warmup=args.warmup,
            iters=args.iters,
            section_tag="qfhd",
            save_vis=args.save_vis,
            out_dir=Path(args.out_dir),
            vis_only=args.vis_only,
        )

    return {
        "model_size": model_size,
        "n_ref_8k": n_ref_8k,
        "n_ref_fhd": n_ref_fhd,
        "n_ref_qfhd": n_ref_qfhd,
        "rows_8k": rows_8k,
        "rows_fhd": rows_fhd,
        "rows_qfhd": rows_qfhd,
    }


def print_summary(all_results: list[dict], iou: float):
    print(f"\n{'=' * 72}")
    print("SUMMARY (IoU match vs PyTorch .pt baseline)")
    print(f"IoU threshold: {iou}")
    print(f"{'=' * 72}")

    for res in all_results:
        sz = res["model_size"]
        print(
            f"\n### yolo26{sz}  baseline dets: "
            f"8K={res['n_ref_8k']}  FHD={res['n_ref_fhd']}  QFHD={res.get('n_ref_qfhd', 0)}"
        )
        for section_name, rows in [
            ("8K input", res["rows_8k"]),
            ("FHD input", res["rows_fhd"]),
            ("QFHD input", res.get("rows_qfhd", [])),
        ]:
            if not rows:
                continue
            print(f"  [{section_name}]")
            for r in rows:
                if not r.exists:
                    continue
                tag = "baseline" if r.name.startswith("PyTorch") else "TRT"
                print(
                    f"    {r.name}: dets={r.n_pred} recall={r.recall:.3f} "
                    f"precision={r.precision:.3f} speed={r.mean_ms:.1f}ms "
                    f"({r.fps:.1f} FPS) [{tag}]"
                )


def main():
    args = parse_args()
    if args.all_sizes:
        cmd_base = [sys.executable, str(_REPO / "eval_yolo_trt.py")]
        for key, val in [
            ("--image", args.image),
            ("--device", args.device),
            ("--conf", str(args.conf)),
            ("--iou", str(args.iou)),
            ("--warmup", str(args.warmup)),
            ("--iters", str(args.iters)),
        ]:
            cmd_base.extend([key, val])
        if args.img_size:
            cmd_base.extend(["--img-size", str(args.img_size[0]), str(args.img_size[1])])
        if args.fhd_input:
            cmd_base.append("--fhd-input")
        if args.qfhd_input:
            cmd_base.append("--qfhd-input")
        if args.save_vis:
            cmd_base.append("--save-vis")
            cmd_base.extend(["--out-dir", args.out_dir])
        if args.vis_only:
            cmd_base.append("--vis-only")
        if args.classes != VEHICLE_CLASSES:
            cmd_base.extend(["--classes", *[str(c) for c in args.classes]])

        all_results = []
        for sz in ALL_SIZES:
            proc = subprocess.run(
                [*cmd_base, "--model-size", sz],
                cwd=_REPO,
                text=True,
                capture_output=False,
            )
            if proc.returncode != 0:
                print(f"eval failed for yolo26{sz}", file=sys.stderr)
        return

    if args.vis_only and not args.save_vis:
        args.save_vis = True

    res = run_eval(args, args.model_size)
    if not args.vis_only:
        print_summary([res], args.iou)


if __name__ == "__main__":
    main()

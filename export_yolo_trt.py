"""Export YOLO26 ``.pt`` weights to a TensorRT engine via ultralytics.

The engine is written as ``weights/yolo26/yolo26{size}_{suffix}.engine`` when
``--name-suffix`` is set (e.g. ``4K``, ``FHD``), which is what
``YOLODetector(use_trt=True, engine_suffix=...)`` loads.

Notes:
- The engine is built for a *fixed* input shape. Pass the same size you use at
  inference time (``img_long_side`` in the detector config).
- **4K (16:9 long side ~3840)**: ``--imgsz 2176 3840 --name-suffix 4K``
- **FHD (1920×1080, H padded to 1088 for stride 32)**: ``--imgsz 1088 1920 --name-suffix FHD``
- **QFHD (FHD 1/4 = 960×540, H padded to 544)**: ``--imgsz 544 960 --name-suffix QFHD``
- Engines are GPU- and TensorRT-version-specific: rebuild on the target machine.

Examples:
    # 8K video, yolo26x, FP16, rectangular 16:9 input
    uv run python export_yolo_trt.py --model-size x --imgsz 2176 3840

    # 4K / 8K-pipeline engines (all sizes)
    uv run python export_yolo_trt.py --all-sizes --imgsz 2176 3840 --name-suffix 4K

    # FHD 1920x1080 engines (all sizes; H=1088 is stride-32 pad for 1080)
    uv run python export_yolo_trt.py --all-sizes --imgsz 1088 1920 --name-suffix FHD

    # QFHD 960x540 engines (FHD 1/4 area; H=544 stride-32 pad for 540)
    uv run python export_yolo_trt.py --all-sizes --imgsz 544 960 --name-suffix QFHD

    # INT8, all sizes, 4K, calibrated on Hanabi (-> yolo26{size}_4K_int8.engine)
    uv run python export_yolo_trt.py --all-sizes --imgsz 2176 3840 \
        --name-suffix 4K --int8 --data weights/yolo26/hanabi_calib.yaml \
        --fraction 0.02

    # INT8, all sizes, FHD (-> yolo26{size}_FHD_int8.engine)
    uv run python export_yolo_trt.py --all-sizes --imgsz 1088 1920 \
        --name-suffix FHD --int8 --data weights/yolo26/hanabi_calib.yaml \
        --fraction 0.02
"""

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

ALL_SIZES = ["n", "s", "m", "l", "x"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export YOLO26 .pt to a TensorRT engine"
    )
    size_group = parser.add_mutually_exclusive_group(required=True)
    size_group.add_argument(
        "--model-size", choices=ALL_SIZES, help="export a single model size"
    )
    size_group.add_argument(
        "--all-sizes",
        action="store_true",
        help="export every available yolo26{size}.pt in weight-dir",
    )
    parser.add_argument("--weight-dir", default="weights/yolo26")
    parser.add_argument(
        "--imgsz",
        type=int,
        nargs="+",
        required=True,
        help="engine input size: one int (square) or two ints (H W), multiples of 32",
    )
    parser.add_argument("--device", default="0", help="CUDA device for the build")
    parser.add_argument(
        "--no-half", action="store_true", help="build FP32 instead of FP16"
    )
    parser.add_argument(
        "--int8", action="store_true", help="build INT8 (requires --data)"
    )
    parser.add_argument(
        "--data", default=None, help="dataset yaml for INT8 calibration"
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=None,
        help="fraction of the calibration dataset to use (INT8)",
    )
    parser.add_argument(
        "--batch", type=int, default=1, help="calibration batch size (INT8)"
    )
    parser.add_argument(
        "--workspace", type=float, default=16, help="TRT workspace size in GiB"
    )
    parser.add_argument(
        "--name-suffix",
        default=None,
        help="resolution tag, e.g. 4K -> yolo26x_4K.engine "
        "(INT8 builds also append _int8 -> yolo26x_4K_int8.engine)",
    )
    return parser.parse_args()


def engine_path(
    weight_dir: Path, model_size: str, name_suffix: str | None, int8: bool = False
) -> Path:
    stem = f"yolo26{model_size}"
    if name_suffix:
        stem += f"_{name_suffix}"
    if int8:
        stem += "_int8"
    return weight_dir / f"{stem}.engine"


def export_one(
    model_size: str,
    weight_dir: Path,
    imgsz,
    *,
    device: str,
    half: bool,
    int8: bool,
    data: str | None,
    workspace: float,
    name_suffix: str | None,
    fraction: float | None,
    batch: int,
) -> Path | None:
    pt_path = weight_dir / f"yolo26{model_size}.pt"
    if not pt_path.exists():
        print(f"[skip] weight not found: {pt_path}", file=sys.stderr)
        return None

    print(f"[export] yolo26{model_size} from {pt_path} imgsz={imgsz} int8={int8}")
    model = YOLO(pt_path)
    out_path = engine_path(weight_dir, model_size, name_suffix, int8)
    export_kwargs = dict(
        format="engine",
        imgsz=imgsz,
        half=half,
        int8=int8,
        data=data,
        device=device,
        batch=batch,
        dynamic=False,
        workspace=workspace,
        simplify=True,
    )
    if fraction is not None:
        export_kwargs["fraction"] = fraction
    model.export(**export_kwargs)
    # ultralytics always writes yolo26{size}.engine; rename to the target name.
    default_engine = weight_dir / f"yolo26{model_size}.engine"
    if default_engine.resolve() != out_path.resolve():
        if default_engine.exists():
            default_engine.replace(out_path)
        elif not out_path.exists():
            raise FileNotFoundError(
                f"Expected exported engine at {default_engine} or {out_path}"
            )
    elif not default_engine.exists():
        raise FileNotFoundError(f"Expected exported engine at {default_engine}")

    print(f"[export] yolo26{model_size} -> {out_path}")
    return out_path


def main():
    args = parse_args()
    if args.int8:
        assert args.data is not None, "--int8 requires --data for calibration"

    imgsz = args.imgsz[0] if len(args.imgsz) == 1 else list(args.imgsz)
    weight_dir = Path(args.weight_dir)
    half = not args.no_half and not args.int8
    sizes = ALL_SIZES if args.all_sizes else [args.model_size]

    exported: list[Path] = []
    for size in sizes:
        path = export_one(
            size,
            weight_dir,
            imgsz,
            device=args.device,
            half=half,
            int8=args.int8,
            data=args.data,
            workspace=args.workspace,
            name_suffix=args.name_suffix,
            fraction=args.fraction,
            batch=args.batch,
        )
        if path is not None:
            exported.append(path)

    if not exported:
        raise SystemExit("No engines were exported (missing .pt weights?)")

    print(f"\nDone: {len(exported)} engine(s)")
    for path in exported:
        print(f"  {path}")


if __name__ == "__main__":
    main()

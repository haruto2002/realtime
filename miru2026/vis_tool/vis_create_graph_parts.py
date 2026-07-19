#!/usr/bin/env python3
"""Create per-timestamp graph parts from saved metrics.json series."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from tqdm import tqdm
from vis_tool.aggregation.components.graph import GraphGenerator

_DEFAULT_WORKERS = 8


def _list_metric_dirs(frames_root: Path, num_samples: int | None) -> list[Path]:
    dirs = sorted(
        p
        for p in frames_root.iterdir()
        if p.is_dir() and p.name.isdigit() and (p / "parts" / "metrics.json").is_file()
    )
    if num_samples is not None:
        dirs = dirs[:num_samples]
    return dirs


def _load_metrics_series(
    metric_dirs: list[Path],
) -> list[tuple[Path, dict]]:
    """Return ordered (ts_dir, metrics_dict) pairs."""
    series: list[tuple[Path, dict]] = []
    for ts_dir in metric_dirs:
        metrics = json.loads(
            (ts_dir / "parts" / "metrics.json").read_text(encoding="utf-8")
        )
        series.append((ts_dir, metrics))
    return series


def _mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("inf")
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def _verify_incremental_parity(series: list[tuple[Path, dict]], n_check: int = 5) -> bool:
    """Compare full vs incremental rendering on the first n_check timestamps."""
    check = series[:n_check]
    if len(check) < 2:
        return True

    full = GraphGenerator(incremental=False)
    incr = GraphGenerator(incremental=True)
    try:
        max_diff = 0.0
        for _ts_dir, metrics in check:
            ts = float(metrics["timestamp"])
            full.update_scalars(ts, metrics["num_people"], metrics["risk_sum"])
            incr.update_scalars(ts, metrics["num_people"], metrics["risk_sum"])
            full_imgs = full.generate_graph_imgs()
            incr_imgs = incr.generate_graph_imgs()
            for place in full_imgs:
                max_diff = max(
                    max_diff, _mean_abs_diff(full_imgs[place], incr_imgs[place])
                )
        ok = max_diff < 2.0
        print(
            f"graph incremental parity: max_mean_abs_diff={max_diff:.3f} "
            f"({'OK' if ok else 'FAIL'}, threshold=2.0)"
        )
        return ok
    finally:
        full.close()
        incr.close()


def _split_shards(n: int, workers: int) -> list[tuple[int, int]]:
    """Contiguous [start, end) index shards covering [0, n)."""
    workers = max(1, min(int(workers), n))
    base, rem = divmod(n, workers)
    shards: list[tuple[int, int]] = []
    start = 0
    for i in range(workers):
        length = base + (1 if i < rem else 0)
        end = start + length
        if length > 0:
            shards.append((start, end))
        start = end
    return shards


def _render_shard(
    payload: tuple[list[tuple[str, dict]], int, int, bool],
) -> tuple[int, int, float]:
    """Warm-up metrics[0:start], render [start, end). Returns (start, end, seconds)."""
    series_plain, start, end, incremental = payload
    t0 = time.perf_counter()
    generator = GraphGenerator(incremental=incremental)
    try:
        if start > 0:
            generator.warmup_from_metrics(
                [metrics for _path, metrics in series_plain[:start]]
            )
        for i in range(start, end):
            path_s, metrics = series_plain[i]
            parts = Path(path_s) / "parts"
            generator.update_scalars(
                float(metrics["timestamp"]),
                metrics["num_people"],
                metrics["risk_sum"],
            )
            graph_imgs = generator.generate_graph_imgs()
            for place, img in graph_imgs.items():
                cv2.imwrite(str(parts / f"graph_{place}.jpg"), img)
    finally:
        generator.close()
    return start, end, time.perf_counter() - t0


def create_graph_parts(
    save_root_dir: str,
    num_samples: int | None = None,
    profile: bool = False,
    incremental: bool | None = None,
    workers: int = _DEFAULT_WORKERS,
) -> None:
    frames_root = Path(save_root_dir) / "frames"
    metric_dirs = _list_metric_dirs(frames_root, num_samples)
    if not metric_dirs:
        raise FileNotFoundError(f"No metrics.json under {frames_root}")

    series = _load_metrics_series(metric_dirs)
    use_incremental = bool(incremental) if incremental is not None else True
    if use_incremental:
        if not _verify_incremental_parity(series):
            print("Falling back to full redraw for graph parts.")
            use_incremental = False

    # Picklable payload: path strings + metrics dicts
    series_plain: list[tuple[str, dict]] = [
        (str(ts_dir), metrics) for ts_dir, metrics in series
    ]
    n = len(series_plain)
    shards = _split_shards(n, workers)
    n_workers = len(shards)

    wall0 = time.perf_counter()
    shard_times: list[float] = []

    if n_workers == 1:
        _start, _end, sec = _render_shard(
            (series_plain, shards[0][0], shards[0][1], use_incremental)
        )
        shard_times.append(sec)
    else:
        payloads = [
            (series_plain, start, end, use_incremental) for start, end in shards
        ]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_render_shard, p) for p in payloads]
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Graph parts (shard x{n_workers})",
            ):
                _start, _end, sec = fut.result()
                shard_times.append(sec)

    if profile:
        wall = time.perf_counter() - wall0
        print(f"\n=== graph parts wall timing ===")
        print(f"  timestamps   {n}")
        print(f"  workers      {n_workers}")
        print(f"  incremental  {use_incremental}")
        print(f"  shard_max    {max(shard_times):.2f}s")
        print(f"  wall         {wall:.2f}s  ({wall / max(n, 1):.3f}s/ts)")
        print(f"  projected_4801  ~{wall / max(n, 1) * 4801 / 3600:.1f} h\n")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create graph visualization parts")
    parser.add_argument("--save_root_dir", type=str, default="miru2026/data/tmp_vis")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--workers", type=int, default=_DEFAULT_WORKERS)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Force full redraw (disable incremental)",
    )
    return parser.parse_args()


def main() -> None:
    args = get_args()
    create_graph_parts(
        save_root_dir=args.save_root_dir,
        num_samples=args.num_samples,
        profile=args.profile,
        incremental=False if args.full else None,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

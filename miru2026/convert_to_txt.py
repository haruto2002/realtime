#!/usr/bin/env python3
"""Convert edge-result JSON to columnar per-video point.txt / bbox.txt + indexes."""

from __future__ import annotations

import glob
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse

from edge_columnar import ColumnarEdgeWriter, EdgeVideoStore
from tqdm import tqdm


def _skip_ws(s: str, i: int) -> int:
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    return i


def iter_json_frames(
    json_path: str, chunk_size: int = 8 * 1024 * 1024
) -> Iterator[tuple[str, dict]]:
    """Stream (frame_id, objects) pairs without loading the whole JSON."""
    decoder = json.JSONDecoder()
    buf = ""
    eof = False
    started = False

    def refill(from_i: int = 0) -> bool:
        nonlocal buf, eof
        buf = buf[from_i:]
        if eof:
            return bool(buf.strip())
        more = f.read(chunk_size)
        if not more:
            eof = True
            return bool(buf.strip())
        buf += more
        return True

    with open(json_path, "r", encoding="utf-8") as f:
        if not refill():
            return

        while True:
            i = _skip_ws(buf, 0)
            if i >= len(buf):
                if not refill(i):
                    return
                continue

            if not started:
                if buf[i] != "{":
                    raise ValueError(f"Expected '{{' at start, got {buf[i]!r}")
                started = True
                buf = buf[i + 1 :]
                continue

            i = _skip_ws(buf, 0)
            if i < len(buf) and buf[i] == ",":
                i += 1
                i = _skip_ws(buf, i)

            if i >= len(buf):
                if not refill(i):
                    return
                continue

            if buf[i] == "}":
                return

            try:
                key, j = decoder.raw_decode(buf, i)
                j = _skip_ws(buf, j)
                if j >= len(buf) or buf[j] != ":":
                    raise json.JSONDecodeError("expecting ':'", buf, j)
                j = _skip_ws(buf, j + 1)
                value, k = decoder.raw_decode(buf, j)
            except json.JSONDecodeError:
                if eof:
                    raise
                if not refill(0):
                    raise
                continue

            buf = buf[k:]
            yield str(key), value


def convert_json_to_columnar(json_path: str, out_dir: str) -> int:
    """Convert edge-result JSON to columnar edge dir. Returns number of frames."""
    n_frames = 0
    with ColumnarEdgeWriter(out_dir) as writer:
        for frame_id, objects in iter_json_frames(json_path):
            writer.write_frame(frame_id, objects)
            n_frames += 1
    return n_frames


def _peek_json_frames(json_path: str, n: int) -> dict[str, dict]:
    frames: dict[str, dict] = {}
    for frame_id, objects in iter_json_frames(json_path):
        frames[frame_id] = objects
        if len(frames) >= n:
            break
    return frames


def verify_head(json_path: str, out_dir: str, n_frames: int = 3) -> None:
    """Check filtered point/bbox counts for the first n frames."""
    from edge_columnar import filter_points_outside_bboxes

    json_frames = _peek_json_frames(json_path, n_frames)
    store = EdgeVideoStore.open(out_dir)
    for frame_id, j_obj in json_frames.items():
        filtered = filter_points_outside_bboxes(j_obj)
        fnum = int(frame_id)
        pts = store.read_points(fnum, fnum)
        bbs = store.read_bboxes(fnum, fnum)
        jp, jb = len(filtered["point"]), len(filtered["bbox"])
        if (pts.shape[0], bbs.shape[0]) != (jp, jb):
            raise AssertionError(
                f"Frame {frame_id}: JSON filtered=({jp},{jb}) vs "
                f"columnar=({pts.shape[0]},{bbs.shape[0]})"
            )
        if jp > 0:
            p0 = filtered["point"][0]
            assert abs(pts[0, 1] - p0["id"]) < 1e-6
            assert abs(pts[0, 2] - p0["x"]) < 1e-3
            assert abs(pts[0, 3] - p0["y"]) < 1e-3
    print(
        f"Verify OK: first {len(json_frames)} frame(s) match filtered point/bbox counts."
    )


def run_parallel(inputs_tuple: tuple[str, str]) -> str:
    json_file, out_dir = inputs_tuple
    convert_json_to_columnar(json_file, out_dir)
    return out_dir


def convert_each_place(place_dir: str, save_dir: str) -> None:
    os.makedirs(save_dir, exist_ok=True)
    place_name = Path(place_dir).stem

    inputs_list = []
    json_files = sorted(glob.glob(os.path.join(place_dir, "*.json")))
    for json_file in json_files:
        video = Path(json_file).stem
        out_dir = os.path.join(save_dir, video)
        inputs_list.append((json_file, out_dir))

    num_workers = min(os.cpu_count(), len(inputs_list))
    with Pool(processes=num_workers) as pool:
        list(
            tqdm(
                pool.imap_unordered(run_parallel, inputs_list),
                desc=f"Converting JSON to columnar for {place_name}",
                unit="video",
                total=len(inputs_list),
            )
        )


def main(source_dir: str, save_dir: str) -> None:
    place_dirs = [
        d for d in glob.glob(os.path.join(source_dir, "*")) if os.path.isdir(d)
    ]
    for place_dir in place_dirs:
        place_save_dir = os.path.join(save_dir, Path(place_dir).stem)
        convert_each_place(place_dir, place_save_dir)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", type=str, default="miru2026/edge_results")
    parser.add_argument("--save_dir", type=str, default="miru2026/data/edge")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    main(args.source_dir, args.save_dir)

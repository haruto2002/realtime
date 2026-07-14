#!/usr/bin/env python3
"""Convert edge-result JSON to a compact, fast-loading txt format."""

from __future__ import annotations

import glob
import json
import os
from multiprocessing import Pool
from typing import Any, Iterator

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable


EDGE_TXT_VERSION = 1
HEADER = f"# edge_txt {EDGE_TXT_VERSION}"


def write_frame(out, frame_id: str, objects: dict[str, Any]) -> None:
    points = objects.get("point", [])
    bboxes = objects.get("bbox", [])
    out.write(f"F {frame_id}\n")
    out.write(f"P {len(points)}\n")
    for p in points:
        out.write(f"{p['id']} {p['x']} {p['y']}\n")
    out.write(f"B {len(bboxes)}\n")
    for b in bboxes:
        out.write(f"{b['id']} {b['x1']} {b['y1']} {b['x2']} {b['y2']}\n")


def iter_edge_txt(txt_path: str) -> Iterator[tuple[str, dict[str, list]]]:
    """Yield (frame_id, objects) from edge_txt without loading the whole file."""
    frame_id: str | None = None
    objects: dict[str, list] | None = None
    mode: str | None = None  # "point" | "bbox"

    with open(txt_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            tag = parts[0]

            if tag == "F":
                if frame_id is not None and objects is not None:
                    yield frame_id, objects
                frame_id = parts[1]
                objects = {"point": [], "bbox": []}
                mode = None
            elif tag == "P":
                mode = "point"
            elif tag == "B":
                mode = "bbox"
            else:
                if frame_id is None or objects is None or mode is None:
                    raise ValueError(f"Unexpected data line before header: {line}")
                if mode == "point":
                    obj_id, x, y = parts
                    objects["point"].append(
                        {"id": int(obj_id), "x": float(x), "y": float(y)}
                    )
                else:
                    obj_id, x1, y1, x2, y2 = parts
                    objects["bbox"].append(
                        {
                            "id": int(obj_id),
                            "x1": float(x1),
                            "y1": float(y1),
                            "x2": float(x2),
                            "y2": float(y2),
                        }
                    )

    if frame_id is not None and objects is not None:
        yield frame_id, objects


def load_edge_txt(txt_path: str) -> dict[str, dict[str, list]]:
    """Load edge_txt and return the same structure as the original JSON."""
    return {frame_id: objects for frame_id, objects in iter_edge_txt(txt_path)}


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
        """Append more data. Returns False if EOF and nothing left to parse."""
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


def convert_json_to_txt(json_path: str, txt_path: str) -> int:
    """Convert edge-result JSON to edge_txt. Returns number of frames written."""
    os.makedirs(os.path.dirname(os.path.abspath(txt_path)) or ".", exist_ok=True)
    n_frames = 0
    with open(txt_path, "w", encoding="utf-8") as out:
        out.write(HEADER + "\n")
        for frame_id, objects in iter_json_frames(json_path):
            write_frame(out, frame_id, objects)
            n_frames += 1
    return n_frames


def _peek_json_frames(json_path: str, n: int) -> dict[str, dict]:
    """Read the first n frames from JSON for verification."""
    frames: dict[str, dict] = {}
    for frame_id, objects in iter_json_frames(json_path):
        frames[frame_id] = objects
        if len(frames) >= n:
            break
    return frames


def verify_head(json_path: str, txt_path: str, n_frames: int = 3) -> None:
    """Check that point/bbox counts match for the first n frames."""
    json_frames = _peek_json_frames(json_path, n_frames)
    txt_all = load_edge_txt(txt_path)

    for frame_id, j_obj in json_frames.items():
        if frame_id not in txt_all:
            raise AssertionError(f"Frame {frame_id} missing in txt")
        t_obj = txt_all[frame_id]
        jp, jb = len(j_obj["point"]), len(j_obj["bbox"])
        tp, tb = len(t_obj["point"]), len(t_obj["bbox"])
        if (jp, jb) != (tp, tb):
            raise AssertionError(
                f"Frame {frame_id}: JSON point/bbox=({jp},{jb}) vs txt=({tp},{tb})"
            )
        # Spot-check first point/bbox values if present.
        if jp > 0:
            assert j_obj["point"][0] == t_obj["point"][0], frame_id
        if jb > 0:
            assert j_obj["bbox"][0] == t_obj["bbox"][0], frame_id

    print(
        f"Verify OK: first {len(json_frames)} frame(s) match point/bbox counts and samples."
    )


def run_parallel(inputs_tuple: tuple[str, str]) -> str:
    json_file, txt_file = inputs_tuple
    convert_json_to_txt(json_file, txt_file)
    return txt_file


def main(place) -> None:
    source_dir = f"miru2026/edge_results/{place}"
    save_dir = f"miru2026/data/edge/{place}"
    os.makedirs(save_dir, exist_ok=True)

    inputs_list = []
    json_files = glob.glob(os.path.join(source_dir, "*.json"))
    for json_file in json_files:
        filename = os.path.basename(json_file)
        txt_file = os.path.join(save_dir, filename.replace(".json", ".txt"))
        inputs_list.append((json_file, txt_file))

    with Pool(processes=os.cpu_count()) as pool:
        list(
            tqdm(
                pool.imap_unordered(run_parallel, inputs_list),
                desc=f"Converting {place} JSON to TXT",
                unit="frame",
                total=len(inputs_list),
            )
        )


if __name__ == "__main__":
    # main(place="Akarenga")
    main(place="Chosha")
    main(place="Kokusaibashi")
    main(place="WorldPorters")

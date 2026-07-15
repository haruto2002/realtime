#!/usr/bin/env python3
"""Faster sync: seek windows, parallel parse, pre-serialized JSON writes.

By default writes slim JSON (latest frame only per place). Visualization
reconstructs the rolling buffer from ``_meta.json``'s ``buffer_num``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import orjson
import yaml
from tqdm import tqdm

_TS_FMT = "%Y-%m-%d %H:%M:%S"
_META_FILENAME = "_meta.json"

REQUIRED_KEYS = (
    "edge_result_root_dir",
    "timestamp_dir",
    "start_timestamp",
    "end_timestamp",
    "sync_freq_sec",
    "buffer_num",
    "output_dir",
    "remove_existing_output",
    "places",
    "video_root",
    "num_workers",
    "compact_json",
)


def filter_points_outside_bboxes(objects: dict) -> dict:
    """Drop points that lie inside any bbox (inclusive bounds). Bboxes unchanged."""
    bboxes = objects.get("bbox", [])
    points = objects.get("point", [])
    if not bboxes or not points:
        return objects

    filtered_points = []
    for p in points:
        x, y = p["x"], p["y"]
        inside = False
        for b in bboxes:
            if b["x1"] <= x <= b["x2"] and b["y1"] <= y <= b["y2"]:
                inside = True
                break
        if not inside:
            filtered_points.append(p)

    return {"point": filtered_points, "bbox": bboxes}


def _to_epoch(ts) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    return datetime.strptime(ts, _TS_FMT).timestamp()


def frame_timestamp(video_start: float, fps: float, frame_num: int) -> float:
    return video_start + (frame_num - 1) / fps


@dataclass
class VideoInfo:
    name: str
    txt_path: str
    video_path: str
    start: float
    fps: float
    duration: float
    nframes: int = 0
    offsets: list[int] | None = None

    @property
    def end(self) -> float:
        return self.start + self.duration


def build_frame_index(txt_path: str) -> list[int]:
    """Byte offsets of each 'F <id>' line in order (frame 1 at index 0)."""
    offsets: list[int] = []
    with open(txt_path, "rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if line.startswith(b"F ") or line.startswith(b"F\t"):
                offsets.append(pos)
    return offsets


def _build_frame_index_job(txt_path: str) -> tuple[str, list[int]]:
    return txt_path, build_frame_index(txt_path)


def _parse_objects_from_lines(lines: list[str]) -> dict:
    objects: dict[str, list] = {"point": [], "bbox": []}
    mode: str | None = None
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "F":
            continue
        if tag == "P":
            mode = "point"
            continue
        if tag == "B":
            mode = "bbox"
            continue
        if mode == "point":
            obj_id, x, y = parts
            objects["point"].append(
                {"id": int(obj_id), "x": float(x), "y": float(y)}
            )
        elif mode == "bbox":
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
        else:
            raise ValueError(f"Unexpected data line before P/B: {line}")
    return filter_points_outside_bboxes(objects)


def read_frame_objects(txt_path: str, offsets: list[int], frame_num: int) -> dict:
    """Parse a single 1-based frame via seek."""
    idx = frame_num - 1
    if idx < 0 or idx >= len(offsets):
        raise IndexError(f"frame {frame_num} out of range for {txt_path}")
    start = offsets[idx]
    end = offsets[idx + 1] if idx + 1 < len(offsets) else None
    with open(txt_path, "r", encoding="utf-8") as f:
        f.seek(start)
        if end is None:
            chunk = f.read()
        else:
            chunk = f.read(end - start)
    return _parse_objects_from_lines(chunk.splitlines())


def _parse_frame_job(args: tuple[str, int]) -> tuple[tuple[str, int], dict]:
    """Process-pool worker: parse one frame using process-local index map."""
    txt_path, frame_num = args
    offsets = _WORKER_INDEX[txt_path]
    return (txt_path, frame_num), read_frame_objects(txt_path, offsets, frame_num)


_WORKER_INDEX: dict[str, list[int]] = {}


def _init_parse_worker(index_map: dict[str, list[int]]) -> None:
    global _WORKER_INDEX
    _WORKER_INDEX = index_map


def load_videos(
    edge_result_dir: str,
    timestamp_data: dict,
    place: str,
    video_root: str,
    start_epoch: float,
) -> list[VideoInfo]:
    """Videos sorted by name, including one before start for buffer warmup."""
    txt_files = sorted(glob.glob(os.path.join(edge_result_dir, "*.txt")))
    videos: list[VideoInfo] = []
    for txt_path in txt_files:
        name = Path(txt_path).stem
        if name not in timestamp_data:
            continue
        meta = timestamp_data[name]
        videos.append(
            VideoInfo(
                name=name,
                txt_path=txt_path,
                video_path=os.path.join(video_root, place, f"{name}.MOV"),
                start=_to_epoch(meta["creation_time"]),
                fps=float(meta["fps"]),
                duration=float(meta["duration"]),
            )
        )
    if not videos:
        return []

    start_idx = None
    for idx, v in enumerate(videos):
        if v.start >= start_epoch:
            start_idx = max(idx - 1, 0)
            break
    if start_idx is None:
        raise ValueError(
            "Start timestamp is over the last timestamp in timestamp data"
        )
    return videos[start_idx:]


def assign_sync_frames(
    videos: list[VideoInfo],
    start_epoch: float,
    end_epoch: float,
    sync_freq_sec: float,
) -> list[tuple[float, int, int]]:
    """
    Match streaming semantics: walk frames in order; each frame claims at most
    one target when timestamp > target, then target += sync_freq_sec.
    Returns list of (target, video_index, frame_num).
    """
    assignments: list[tuple[float, int, int]] = []
    target = start_epoch
    for vi, video in enumerate(videos):
        assert video.offsets is not None
        for frame_num in range(1, video.nframes + 1):
            ts = frame_timestamp(video.start, video.fps, frame_num)
            if ts > target:
                assignments.append((target, vi, frame_num))
                target += sync_freq_sec
            if ts > end_epoch:
                return assignments
    return assignments


def collect_needed_frame_refs(
    videos: list[VideoInfo], video_idx: int, frame_num: int, buffer_num: int
) -> list[tuple[int, int]]:
    """List of (video_idx, frame_num) for the buffer window, oldest first."""
    needed: list[tuple[int, int]] = []
    vi = video_idx
    f = frame_num
    for _ in range(buffer_num):
        needed.append((vi, f))
        f -= 1
        while f < 1:
            vi -= 1
            if vi < 0:
                break
            f = videos[vi].nframes
        if vi < 0:
            break
    needed.reverse()
    return needed


@dataclass
class PlacePrep:
    place: str
    videos: list[VideoInfo]
    assignments: list[tuple[float, int, int]]
    window_refs: list[list[tuple[int, int]]]
    unique_frames: list[tuple[int, int]]  # (video_idx, frame_num)
    # timestamp -> index into assignments / window_refs
    ts_index: dict[float, int]


def prepare_place(
    place: str,
    edge_result_root_dir: str,
    timestamp_dir: str,
    start_timestamp: str,
    end_timestamp: str,
    sync_freq_sec: float,
    buffer_num: int,
    video_root: str,
    index_map: dict[str, list[int]],
    slim_json: bool = False,
) -> PlacePrep:
    edge_result_dir = os.path.join(edge_result_root_dir, place)
    timestamp_file = os.path.join(timestamp_dir, f"{place}.json")
    if not os.path.isdir(edge_result_dir):
        raise FileNotFoundError(f"Edge result directory does not exist: {edge_result_dir}")
    with open(timestamp_file, "r", encoding="utf-8") as f:
        timestamp_data = json.load(f)

    start_epoch = _to_epoch(start_timestamp)
    end_epoch = _to_epoch(end_timestamp)
    videos = load_videos(
        edge_result_dir, timestamp_data, place, video_root, start_epoch
    )
    # Drop videos that start after the sync window (streaming stops at end_epoch).
    videos = [v for v in videos if v.start <= end_epoch]
    for video in videos:
        offsets = index_map.get(video.txt_path)
        if offsets is None:
            raise KeyError(f"Missing frame index for {video.txt_path}")
        video.offsets = offsets
        video.nframes = len(offsets)

    assignments = assign_sync_frames(videos, start_epoch, end_epoch, sync_freq_sec)
    window_refs: list[list[tuple[int, int]]] = []
    unique: set[tuple[int, int]] = set()
    ts_index: dict[float, int] = {}
    for i, (target, vi, frame_num) in enumerate(assignments):
        if slim_json:
            # Visualization rebuilds the rolling buffer; write only the latest frame.
            refs = [(vi, frame_num)]
        else:
            refs = collect_needed_frame_refs(videos, vi, frame_num, buffer_num)
        window_refs.append(refs)
        unique.update(refs)
        ts_index[target] = i

    return PlacePrep(
        place=place,
        videos=videos,
        assignments=assignments,
        window_refs=window_refs,
        unique_frames=sorted(unique),
        ts_index=ts_index,
    )


def _serialize_objects_chunk(
    items: list[tuple[tuple[str, int], dict]],
) -> list[tuple[tuple[str, int], bytes]]:
    return [(key, orjson.dumps(objects)) for key, objects in items]


def serialize_frame_objects(
    parsed_by_path: dict[tuple[str, int], dict],
    num_workers: int,
) -> dict[tuple[str, int], bytes]:
    """Serialize each unique frame's objects dict exactly once."""
    items = list(parsed_by_path.items())
    if not items:
        return {}
    workers = min(32, num_workers, max(1, len(items)))
    # Chunk to limit pickle overhead vs parallelism.
    chunk_size = max(64, (len(items) + workers - 1) // workers)
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    frame_bytes: dict[tuple[str, int], bytes] = {}
    print(f"Serializing {len(items)} frame objects with {min(workers, len(chunks))} workers...")
    with ProcessPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
        for result in tqdm(
            pool.map(_serialize_objects_chunk, chunks),
            total=len(chunks),
            desc="Serializing frames",
        ):
            frame_bytes.update(result)
    return frame_bytes


def build_sync_json_bytes(
    place_entries: list[tuple[str, str, int, list[bytes]]],
) -> bytes:
    """Assemble one timestamp JSON from pre-serialized objects bytes (compact)."""
    parts: list[bytes] = [b"{"]
    first_place = True
    for place, video_path, frame_num, objects_list in place_entries:
        if not first_place:
            parts.append(b",")
        first_place = False
        parts.append(orjson.dumps(place))
        parts.append(b':{"video_path":')
        parts.append(orjson.dumps(video_path))
        parts.append(b',"frame_num":')
        parts.append(str(int(frame_num)).encode("ascii"))
        parts.append(b',"frames":[')
        for i, obj_bytes in enumerate(objects_list):
            if i:
                parts.append(b",")
            parts.append(b'{"objects":')
            parts.append(obj_bytes)
            parts.append(b"}")
        parts.append(b"]}")
    parts.append(b"}")
    return b"".join(parts)


def build_sync_json_pretty(
    place_entries: list[tuple[str, str, int, list[dict]]],
) -> bytes:
    """Pretty-printed fallback when compact_json is false."""
    payload = {
        place: {
            "video_path": video_path,
            "frame_num": int(frame_num),
            "frames": [{"objects": objects} for objects in objects_list],
        }
        for place, video_path, frame_num, objects_list in place_entries
    }
    return json.dumps(payload, indent=4).encode("utf-8")


def _write_bytes(path_and_data: tuple[str, bytes]) -> None:
    path, data = path_and_data
    with open(path, "wb") as f:
        f.write(data)


def _resolve_workers(num_workers: int | None) -> int:
    if num_workers is None or int(num_workers) <= 0:
        return max(1, os.cpu_count() or 1)
    return int(num_workers)


def _place_entries_for_timestamp(
    preps: list[PlacePrep],
    timestamp: float,
    frame_bytes: dict[tuple[str, int], bytes] | None,
    parsed_by_path: dict[tuple[str, int], dict] | None,
    compact_json: bool,
) -> list[tuple[str, str, int, list]]:
    entries: list[tuple[str, str, int, list]] = []
    for prep in preps:
        idx = prep.ts_index.get(timestamp)
        if idx is None:
            continue
        _target, vi, frame_num = prep.assignments[idx]
        refs = prep.window_refs[idx]
        if compact_json:
            assert frame_bytes is not None
            objects_list = [
                frame_bytes[(prep.videos[r_vi].txt_path, r_fnum)]
                for r_vi, r_fnum in refs
            ]
        else:
            assert parsed_by_path is not None
            objects_list = [
                parsed_by_path[(prep.videos[r_vi].txt_path, r_fnum)]
                for r_vi, r_fnum in refs
            ]
        entries.append(
            (prep.place, prep.videos[vi].video_path, int(frame_num), objects_list)
        )
    return entries


def write_sync_json_files(
    output_dir: str,
    preps: list[PlacePrep],
    sync_timestamp_list: list[float],
    frame_bytes: dict[tuple[str, int], bytes] | None,
    parsed_by_path: dict[tuple[str, int], dict] | None,
    compact_json: bool,
    num_workers: int,
    buffer_num: int,
    slim_json: bool,
) -> None:
    """Stream-assemble timestamp JSON and write with a bounded I/O thread pool."""
    meta = {
        "buffer_num": int(buffer_num),
        "slim_json": bool(slim_json),
        "compact_json": bool(compact_json),
    }
    with open(os.path.join(output_dir, _META_FILENAME), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    write_workers = min(max(8, num_workers // 8), 16, max(1, len(sync_timestamp_list)))
    max_in_flight = write_workers * 2
    print(
        f"Writing {len(sync_timestamp_list)} JSON files "
        f"with {write_workers} I/O threads (slim_json={slim_json})..."
    )

    with ThreadPoolExecutor(max_workers=write_workers) as pool:
        futures: list = []
        for timestamp in tqdm(sync_timestamp_list, desc="Writing JSON"):
            entries = _place_entries_for_timestamp(
                preps, timestamp, frame_bytes, parsed_by_path, compact_json
            )
            if compact_json:
                payload = build_sync_json_bytes(entries)
            else:
                payload = build_sync_json_pretty(entries)
            out_file = os.path.join(output_dir, f"{int(timestamp)}.json")
            futures.append(pool.submit(_write_bytes, (out_file, payload)))
            if len(futures) >= max_in_flight:
                futures[0].result()
                pending = []
                for fut in futures[1:]:
                    if fut.done():
                        fut.result()
                    else:
                        pending.append(fut)
                futures = pending
        for fut in as_completed(futures):
            fut.result()


def run_sync(
    edge_result_root_dir: str,
    timestamp_dir: str,
    start_timestamp: str,
    end_timestamp: str,
    sync_freq_sec: int,
    buffer_num: int,
    output_dir: str,
    places: list[str],
    video_root: str,
    remove_existing_output: bool = False,
    num_workers: int | None = None,
    compact_json: bool = True,
    slim_json: bool = False,
) -> None:
    workers = _resolve_workers(num_workers)
    out_path = Path(output_dir)
    if out_path.exists():
        if remove_existing_output:
            shutil.rmtree(out_path)
        else:
            raise FileExistsError(
                f"Output directory already exists: {output_dir} "
                "(set remove_existing_output: true to overwrite)"
            )
    out_path.mkdir(parents=True, exist_ok=True)

    # Only index videos that can contribute before end_epoch.
    end_epoch = _to_epoch(end_timestamp)
    txt_paths: list[str] = []
    for place in places:
        edge_result_dir = os.path.join(edge_result_root_dir, place)
        timestamp_file = os.path.join(timestamp_dir, f"{place}.json")
        with open(timestamp_file, "r", encoding="utf-8") as f:
            timestamp_data = json.load(f)
        videos = load_videos(
            edge_result_dir,
            timestamp_data,
            place,
            video_root,
            _to_epoch(start_timestamp),
        )
        txt_paths.extend(v.txt_path for v in videos if v.start <= end_epoch)
    txt_paths = sorted(set(txt_paths))

    # Phase 1: build frame indexes in parallel (CPU + disk).
    index_map: dict[str, list[int]] = {}
    index_workers = min(workers, max(1, len(txt_paths)))
    print(f"Indexing {len(txt_paths)} videos with {index_workers} workers...")
    with ProcessPoolExecutor(max_workers=index_workers) as pool:
        for txt_path, offsets in tqdm(
            pool.map(_build_frame_index_job, txt_paths, chunksize=1),
            total=len(txt_paths),
            desc="Indexing",
        ):
            index_map[txt_path] = offsets

    # Phase 2: assign sync frames / window refs (light CPU, serial per place).
    preps: list[PlacePrep] = []
    for place in places:
        preps.append(
            prepare_place(
                place,
                edge_result_root_dir,
                timestamp_dir,
                start_timestamp,
                end_timestamp,
                sync_freq_sec,
                buffer_num,
                video_root,
                index_map,
                slim_json=slim_json,
            )
        )

    # Phase 3: parse all unique frames across places with a large process pool.
    parse_jobs: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for prep in preps:
        for vi, fnum in prep.unique_frames:
            txt_path = prep.videos[vi].txt_path
            key = (txt_path, fnum)
            if key in seen:
                continue
            seen.add(key)
            parse_jobs.append((txt_path, fnum))

    parsed_by_path: dict[tuple[str, int], dict] = {}
    parse_workers = min(workers, max(1, len(parse_jobs)))
    print(f"Parsing {len(parse_jobs)} frames with {parse_workers} workers...")
    with ProcessPoolExecutor(
        max_workers=parse_workers,
        initializer=_init_parse_worker,
        initargs=(index_map,),
    ) as pool:
        futures = [pool.submit(_parse_frame_job, job) for job in parse_jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Parsing frames"):
            key, objects = fut.result()
            parsed_by_path[key] = objects

    # Phase 4: pre-serialize unique frames once, then stream-write timestamp JSON.
    frame_bytes: dict[tuple[str, int], bytes] | None = None
    if compact_json:
        frame_bytes = serialize_frame_objects(parsed_by_path, workers)
        # Free Python object graphs before assembling multi-MB payloads.
        parsed_for_write = None
        del parsed_by_path
    else:
        parsed_for_write = parsed_by_path

    sync_timestamp_list = sorted(
        set().union(*[set(prep.ts_index.keys()) for prep in preps])
        if preps
        else set()
    )

    write_sync_json_files(
        output_dir=output_dir,
        preps=preps,
        sync_timestamp_list=sync_timestamp_list,
        frame_bytes=frame_bytes,
        parsed_by_path=parsed_for_write,
        compact_json=compact_json,
        num_workers=workers,
        buffer_num=buffer_num,
        slim_json=slim_json,
    )


def load_config(config_path: str) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Missing config keys in {path}: {missing}")
    if not cfg["places"]:
        raise ValueError(f"places must be a non-empty list in {path}")
    return cfg


def run(cfg: dict[str, Any]) -> None:
    raw_workers = cfg["num_workers"]
    num_workers = None if raw_workers is None else int(raw_workers)
    run_sync(
        edge_result_root_dir=cfg["edge_result_root_dir"],
        timestamp_dir=cfg["timestamp_dir"],
        start_timestamp=cfg["start_timestamp"],
        end_timestamp=cfg["end_timestamp"],
        sync_freq_sec=int(cfg["sync_freq_sec"]),
        buffer_num=int(cfg["buffer_num"]),
        output_dir=cfg["output_dir"],
        places=list(cfg["places"]),
        video_root=cfg["video_root"],
        remove_existing_output=bool(cfg["remove_existing_output"]),
        num_workers=num_workers,
        compact_json=bool(cfg["compact_json"]),
        slim_json=bool(cfg.get("slim_json", False)),
    )


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Faster synchronization pipeline from YAML (seek windows)"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to sync YAML")
    return parser.parse_args()


def main() -> None:
    args = get_args()
    cfg = load_config(args.config)
    run(cfg)


if __name__ == "__main__":
    main()

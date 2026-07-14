import glob
import json
import os
from collections import deque
from datetime import datetime
from typing import Iterator

from tqdm import tqdm

_TS_FMT = "%Y-%m-%d %H:%M:%S"
VIDEO_ROOT = "/tsukuba-nas0/member/data/firework/yokohama/2025_0804_Yokohama/8K"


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
    """Accept an epoch number or a 'YYYY-MM-DD HH:MM:SS' string and return
    epoch seconds as a float."""
    if isinstance(ts, (int, float)):
        return float(ts)
    return datetime.strptime(ts, _TS_FMT).timestamp()


def get_start_video_index(timestamp_data, start_timestamp):
    sorted_timestamp_data = sorted(timestamp_data.items(), key=lambda x: x[0])
    for idx, (video_name, video_data) in enumerate(sorted_timestamp_data):
        if _to_epoch(video_data["creation_time"]) >= _to_epoch(start_timestamp):
            return max(idx - 1, 0)
    raise ValueError(
        f"Start timestamp {start_timestamp} is over the last timestamp in timestamp data"
    )


def get_synced_data(
    edge_result_dir,
    timestamp_file,
    start_timestamp,
    end_timestamp,
    sync_freq_sec,
    buffer_num,
    place: str,
    video_root: str = VIDEO_ROOT,
):
    edge_result_files = sorted(list(glob.glob(os.path.join(edge_result_dir, "*.txt"))))

    timestamp_data = json.loads(open(timestamp_file).read())

    start_video_index = get_start_video_index(timestamp_data, start_timestamp)

    start_epoch = _to_epoch(start_timestamp)
    end_epoch = _to_epoch(end_timestamp)
    total_sync_count = max(0, int((end_epoch - start_epoch) / sync_freq_sec))

    target_timestamp = start_epoch
    synced_data = {}
    buffer = deque(maxlen=buffer_num)

    progress_bar = tqdm(
        total=total_sync_count,
        desc=f"Syncing ({os.path.basename(edge_result_dir)})",
    )

    for edge_result_file in edge_result_files[start_video_index:]:
        video_name = edge_result_file.split("/")[-1].split(".")[0]
        video_path = os.path.join(video_root, place, f"{video_name}.MOV")
        video_start_timestamp = _to_epoch(timestamp_data[video_name]["creation_time"])
        video_fps = timestamp_data[video_name]["fps"]
        for frame_num, objects in iter_edge_txt(edge_result_file):
            objects = filter_points_outside_bboxes(objects)
            buffer.append({"objects": objects})
            timestamp = video_start_timestamp + (int(frame_num) - 1) / video_fps
            if timestamp > target_timestamp:
                synced_data[target_timestamp] = {
                    "video_path": video_path,
                    "frame_num": int(frame_num),
                    "frames": list(buffer),
                }
                progress_bar.update(1)
                target_timestamp += sync_freq_sec
            if timestamp > end_epoch:
                progress_bar.close()
                return synced_data
    progress_bar.close()
    return synced_data


def main():
    edge_result_root_dir = "miru2026/data/edge"
    timestamp_dir = "miru2026/timestamp_data"
    # start_timestamp = "2025-08-04 16:10:00"
    start_timestamp = "2025-08-04 17:00:00"
    end_timestamp = "2025-08-04 17:01:00"
    sync_freq_sec = 1
    buffer_num = 30
    output_dir = "miru2026/data/tmp_synced"
    os.makedirs(output_dir, exist_ok=True)

    synced_data_dict = {}
    for place in ["Akarenga", "Kokusaibashi", "Chosha", "WorldPorters"]:
        edge_result_dir = os.path.join(edge_result_root_dir, place)
        timestamp_file = os.path.join(timestamp_dir, f"{place}.json")
        assert os.path.exists(edge_result_dir), (
            f"Edge result directory does not exist: {edge_result_dir}"
        )
        place_synced_data = get_synced_data(
            edge_result_dir,
            timestamp_file,
            start_timestamp,
            end_timestamp,
            sync_freq_sec,
            buffer_num,
            place=place,
        )
        synced_data_dict[place] = place_synced_data

    global_synced_data = {}
    sync_timestamp_list = set().union(
        *[set(synced_data_dict[place].keys()) for place in synced_data_dict.keys()]
    )

    for timestamp in tqdm(sync_timestamp_list, desc="Aggregating synced data"):
        global_synced_data = {
            place: synced_data_dict[place][timestamp]
            for place in synced_data_dict.keys()
            if timestamp in synced_data_dict[place]
        }
        with open(os.path.join(output_dir, f"{int(timestamp)}.json"), "w") as f:
            json.dump(global_synced_data, f, indent=4)


if __name__ == "__main__":
    main()

import glob
import json
import os
from collections import deque
from datetime import datetime

_TS_FMT = "%Y-%m-%d %H:%M:%S"


def _to_epoch(ts) -> float:
    """Accept an epoch number or a 'YYYY-MM-DD HH:MM:SS' string and return
    epoch seconds as a float."""
    if isinstance(ts, (int, float)):
        return float(ts)
    return datetime.strptime(ts, _TS_FMT).timestamp()


def get_synced_data(
    edge_result_dir, timestamp_file, start_timestamp, sync_freq_sec, buffer_num
):
    edge_result_files = sorted(list(glob.glob(os.path.join(edge_result_dir, "*.json"))))

    timestamp_data = json.loads(open(timestamp_file).read())

    target_timestamp = _to_epoch(start_timestamp)
    synced_data = {}
    buffer = deque(maxlen=buffer_num)

    for edge_result_file in edge_result_files:
        edge_result = json.loads(open(edge_result_file).read())
        video_name = edge_result_file.split("/")[-1].split(".")[0]
        video_start_timestamp = _to_epoch(timestamp_data[video_name]["creation_time"])
        video_fps = timestamp_data[video_name]["fps"]
        for frame_num, objects in edge_result.items():
            buffer.append({"objects": objects})
            timestamp = video_start_timestamp + (int(frame_num) - 1) / video_fps
            if timestamp > target_timestamp:
                synced_data[timestamp] = list(buffer)
                target_timestamp += sync_freq_sec

    return synced_data


def main():
    edge_result_root_dir = "miru2026/tmp_edge_results"
    timestamp_dir = "miru2026/timestamp_data"
    start_timestamp = "2025-08-04 16:10:00"
    sync_freq_sec = 1
    buffer_num = 30
    output_dir = "miru2026/tmp_synced_data"
    os.makedirs(output_dir, exist_ok=True)

    synced_data_dict = {}
    # for place in ["Akarenga", "Kokusaibashi", "Chosha", "WorldPorters"]:
    for place in ["Akarenga"]:
        edge_result_dir = os.path.join(edge_result_root_dir, place)
        timestamp_file = os.path.join(timestamp_dir, f"{place}.json")
        place_synced_data = get_synced_data(
            edge_result_dir, timestamp_file, start_timestamp, sync_freq_sec, buffer_num
        )
        synced_data_dict[place] = place_synced_data

    global_synced_data = {}
    sync_timestamp_list = set().union(
        *[set(synced_data_dict[place].keys()) for place in synced_data_dict.keys()]
    )

    for timestamp in sync_timestamp_list:
        global_synced_data = {}
        for place in synced_data_dict.keys():
            if timestamp in synced_data_dict[place]:
                global_synced_data[place] = synced_data_dict[place][timestamp]
        with open(os.path.join(output_dir, f"{int(timestamp)}.json"), "w") as f:
            json.dump(global_synced_data, f, indent=4)


if __name__ == "__main__":
    main()

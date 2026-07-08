import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from processor.components import Detector, Tracker


class EdgeProcessor:
    def __init__(
        self,
        detectors: list[Detector],
        trackers: list[Tracker],
        video_dir: str,
        results_save_dir: str,
        log_save_path: str,
    ):
        self.detectors = detectors
        self.trackers = trackers
        self.results_save_dir = results_save_dir
        os.makedirs(results_save_dir, exist_ok=True)
        self.log_save_path = log_save_path
        os.makedirs(os.path.dirname(log_save_path), exist_ok=True)
        self.video_files = sorted(glob.glob(f"{video_dir}/*.MOV"))
        if len(self.video_files) == 0:
            raise ValueError(f"No video files found in {video_dir}")

    def run(self, max_videos: int = None, max_frames: int = None):
        if max_videos is not None:
            self.video_files = self.video_files[:max_videos]
        for path2video in tqdm(self.video_files):
            start_time = time.time()
            self.process_video(path2video, max_frames)
            end_time = time.time()
            print(f"Time taken: {end_time - start_time} seconds")

    def process_video(self, path2video: str, max_frames: int = None):
        cap = cv2.VideoCapture(path2video)
        frame_count = 0
        video_name = path2video.split("/")[-1].split(".")[0]
        results_save_path = f"{self.results_save_dir}/{video_name}.json"
        results = {}
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            dets, det_time, tracks, track_time = self.process_frame(
                frame, self.detectors, self.trackers
            )
            with open(self.log_save_path, "a") as f:
                f.write(f"{video_name} {frame_count} {det_time} {track_time}\n")

            objects = self.convert_tracks_to_objects(tracks)
            results[frame_count] = objects

            if max_frames is not None and frame_count >= max_frames:
                break
        with open(results_save_path, "w") as f:
            json.dump(results, f, indent=4)

    def convert_tracks_to_objects(self, tracks):
        objects = {
            "point": [],
            "bbox": [],
        }
        for track_type, track_list in tracks:
            if track_type == "point":
                for i, track in enumerate(track_list):
                    x, y = track.point
                    obj_id = track.track_id
                    objects["point"].append(
                        {
                            "id": int(obj_id),
                            "x": float(x),
                            "y": float(y),
                        }
                    )
            elif track_type == "bbox":
                for i, track in enumerate(track_list):
                    x1, y1, x2, y2 = track.tlbr
                    obj_id = track.track_id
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
                raise ValueError(f"Invalid track type: {track_type}")

        return objects

    def process_frame(
        self, frame: np.ndarray, detectors: list[Detector], trackers: list[Tracker]
    ):
        start_ts = time.perf_counter()
        dets = [detector.infer(frame) for detector in detectors]
        det_end_ts = time.perf_counter()
        det_time = det_end_ts - start_ts

        tracks = [
            tracker.update(tracker.convert_to_tracker_inputs(det))
            for tracker, det in zip(trackers, dets)
        ]
        track_end_ts = time.perf_counter()
        track_time = track_end_ts - det_end_ts
        return dets, det_time, tracks, track_time


def main():
    from argparse import ArgumentParser

    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    parser = ArgumentParser()
    parser.add_argument("--cfg", type=str, default="miru2026/edge.yaml")
    parser.add_argument(
        "--video_dir",
        type=str,
        default="/tsukuba-nas0/member/data/firework/yokohama/2025_0804_Yokohama/8K/Akarenga",
    )
    parser.add_argument(
        "--results_save_dir", type=str, default="miru2026/edge_results/akarenga"
    )
    parser.add_argument(
        "--log_save_path", type=str, default="miru2026/edge_results/akarenga.log"
    )
    parser.add_argument("--max_videos", type=int, default=None)
    parser.add_argument("--max_frames", type=int, default=None)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.cfg)
    processor = instantiate(
        cfg,
        video_dir=args.video_dir,
        results_save_dir=args.results_save_dir,
        log_save_path=args.log_save_path,
    )
    processor.run(max_videos=args.max_videos, max_frames=args.max_frames)


if __name__ == "__main__":
    main()

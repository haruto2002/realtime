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

    def run(
        self,
        max_videos: int = None,
        max_frames: int = None,
        resume: bool = True,
        checkpoint_interval: int = 100,
    ):
        if max_videos is not None:
            self.video_files = self.video_files[:max_videos]
        for path2video in tqdm(self.video_files):
            start_time = time.time()
            self.process_video(
                path2video,
                max_frames=max_frames,
                resume=resume,
                checkpoint_interval=checkpoint_interval,
            )
            end_time = time.time()
            print(f"Time taken: {end_time - start_time} seconds")

    def _save_results(self, results_save_path: str, results: dict):
        """Write JSON atomically so a crash mid-write does not corrupt the file."""
        tmp_path = f"{results_save_path}.tmp"
        payload = {str(k): v for k, v in sorted(results.items())}
        os.makedirs(os.path.dirname(results_save_path), exist_ok=True)
        with open(tmp_path, "w") as f:
            json.dump(payload, f, indent=4)
        os.replace(tmp_path, results_save_path)

    def _load_existing_results(self, results_save_path: str) -> dict[int, dict]:
        if not os.path.exists(results_save_path):
            return {}
        try:
            with open(results_save_path) as f:
                data = json.load(f)
        except json.JSONDecodeError:
            print(f"Warning: corrupt JSON ignored: {results_save_path}")
            return {}
        return {int(k): v for k, v in data.items()}

    def _last_frame_from_log(self, video_name: str) -> int:
        if not os.path.exists(self.log_save_path):
            return 0
        last = 0
        with open(self.log_save_path) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] == video_name:
                    last = max(last, int(parts[1]))
        return last

    def _get_resume_frame(
        self, video_name: str, results_save_path: str, total_frames: int
    ) -> int | None:
        """Return the last completed frame, or None if the video is fully done."""
        from_json = max(self._load_existing_results(results_save_path), default=0)
        from_log = self._last_frame_from_log(video_name)
        last_done = max(from_json, from_log)
        if last_done >= total_frames:
            return None
        return last_done

    def process_video(
        self,
        path2video: str,
        max_frames: int = None,
        resume: bool = True,
        checkpoint_interval: int = 100,
    ):
        cap = cv2.VideoCapture(path2video)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {path2video}")

        video_name = path2video.split("/")[-1].split(".")[0]
        results_save_path = f"{self.results_save_dir}/{video_name}.json"
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        start_frame = 0
        if resume:
            last_done = self._get_resume_frame(
                video_name, results_save_path, total_frames
            )
            if last_done is None:
                print(f"Skipping {video_name} (already complete)")
                cap.release()
                return
            start_frame = last_done
            if start_frame > 0:
                print(
                    f"Resuming {video_name} from frame {start_frame + 1}"
                    f" / {total_frames} ({start_frame} frames already done)"
                )

        results = self._load_existing_results(results_save_path) if resume else {}
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            _, det_time, tracks, track_time = self.process_frame(
                frame, self.detectors, self.trackers
            )

            if frame_count <= start_frame:
                continue

            with open(self.log_save_path, "a") as f:
                f.write(f"{video_name} {frame_count} {det_time} {track_time}\n")

            objects = self.convert_tracks_to_objects(tracks)
            results[frame_count] = objects

            if checkpoint_interval > 0 and frame_count % checkpoint_interval == 0:
                self._save_results(results_save_path, results)

            if max_frames is not None and frame_count >= max_frames:
                break

        self._save_results(results_save_path, results)
        cap.release()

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
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start from scratch; ignore existing logs and JSON checkpoints",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
        help="Save JSON every N frames (0 to disable periodic saves)",
    )
    args = parser.parse_args()

    cfg = OmegaConf.load(args.cfg)
    processor = instantiate(
        cfg,
        video_dir=args.video_dir,
        results_save_dir=args.results_save_dir,
        log_save_path=args.log_save_path,
    )
    processor.run(
        max_videos=args.max_videos,
        max_frames=args.max_frames,
        resume=not args.no_resume,
        checkpoint_interval=args.checkpoint_interval,
    )


if __name__ == "__main__":
    main()

from pathlib import Path

import cv2
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tqdm import tqdm

from processor.components import Detector

DRAW_CONFIG = {
    0: [(0, 0, 255), 2],  # person : red
    1: [(255, 0, 0), 3],  # bicycle : blue
    2: [(0, 255, 0), 3],  # car : green
    3: [(255, 0, 0), 3],  # motorcycle : blue
    5: [(0, 255, 0), 3],  # bus : green
    6: [(0, 255, 0), 3],  # train : green
    7: [(0, 255, 0), 3],  # truck : green
}


def setup_detector(path2cfg):
    cfg = OmegaConf.load(path2cfg)
    detector: Detector = instantiate(cfg)
    return detector


def chack_video_status(path2video):
    video_capture = cv2.VideoCapture(path2video)
    height = video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    width = video_capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    fps = video_capture.get(cv2.CAP_PROP_FPS)
    print(f"Height: {height}, Width: {width}, FPS: {fps}")


def draw_result(image, result):
    for left, top, right, bottom, label, score in result:
        left, top, right, bottom = map(int, [left, top, right, bottom])
        color, thickness = DRAW_CONFIG[int(label)]
        cv2.rectangle(image, (left, top), (right, bottom), color, thickness)
    return image


def main(path2video, detector: Detector, freq, frame_save_dir, dets_save_dir):
    video_capture = cv2.VideoCapture(path2video)
    frame_id = 0
    while True:
        ret, frame = video_capture.read()
        if not ret:
            break
        if frame_id % freq != 0:
            frame_id += 1
            continue

        cv2.imwrite(f"{frame_save_dir}/{frame_id:04d}.jpg", frame)
        dets = detector.infer(frame)
        dets_frame = draw_result(frame, dets)
        cv2.imwrite(f"{dets_save_dir}/{frame_id:04d}.jpg", dets_frame)
        frame_id += 1


def run_all():
    vieo_dir = Path("samples/vid/tokyo")
    video_files = sorted(list(vieo_dir.glob("*.MP4")))

    freq = 30 * 5

    # path2cfg = "tokyo_detect/conf/p2p.yaml"
    # detector = setup_detector(path2cfg)
    # for video_file in tqdm(video_files):
    #     file_name = video_file.stem
    #     frame_save_dir = Path(f"tokyo_detect/results/p2p/{file_name}/frames")
    #     dets_save_dir = Path(f"tokyo_detect/results/p2p/{file_name}/dets")
    #     frame_save_dir.mkdir(parents=True, exist_ok=True)
    #     dets_save_dir.mkdir(parents=True, exist_ok=True)
    #     main(video_file, detector, freq, frame_save_dir, dets_save_dir)

    path2cfg = "tokyo_detect/conf/yolo.yaml"
    detector = setup_detector(path2cfg)
    for video_file in tqdm(video_files):
        file_name = video_file.stem
        frame_save_dir = Path(f"tokyo_detect/results/yolo/{file_name}/frames")
        dets_save_dir = Path(f"tokyo_detect/results/yolo/{file_name}/dets")
        frame_save_dir.mkdir(parents=True, exist_ok=True)
        dets_save_dir.mkdir(parents=True, exist_ok=True)
        main(video_file, detector, freq, frame_save_dir, dets_save_dir)
        # break


def reconstruct():
    from shutil import copy

    save_dir = Path("tokyo_detect/results/yolo_reconstructed")
    save_dir.mkdir(parents=True, exist_ok=True)
    files = Path("tokyo_detect/results/yolo").glob("*/dets/*.jpg")
    for file in tqdm(files):
        camera = file.parent.parent.name
        frame = file.stem
        new_path = save_dir / f"{camera}_{frame}.jpg"
        copy(file, new_path)


if __name__ == "__main__":
    # chack_video_status("samples/vid/tokyo/C0001.MP4")
    # run_all()
    reconstruct()

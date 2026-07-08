import json
import os

import cv2


def draw_bbox(frame, bbox_data):
    line_thickness = 10
    for data in bbox_data:
        id = int(data["id"])
        x1, y1, x2, y2 = data["x1"], data["y1"], data["x2"], data["y2"]
        color = get_color(id)
        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            color=color,
            thickness=line_thickness,
        )


def draw_point(frame, point_data):
    point_size = 10
    for data in point_data:
        id = int(data["id"])
        x, y = data["x"], data["y"]
        color = get_color(id)
        cv2.circle(frame, (int(x), int(y)), point_size, color, -1)


def get_color(id):
    color = (
        int((37 * id) % 255),
        int((17 * id) % 255),
        int((29 * id) % 255),
    )
    return color


def main():
    path2results = "miru2026/tmp_edge_results/Akarenga/DSC_7859.json"
    path2video = "/tsukuba-nas0/member/data/firework/yokohama/2025_0804_Yokohama/8K/Akarenga/DSC_7859.MOV"
    save_dir = "miru2026/tmp_edge_vis"
    os.makedirs(save_dir, exist_ok=True)
    frame_number = 3
    with open(path2results, "r") as f:
        results = json.load(f)
    results = results[str(frame_number)]
    cap = cv2.VideoCapture(path2video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    if not ret:
        raise ValueError(f"Failed to read frame {frame_number} from video {path2video}")
    draw_bbox(frame, results["bbox"])
    draw_point(frame, results["point"])
    cv2.imwrite(os.path.join(save_dir, "tmp.jpg"), frame)


if __name__ == "__main__":
    main()

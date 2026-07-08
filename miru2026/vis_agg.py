import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vis_tool.dashboard import Dashboard


def main():
    import json

    import cv2
    from tqdm import tqdm

    map_img_file = "miru2026/vis_tool/map_data/yokohama_2020508/all_map.jpg"
    map_config_dir = "miru2026/vis_tool/map_data/yokohama_2020508/map_config"
    map_draw_style_file = (
        "miru2026/vis_tool/map_data/yokohama_2020508/map_draw_style.yaml"
    )

    places = ["WorldPorters", "Akarenga", "Chosha", "Kokusaibashi"]

    dashboard = Dashboard(
        places=places,
        map_config_dir=map_config_dir,
        map_img_file=map_img_file,
        map_draw_style_file=map_draw_style_file,
    )
    save_dir = Path("miru2026/tmp_agg_vis")
    save_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path("miru2026/tmp_synced_data")
    json_files = sorted(list(data_dir.glob("*.json")))
    for json_file in tqdm(json_files):
        data = json.load(open(json_file, "r", encoding="utf-8"))
        timestamp = float(json_file.stem)
        trajectory_img, heatmap_img_dict, focus_area_outputs, graph_img_dict = (
            dashboard.display(data, timestamp)
        )
        cv2.imwrite(f"{save_dir}/trajectory_img.jpg", trajectory_img)
        for place, heatmap_img in heatmap_img_dict.items():
            cv2.imwrite(f"{save_dir}/heatmap_img_{place}.jpg", heatmap_img)
        for i, (place, focus_areas_img, score) in enumerate(focus_area_outputs):
            cv2.imwrite(f"{save_dir}/top{i + 1:02d}.jpg", focus_areas_img)
        for place, graph_img in graph_img_dict.items():
            cv2.imwrite(f"{save_dir}/graph_{place}.jpg", graph_img)


if __name__ == "__main__":
    main()

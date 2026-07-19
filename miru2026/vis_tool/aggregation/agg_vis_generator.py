from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from vis_tool.aggregation.components.focus import FocusAreaDrawer, FocusAreaSelector
from vis_tool.aggregation.components.risk import CrowdRiskScore
from vis_tool.aggregation.components.risk_vis import HeatmapDisplayer
from vis_tool.aggregation.components.trajectory import (
    DrawStyle,
    MapConfig,
    MapDisplayer,
    parse_draw_style,
)
from vis_tool.aggregation.components.utils import (
    TrackPreparer,
    load_ground_region,
    load_map_config,
)

TrackData = dict[str, dict[int, np.ndarray]]


@dataclass
class RiskConfig:
    grid_size: int = 5
    vec_span: int = 10
    R: float = 10.0
    mode: str = "crs++"


@dataclass
class HeatmapConfig:
    max_score: float = 1.0e-5
    min_score: float = 0.0
    resize_method: str = "nearest"


@dataclass
class FocusConfig:
    rect_h: int = 5
    rect_w: int = 5
    top_k: int = 3
    margin_scale: float = 1.5
    iou_thresh: float = 0.0
    update_frequency: int = 3
    suppress_across_places: bool = False
    colors: list[tuple[int, int, int]] = field(
        default_factory=lambda: [(0, 0, 255), (255, 0, 0), (0, 255, 0)]
    )
    line_width_on_each_map: int = 4
    line_width_on_all_maps: int = 7
    draw_style: DrawStyle = field(default_factory=DrawStyle)


@dataclass
class AggVisConfig:
    places: list[str]
    map_img_file: str
    map_config_dir: str
    map_draw_style: DrawStyle = field(default_factory=DrawStyle)
    risk: RiskConfig = field(default_factory=RiskConfig)
    heatmap: HeatmapConfig = field(default_factory=HeatmapConfig)
    focus: FocusConfig = field(default_factory=FocusConfig)


def load_agg_vis_config(path: str | Path) -> AggVisConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    risk_data = data.get("risk", {}) or {}
    heatmap_data = data.get("heatmap", {}) or {}
    focus_data = data.get("focus", {}) or {}
    map_draw_style_data = data.get("map_draw_style", {}) or {}
    focus_draw_style_data = focus_data.get("draw_style", {}) or {}

    colors = focus_data.get("colors")
    if colors is None:
        focus_colors = FocusConfig().colors
    else:
        focus_colors = [tuple(int(c) for c in color) for color in colors]

    return AggVisConfig(
        places=list(data["places"]),
        map_img_file=str(data["map_img_file"]),
        map_config_dir=str(data["map_config_dir"]),
        map_draw_style=parse_draw_style(map_draw_style_data),
        risk=RiskConfig(
            grid_size=int(risk_data.get("grid_size", 5)),
            vec_span=int(risk_data.get("vec_span", 10)),
            R=float(risk_data.get("R", 10)),
            mode=str(risk_data.get("mode", "crs++")),
        ),
        heatmap=HeatmapConfig(
            max_score=float(heatmap_data.get("max_score", 1.0e-5)),
            min_score=float(heatmap_data.get("min_score", 0.0)),
            resize_method=str(heatmap_data.get("resize_method", "nearest")),
        ),
        focus=FocusConfig(
            rect_h=int(focus_data.get("rect_h", 5)),
            rect_w=int(focus_data.get("rect_w", 5)),
            top_k=int(focus_data.get("top_k", 3)),
            margin_scale=float(focus_data.get("margin_scale", 1.5)),
            iou_thresh=float(focus_data.get("iou_thresh", 0.0)),
            update_frequency=int(focus_data.get("update_frequency", 3)),
            suppress_across_places=bool(
                focus_data.get("suppress_across_places", False)
            ),
            colors=focus_colors,
            line_width_on_each_map=int(focus_data.get("line_width_on_each_map", 4)),
            line_width_on_all_maps=int(focus_data.get("line_width_on_all_maps", 7)),
            draw_style=parse_draw_style(focus_draw_style_data),
        ),
    )


class AggPartsGenerator:
    """Core aggregation: trajectory / risk / heatmap (no graph, no focus)."""

    def __init__(self, config: AggVisConfig | str | Path):
        if not isinstance(config, AggVisConfig):
            config = load_agg_vis_config(config)
        self.config = config

        self.map_config_dir = config.map_config_dir
        self.places = config.places
        self.map_config_dict = {
            place: load_map_config(Path(config.map_config_dir) / f"{place}.yaml")
            for place in config.places
        }

        ground_region_path = Path(config.map_config_dir).parent / "ground_region.txt"
        region_polygon = load_ground_region(ground_region_path)
        self.track_preparer = TrackPreparer(
            self.map_config_dict, region_polygon=region_polygon
        )

        self.trajectory_displayer, self.img_scale = self._set_trajectory_displayer(
            config.map_img_file,
            self.map_config_dict,
            config.map_draw_style,
        )

        risk = config.risk
        self.risk_scorer_dict = self._set_risk_scorer(
            risk.vec_span, risk.grid_size, risk.R, risk.mode
        )

        heatmap = config.heatmap
        self.heatmap_displayer_dict = self._set_heatmap_displayer(
            risk.grid_size,
            heatmap.max_score,
            heatmap.min_score,
            heatmap.resize_method,
        )

    def _set_trajectory_displayer(
        self,
        map_img_file: str,
        map_config_dict: dict[str, MapConfig],
        map_draw_style: DrawStyle,
    ) -> tuple[MapDisplayer, float]:
        trajectory_displayer = MapDisplayer(
            path2all_map=map_img_file,
            map_config_dict=map_config_dict,
            main_draw_style=map_draw_style,
        )
        return trajectory_displayer, map_draw_style.scale

    def _set_risk_scorer(
        self, vec_span: int = 10, grid_size: int = 5, R: float = 10, mode: str = "crs++"
    ) -> dict[str, CrowdRiskScore]:
        return {
            place: CrowdRiskScore(
                map_config=self.map_config_dict[place],
                vec_span=vec_span,
                grid_size=grid_size,
                R=R,
                mode=mode,
            )
            for place in self.places
        }

    def _set_heatmap_displayer(
        self,
        grid_size: int = 5,
        max_score: float = 10**-5,
        min_score: float = 0.0,
        resize_method: str = "nearest",
    ) -> dict[str, HeatmapDisplayer]:
        return {
            place: HeatmapDisplayer(
                grid_size=grid_size,
                max_score=max_score,
                min_score=min_score,
                resize_method=resize_method,
            )
            for place in self.places
        }

    def generate_core_from_windows(
        self, windows: dict, profile: dict | None = None
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
        """Return trajectory_base, heatmap_base dict, crs dict, num_people dict."""
        import time

        array_input = {place: (w.points, w.bboxes) for place, w in windows.items()}
        t0 = time.perf_counter()
        track_data_dict = self.track_preparer.set_track_data_from_arrays(array_input)
        if profile is not None:
            profile["agg_track"] = profile.get("agg_track", 0.0) + (
                time.perf_counter() - t0
            )
        return self._generate_core_from_tracks(track_data_dict, profile=profile)

    def generate_core_from_json_data(
        self, data: dict, profile: dict | None = None
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
        import time

        track_input = {
            place: (
                place_data["frames"]
                if isinstance(place_data, dict) and "frames" in place_data
                else place_data
            )
            for place, place_data in data.items()
        }
        t0 = time.perf_counter()
        track_data_dict = self.track_preparer.set_track_data(track_input)
        if profile is not None:
            profile["agg_track"] = profile.get("agg_track", 0.0) + (
                time.perf_counter() - t0
            )
        return self._generate_core_from_tracks(track_data_dict, profile=profile)

    def _generate_core_from_tracks(
        self, track_data_dict, profile: dict | None = None
    ):
        import time

        def _add(key: str, start: float) -> None:
            if profile is not None:
                profile[key] = profile.get(key, 0.0) + (time.perf_counter() - start)

        t0 = time.perf_counter()
        trajectory_img, place_trajectory_img_dict = self._draw_trajectory(
            track_data_dict
        )
        _add("agg_trajectory", t0)

        t0 = time.perf_counter()
        crs_map_dict = self._calc_risk_score(track_data_dict)
        _add("agg_risk", t0)

        t0 = time.perf_counter()
        heatmap_img_dict = self._draw_risk_heatmap(
            crs_map_dict,
            place_trajectory_img_dict,
        )
        _add("agg_heatmap", t0)

        num_people_dict = {
            place: len(track_data["point"])
            for place, track_data in track_data_dict.items()
        }
        return trajectory_img, heatmap_img_dict, crs_map_dict, num_people_dict

    def _draw_trajectory(self, track_data_dict: dict[str, TrackData]):
        trajectory_img = self.trajectory_displayer.draw(track_data_dict)
        place_trajectory_img_dict = self.trajectory_displayer.crop_places(
            trajectory_img
        )
        return trajectory_img, place_trajectory_img_dict

    def _calc_risk_score(self, track_data_dict: dict[str, TrackData]):
        crs_map_dict = {}
        for place, track_data in track_data_dict.items():
            scorer = self.risk_scorer_dict[place]
            crs_map = scorer.run(track_data["point"])
            crs_map = np.clip(crs_map, 0, None)
            crs_map_dict[place] = crs_map
        return crs_map_dict

    def _draw_risk_heatmap(
        self,
        crs_map_dict: dict[str, np.ndarray],
        place_trajectory_img_dict: dict[str, np.ndarray],
    ):
        heatmap_img_dict = {}
        for place, crs_map in crs_map_dict.items():
            heatmap_displayer = self.heatmap_displayer_dict[place]
            back_img = place_trajectory_img_dict[place]
            heatmap_img_dict[place] = heatmap_displayer.draw_heatmap(back_img, crs_map)
        return heatmap_img_dict


class FocusPartsGenerator:
    """Stateful focus selection/drawing across timestamps."""

    def __init__(self, config: AggVisConfig | str | Path):
        if not isinstance(config, AggVisConfig):
            config = load_agg_vis_config(config)
        self.config = config
        self.places = config.places
        self.map_config_dict = {
            place: load_map_config(Path(config.map_config_dir) / f"{place}.yaml")
            for place in config.places
        }
        ground_region_path = Path(config.map_config_dir).parent / "ground_region.txt"
        region_polygon = load_ground_region(ground_region_path)
        self.track_preparer = TrackPreparer(
            self.map_config_dict, region_polygon=region_polygon
        )

        map_draw_style = config.map_draw_style
        trajectory_displayer = MapDisplayer(
            path2all_map=config.map_img_file,
            map_config_dict=self.map_config_dict,
            main_draw_style=map_draw_style,
        )
        self.img_scale = map_draw_style.scale

        focus = config.focus
        risk = config.risk
        if len(focus.colors) != focus.top_k:
            raise ValueError(
                f"focus.colors length must be equal to focus.top_k, "
                f"got {len(focus.colors)} and {focus.top_k}"
            )
        self.focus_area_selector = FocusAreaSelector(
            rect_h=focus.rect_h,
            rect_w=focus.rect_w,
            K=focus.top_k,
            margin_scale=focus.margin_scale,
            iou_thresh=focus.iou_thresh,
            suppress_across_places=focus.suppress_across_places,
        )
        self.focus_area_drawer = FocusAreaDrawer(
            rect_h=focus.rect_h,
            rect_w=focus.rect_w,
            margin_scale=focus.margin_scale,
            grid_size=risk.grid_size,
            back_img_scale=self.img_scale,
            focus_colors=focus.colors,
            map_config_dict=self.map_config_dict,
            line_width_on_each_map=focus.line_width_on_each_map,
            line_width_on_all_maps=focus.line_width_on_all_maps,
            all_map_img=trajectory_displayer.all_map_img_native,
            draw_style=focus.draw_style,
        )
        self.focus_area_update_frequency = focus.update_frequency
        self.accumulated_risk_score_map_dict: dict[str, np.ndarray] = {}
        self.current_frame_num = 0
        self.focus_areas = []

    def draw_with_focus_areas(
        self,
        focus_areas: list,
        trajectory_base: np.ndarray,
        heatmap_base_dict: dict[str, np.ndarray],
        track_data_dict: dict[str, TrackData],
        present_places: set[str] | None = None,
    ):
        """Draw using precomputed focus areas (no accumulation/selection)."""
        if present_places is not None:
            focus_areas = [fa for fa in focus_areas if fa.place in present_places]
        trajectory_img, focus_area_outputs = (
            self.focus_area_drawer.draw_focus_areas_on_all_place(
                focus_areas,
                trajectory_base,
                track_data_dict,
            )
        )
        heatmap_img_dict = self.focus_area_drawer.draw_focus_areas_on_each_place(
            focus_areas,
            heatmap_base_dict,
        )
        return trajectory_img, heatmap_img_dict, focus_area_outputs

    def process_timestamp(
        self,
        crs_map_dict: dict[str, np.ndarray],
        trajectory_base: np.ndarray,
        heatmap_base_dict: dict[str, np.ndarray],
        track_data_dict: dict[str, TrackData],
    ):
        """Legacy sequential path: accumulate/select then draw for one timestamp."""
        self.current_frame_num += 1
        present_places = set(crs_map_dict.keys())

        for place, crs_map in crs_map_dict.items():
            if place not in self.accumulated_risk_score_map_dict:
                self.accumulated_risk_score_map_dict[place] = crs_map.copy()
            else:
                self.accumulated_risk_score_map_dict[place] = (
                    self.accumulated_risk_score_map_dict[place] + crs_map
                )

        if self.current_frame_num % self.focus_area_update_frequency == 1:
            candidate_maps = {
                place: risk_map
                for place, risk_map in self.accumulated_risk_score_map_dict.items()
                if place in present_places
            }
            self.focus_areas = self.focus_area_selector.select_topk(candidate_maps)
            self.accumulated_risk_score_map_dict = {}

        return self.draw_with_focus_areas(
            self.focus_areas,
            trajectory_base,
            heatmap_base_dict,
            track_data_dict,
            present_places=present_places,
        )

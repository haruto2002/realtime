from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from vis_tool.aggregation.components.trajectory import DrawStyle, TrackData, draw_tracks
from vis_tool.aggregation.components.utils import MapConfig


@dataclass
class FocusAreaCandidate:
    place: str
    y: int
    x: int
    score: float

    def _get_area(
        self,
        map_top_left_x: int,
        map_top_left_y: int,
        rect_h: int,
        rect_w: int,
        margin_size_x: int,
        margin_size_y: int,
        hm_grid_size: int,
        back_img_scale: float,
    ) -> tuple[float, float, float, float]:
        l, t, r, b = (
            self.x - margin_size_x,
            self.y - margin_size_y,
            self.x + rect_w + margin_size_x,
            self.y + rect_h + margin_size_y,
        )
        l_on_back_img = (map_top_left_x + l * hm_grid_size) * back_img_scale
        t_on_back_img = (map_top_left_y + t * hm_grid_size) * back_img_scale
        r_on_back_img = (map_top_left_x + r * hm_grid_size) * back_img_scale
        b_on_back_img = (map_top_left_y + b * hm_grid_size) * back_img_scale

        return (l_on_back_img, t_on_back_img, r_on_back_img, b_on_back_img)


class FocusAreaSelector:
    def __init__(
        self,
        rect_h: int,
        rect_w: int,
        K: int,
        margin_scale: float = 1.0,
        iou_thresh: float = 0.0,
        suppress_across_places: bool = False,
    ):
        self.rect_h = rect_h
        self.rect_w = rect_w
        self.K = K
        self.iou_thresh = iou_thresh
        self.suppress_across_places = suppress_across_places
        self.margin_size_x, self.margin_size_y = self._get_margin_size(
            rect_h, rect_w, margin_scale
        )

    @staticmethod
    def _get_margin_size(rect_h: int, rect_w: int, margin_scale: float):
        rect_h_with_margin = int(rect_h * margin_scale)
        rect_w_with_margin = int(rect_w * margin_scale)
        margin_size_y = (rect_h_with_margin - rect_h) // 2
        margin_size_x = (rect_w_with_margin - rect_w) // 2
        return margin_size_x, margin_size_y

    def _iou_same_size(self, y1, x1, y2, x2, h, w):
        inter_h = max(0, min(y1 + h, y2 + h) - max(y1, y2))
        inter_w = max(0, min(x1 + w, x2 + w) - max(x1, x2))
        inter = inter_h * inter_w

        area = h * w
        union = 2 * area - inter
        iou = inter / union if union > 0 else 0.0
        return iou

    def _nms_rects(self, candidates: list[FocusAreaCandidate]):
        selected: list[FocusAreaCandidate] = []

        for candidate in candidates:
            keep = True

            for sel_candidate in selected:
                if (
                    not self.suppress_across_places
                    and candidate.place != sel_candidate.place
                ):
                    continue

                if (
                    self._iou_same_size(
                        candidate.y,
                        candidate.x,
                        sel_candidate.y,
                        sel_candidate.x,
                        self.rect_h,
                        self.rect_w,
                    )
                    > self.iou_thresh
                ):
                    keep = False
                    break

            if keep:
                selected.append(candidate)

            if len(selected) >= self.K:
                break

        return selected

    def _rect_sum_map(self, heatmap: np.ndarray) -> tuple[np.ndarray, int, int] | None:
        """Return (rect_sums, y_offset, x_offset) for valid top-lefts only.

        Valid top-lefts keep the margin-expanded display rect inside [0,W]x[0,H].
        """
        H, W = heatmap.shape
        y0 = self.margin_size_y
        x0 = self.margin_size_x
        # exclusive ends for top-left indices
        y1 = H - self.rect_h - self.margin_size_y + 1
        x1 = W - self.rect_w - self.margin_size_x + 1

        if y1 <= y0 or x1 <= x0:
            return None

        S = (
            np.pad(heatmap, ((1, 0), (1, 0)), mode="constant")
            .cumsum(axis=0)
            .cumsum(axis=1)
        )

        # Only evaluate sums for valid top-lefts (no post-hoc discard).
        rect_sums = (
            S[y0 + self.rect_h : y1 + self.rect_h, x0 + self.rect_w : x1 + self.rect_w]
            - S[y0:y1, x0 + self.rect_w : x1 + self.rect_w]
            - S[y0 + self.rect_h : y1 + self.rect_h, x0:x1]
            + S[y0:y1, x0:x1]
        )
        return rect_sums, y0, x0

    def select_topk(
        self,
        heatmap_dict: dict[str, np.ndarray],
    ) -> list[FocusAreaCandidate]:
        """
        heatmap_dict:
            {place: heatmap} の辞書。
            各 heatmap の shape は違っていてもよい。

        return:
            selected_candidates: list[FocusAreaCandidate]
        """

        places = list(heatmap_dict.keys())
        candidates: list[FocusAreaCandidate] = []

        for place in places:
            heatmap = heatmap_dict[place]

            if heatmap.ndim != 2:
                raise ValueError(
                    f"{place}: heatmap must be 2D, got shape {heatmap.shape}"
                )

            result = self._rect_sum_map(heatmap)

            if result is None:
                continue

            rect_sums, y_offset, x_offset = result

            flat = rect_sums.ravel()
            order = np.argsort(flat)[::-1]

            ys, xs = np.unravel_index(order, rect_sums.shape)

            for y, x, score in zip(ys, xs, flat[order]):
                candidates.append(
                    FocusAreaCandidate(
                        place,
                        int(y) + y_offset,
                        int(x) + x_offset,
                        float(score),
                    )
                )

        candidates.sort(key=lambda t: t.score, reverse=True)

        selected_candidates = self._nms_rects(candidates)

        return selected_candidates


class FocusAreaDrawer:
    def __init__(
        self,
        rect_h: int,
        rect_w: int,
        margin_scale: float,
        grid_size: int,
        back_img_scale: float,
        focus_colors: list[tuple[int, int, int]],
        map_config_dict: dict[str, MapConfig] | None = None,
        line_width_on_each_map: int = 4,
        line_width_on_all_maps: int = 7,
        all_map_img: np.ndarray | None = None,
        draw_style: DrawStyle | None = None,
    ):
        self.rect_h = rect_h
        self.rect_w = rect_w
        self.margin_size_x, self.margin_size_y = self._get_margin_size(
            rect_h, rect_w, margin_scale
        )

        self.grid_size = grid_size
        self.back_img_scale = back_img_scale
        self.focus_colors = focus_colors
        self.map_config_dict = map_config_dict
        self.line_width_on_each_map = line_width_on_each_map
        self.line_width_on_all_maps = line_width_on_all_maps
        self.all_map_img = all_map_img
        self.draw_style = draw_style or DrawStyle()

    def _get_margin_size(self, rect_h: int, rect_w: int, margin_scale: float):
        rect_h_with_margin = int(rect_h * margin_scale)
        rect_w_with_margin = int(rect_w * margin_scale)
        margin_size_y = (rect_h_with_margin - rect_h) // 2
        margin_size_x = (rect_w_with_margin - rect_w) // 2
        return margin_size_x, margin_size_y

    def draw_focus_areas_on_each_place(
        self,
        focus_areas: list[FocusAreaCandidate],
        back_img_dict: dict[str, np.ndarray],
    ):
        img_dict_with_focus_areas = back_img_dict.copy()
        map_top_left_x, map_top_left_y = 0, 0
        for i, focus_area in enumerate(focus_areas):
            place = focus_area.place
            l, t, r, b = focus_area._get_area(
                map_top_left_x,
                map_top_left_y,
                self.rect_h,
                self.rect_w,
                self.margin_size_x,
                self.margin_size_y,
                self.grid_size,
                self.back_img_scale,
            )
            cv2.rectangle(
                img_dict_with_focus_areas[place],
                (int(l), int(t)),
                (int(r), int(b)),
                self.focus_colors[i],
                self.line_width_on_each_map,
            )
        return img_dict_with_focus_areas

    def render_focus_patch(
        self,
        focus_area: FocusAreaCandidate,
        track_data: TrackData,
        color: tuple[int, int, int],
    ) -> np.ndarray:
        """Independently render a focus ROI at focus.draw_style (not cropped from trajectory)."""
        if self.all_map_img is None:
            raise ValueError("all_map_img is required to render focus patches")
        if self.map_config_dict is None:
            raise ValueError("map_config_dict is required to render focus patches")

        map_config = self.map_config_dict[focus_area.place]
        map_top_left_x = map_config.all_map_left_top_coor[0]
        map_top_left_y = map_config.all_map_left_top_coor[1]
        l, t, r, b = focus_area._get_area(
            map_top_left_x,
            map_top_left_y,
            self.rect_h,
            self.rect_w,
            self.margin_size_x,
            self.margin_size_y,
            self.grid_size,
            back_img_scale=1.0,
        )
        x0 = max(0, int(np.floor(l)))
        y0 = max(0, int(np.floor(t)))
        x1 = min(self.all_map_img.shape[1], int(np.ceil(r)))
        y1 = min(self.all_map_img.shape[0], int(np.ceil(b)))
        if x1 <= x0 or y1 <= y0:
            raise ValueError(
                f"invalid focus ROI for {focus_area.place}: {(x0, y0, x1, y1)}"
            )

        roi = self.all_map_img[y0:y1, x0:x1]
        scale = self.draw_style.scale
        out_w = max(1, int(round(roi.shape[1] * scale)))
        out_h = max(1, int(round(roi.shape[0] * scale)))
        patch = cv2.resize(roi, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        patch = draw_tracks(
            patch,
            track_data,
            draw_style=self.draw_style,
            roi_origin=(float(x0), float(y0)),
        )
        cv2.rectangle(
            patch,
            (0, 0),
            (out_w - 1, out_h - 1),
            color,
            self.line_width_on_all_maps,
        )
        return patch

    def draw_focus_areas_on_all_place(
        self,
        focus_areas: list[FocusAreaCandidate],
        back_img: np.ndarray,
        track_data_dict: dict[str, TrackData],
    ) -> tuple[np.ndarray, list[tuple[str, np.ndarray, float]]]:
        img_with_focus_areas = back_img.copy()
        topk: list[tuple[str, np.ndarray, float]] = []
        for i, focus_area in enumerate(focus_areas):
            place = focus_area.place
            map_config = self.map_config_dict[place]
            map_top_left_x = map_config.all_map_left_top_coor[0]
            map_top_left_y = map_config.all_map_left_top_coor[1]
            l, t, r, b = focus_area._get_area(
                map_top_left_x,
                map_top_left_y,
                self.rect_h,
                self.rect_w,
                self.margin_size_x,
                self.margin_size_y,
                self.grid_size,
                self.back_img_scale,
            )
            color = self.focus_colors[i]
            cv2.rectangle(
                img_with_focus_areas,
                (int(l), int(t)),
                (int(r), int(b)),
                color,
                self.line_width_on_all_maps,
            )
            patch = self.render_focus_patch(
                focus_area,
                track_data_dict[place],
                color,
            )
            topk.append((place, patch, focus_area.score))

        return img_with_focus_areas, topk

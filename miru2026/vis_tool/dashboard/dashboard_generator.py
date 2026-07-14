"""Compose per-timestamp visualization parts into one dashboard image."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class DashboardConfig:
    gap: int = 12
    gap_color: tuple[int, int, int] = (0, 0, 0)  # BGR
    place_inner_gap: int = 8  # between edge and heatmap|graph
    edge_h: int = 441  # camera row height in px
    top_k: int = 3
    left: list[str] = field(
        default_factory=lambda: ["Kokusaibashi", "WorldPorters"]
    )
    mid_bottom: list[str] = field(
        default_factory=lambda: ["Chosha", "Akarenga"]
    )


@dataclass(frozen=True)
class DerivedLayout:
    panel_w: int
    panel_h: int
    edge_h: int
    bottom_h: int
    place_inner_gap: int
    traj_h: int
    map_w: int
    gap: int
    top_k: int
    top_size: int
    canvas_w: int
    canvas_h: int
    origin_x: int
    origin_y: int
    mid_x: int
    right_x: int
    mid_bottom_y: int


def _parse_bgr(value, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if value is None:
        return default
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"gap_color must be a 3-element BGR list, got {value!r}")
    return (int(value[0]), int(value[1]), int(value[2]))


def load_dashboard_config(path: str | Path) -> DashboardConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return DashboardConfig(
        gap=int(data.get("gap", 12)),
        gap_color=_parse_bgr(data.get("gap_color"), (0, 0, 0)),
        place_inner_gap=int(data.get("place_inner_gap", 8)),
        edge_h=int(data.get("edge_h", 441)),
        top_k=int(data.get("top_k", 3)),
        left=list(data.get("left") or ["Kokusaibashi", "WorldPorters"]),
        mid_bottom=list(data.get("mid_bottom") or ["Chosha", "Akarenga"]),
    )


def _height_for_width(img: np.ndarray, width: int) -> int:
    """Height when scaling img to the given width while keeping aspect ratio."""
    h, w = img.shape[:2]
    return max(1, int(round(width * h / w)))


def _width_for_height(img: np.ndarray, height: int) -> int:
    """Width when scaling img to the given height while keeping aspect ratio."""
    h, w = img.shape[:2]
    return max(1, int(round(height * w / h)))


def _bottom_h_from_graphs(panel_w: int, graphs: list[np.ndarray]) -> int:
    """
    Height of heatmap|graph row: square heatmap of side s beside graph (panel_w-s)xs.
    Choose s so the graph box matches the graph's native aspect.
    """
    if not graphs:
        raise ValueError("at least one graph image is required to derive bottom_h")
    candidates = []
    for graph in graphs:
        gh, gw = graph.shape[:2]
        # s / (panel_w - s) = gh / gw  =>  s = panel_w * gh / (gw + gh)
        s = int(round(panel_w * gh / (gw + gh)))
        candidates.append(s)
    bottom_h = max(candidates)
    bottom_h = min(bottom_h, panel_w - 1)
    return max(1, bottom_h)


def _derive_layout(
    cfg: DashboardConfig,
    traj: np.ndarray,
    edges: list[np.ndarray],
    graphs: list[np.ndarray],
) -> DerivedLayout:
    n_mid = len(cfg.mid_bottom)
    if n_mid < 1:
        raise ValueError("dashboard config.mid_bottom must contain at least one place")
    if cfg.gap < 0:
        raise ValueError("dashboard config.gap must be >= 0")
    if cfg.place_inner_gap < 0:
        raise ValueError("dashboard config.place_inner_gap must be >= 0")
    if cfg.edge_h < 1:
        raise ValueError("dashboard config.edge_h must be >= 1")
    if cfg.top_k < 1:
        raise ValueError("dashboard config.top_k must be >= 1")
    if not edges:
        raise ValueError("at least one edge image is required to derive panel_w")

    edge_h = cfg.edge_h
    panel_w = max(_width_for_height(edge, edge_h) for edge in edges)
    map_w = n_mid * panel_w + (n_mid - 1) * cfg.gap

    bottom_h = _bottom_h_from_graphs(panel_w, graphs)
    if panel_w <= bottom_h:
        raise ValueError(
            f"derived bottom_h={bottom_h} too large for panel_w={panel_w}"
        )
    panel_h = edge_h + cfg.place_inner_gap + bottom_h

    traj_h = _height_for_width(traj, map_w)
    # Content area (inside outer margin).
    content_h = traj_h + cfg.gap + panel_h
    top_size = (content_h - (cfg.top_k - 1) * cfg.gap) // cfg.top_k
    if top_size < 1:
        raise ValueError(
            f"derived top_size={top_size} invalid for content_h={content_h}, top_k={cfg.top_k}"
        )

    content_w = panel_w + cfg.gap + map_w + cfg.gap + top_size
    # Outer margin equals gap on all four sides.
    margin = cfg.gap
    canvas_w = content_w + 2 * margin
    canvas_h = content_h + 2 * margin
    origin_x = margin
    origin_y = margin
    mid_x = origin_x + panel_w + cfg.gap
    right_x = mid_x + map_w + cfg.gap
    mid_bottom_y = origin_y + traj_h + cfg.gap
    return DerivedLayout(
        panel_w=panel_w,
        panel_h=panel_h,
        edge_h=edge_h,
        bottom_h=bottom_h,
        place_inner_gap=cfg.place_inner_gap,
        traj_h=traj_h,
        map_w=map_w,
        gap=cfg.gap,
        top_k=cfg.top_k,
        top_size=top_size,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        origin_x=origin_x,
        origin_y=origin_y,
        mid_x=mid_x,
        right_x=right_x,
        mid_bottom_y=mid_bottom_y,
    )


def _fit_to_box(
    img: np.ndarray,
    width: int,
    height: int,
    pad_color: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Resize keeping aspect ratio; letterbox (contain) into (width, height)."""
    h, w = img.shape[:2]
    scale = min(width / w, height / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), pad_color, dtype=np.uint8)
    x = (width - new_w) // 2
    y = (height - new_h) // 2
    canvas[y : y + new_h, x : x + new_w] = resized
    return canvas


def _paste(canvas: np.ndarray, img: np.ndarray, x: int, y: int) -> None:
    h, w = img.shape[:2]
    canvas[y : y + h, x : x + w] = img


def _load_required(parts_dir: Path, name: str) -> np.ndarray:
    path = parts_dir / name
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Missing or unreadable image: {path}")
    return img


class DashboardGenerator:
    """Merge part images into a dashboard layout from a fixed config."""

    def __init__(self, config: DashboardConfig | str | Path):
        if not isinstance(config, DashboardConfig):
            config = load_dashboard_config(config)
        self.config = config
        if len(config.left) < 1:
            raise ValueError("dashboard config.left must contain at least one place")
        if len(config.mid_bottom) < 1:
            raise ValueError(
                "dashboard config.mid_bottom must contain at least one place"
            )
        self.layout: DerivedLayout | None = None

    def build_place_panel(
        self,
        edge: np.ndarray,
        heatmap: np.ndarray,
        graph: np.ndarray,
        layout: DerivedLayout,
    ) -> np.ndarray:
        """Compose [edge on top; gap; heatmap | graph on bottom]."""
        cfg = self.config
        pad = cfg.gap_color
        panel_w = layout.panel_w
        panel_h = layout.panel_h
        edge_h = layout.edge_h
        bottom_h = layout.bottom_h
        bottom_y = edge_h + layout.place_inner_gap

        panel = np.full((panel_h, panel_w, 3), pad, dtype=np.uint8)
        _paste(panel, _fit_to_box(edge, panel_w, edge_h, pad), 0, 0)

        hm_side = bottom_h
        graph_w = panel_w - hm_side
        _paste(panel, _fit_to_box(heatmap, hm_side, hm_side, pad), 0, bottom_y)
        _paste(panel, _fit_to_box(graph, graph_w, bottom_h, pad), hm_side, bottom_y)
        return panel

    def merge(self, parts_dir: Path) -> np.ndarray:
        """
        Layout (reference-aligned):
          [left[0]] [     trajectory (tall)   ] [top01]
          [left[1]] [                         ] [top02]
          [  gap  ] [ mid_bottom ...          ] [top_k]
        """
        cfg = self.config
        pad = cfg.gap_color
        places = list(cfg.left) + list(cfg.mid_bottom)

        traj = _load_required(parts_dir, "trajectory_img.jpg")
        edges = {
            place: _load_required(parts_dir, f"edge_{place}.jpg") for place in places
        }
        heatmaps = {
            place: _load_required(parts_dir, f"heatmap_img_{place}.jpg")
            for place in places
        }
        graphs = {
            place: _load_required(parts_dir, f"graph_{place}.jpg") for place in places
        }
        layout = _derive_layout(
            cfg, traj, list(edges.values()), list(graphs.values())
        )
        self.layout = layout

        panels: dict[str, np.ndarray] = {}
        for place in places:
            panels[place] = self.build_place_panel(
                edges[place],
                heatmaps[place],
                graphs[place],
                layout,
            )

        canvas = np.full(
            (layout.canvas_h, layout.canvas_w, 3),
            pad,
            dtype=np.uint8,
        )

        # Left column (top-aligned; bottom may remain gap_color)
        for i, place in enumerate(cfg.left):
            _paste(
                canvas,
                panels[place],
                layout.origin_x,
                layout.origin_y + i * (layout.panel_h + layout.gap),
            )

        # Middle: trajectory on top (height from map aspect), place panels below
        _paste(
            canvas,
            _fit_to_box(traj, layout.map_w, layout.traj_h, pad),
            layout.mid_x,
            layout.origin_y,
        )
        for i, place in enumerate(cfg.mid_bottom):
            _paste(
                canvas,
                panels[place],
                layout.mid_x + i * (layout.panel_w + layout.gap),
                layout.mid_bottom_y,
            )

        # Right column: focus tops fill content height
        for i in range(layout.top_k):
            top = _load_required(parts_dir, f"top{i + 1:02d}.jpg")
            y = layout.origin_y + i * (layout.top_size + layout.gap)
            _paste(
                canvas,
                _fit_to_box(top, layout.top_size, layout.top_size, pad),
                layout.right_x,
                y,
            )

        return canvas

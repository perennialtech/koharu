"""Lightweight CPU bridge-wrapper gate for `koharu-layout-3` (`apexM7`).

Suppresses coarse multi-block wrapper proposals that would otherwise transitively weld
distinct text blocks together inside `merge_text_blocks()`.

Properties:
  - Runs strictly on `text` detections bridging `>= 2` mutually disjoint child `text`
    detections (`0.0 ms` image work on pages without bridges).
  - Never drops leaf text detections (`0%` standalone recall regression by construction).
  - Zero extra runtime dependencies beyond `numpy`, `cv2`, and `PIL` (evaluates the
    exported LightGBM + LogisticRegression blend directly from `bridge_gate_v1.json.gz`).
"""

from __future__ import annotations

import functools
import gzip
import importlib.resources
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from koharu.models.layout3 import LETTERING_NMS_IOU, LayoutDetection

_BRIDGE_CHILD_CONTAINMENT = 0.50
_BRIDGE_CHILD_AREA_RATIO = 1.15
_BRIDGE_CHILD_DISJOINT_IOU = 0.10
_BRIDGE_BUBBLE_CONTAINMENT = 0.60
_BRIDGE_NEIGHBOUR_GAP = 0.60
_BRIDGE_NEIGHBOUR_SHARED = 0.50
_CROP_MIN_SHORT = 384
_CROP_MAX_LONG = 1280

Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class _FlatTree:
    feat: tuple[int, ...]
    thresh: tuple[float, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]
    default_left: tuple[int, ...]
    leaf_val: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class BridgeGateModel:
    """Self-contained pure-NumPy evaluator for the exported A1 bridge classifier."""

    columns: tuple[str, ...]
    weight_lgbm: float
    weight_logreg: float
    tau_drop: float
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    lr_coef: np.ndarray
    lr_intercept: float
    trees: tuple[_FlatTree, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BridgeGateModel:
        trees = tuple(
            _FlatTree(
                feat=tuple(int(v) for v in t["f"]),
                thresh=tuple(float(v) for v in t["t"]),
                left=tuple(int(v) for v in t["l"]),
                right=tuple(int(v) for v in t["r"]),
                default_left=tuple(int(v) for v in t["d"]),
                leaf_val=tuple(float(v) for v in t["v"]),
            )
            for t in data["lgbm_trees"]
        )
        return cls(
            columns=tuple(str(c) for c in data["columns"]),
            weight_lgbm=float(data["weight_lgbm"]),
            weight_logreg=float(data["weight_logreg"]),
            tau_drop=float(data["tau_drop"]),
            scaler_mean=np.asarray(data["scaler_mean"], dtype=np.float64),
            scaler_scale=np.asarray(data["scaler_scale"], dtype=np.float64),
            lr_coef=np.asarray(data["lr_coef"], dtype=np.float64),
            lr_intercept=float(data["lr_intercept"]),
            trees=trees,
        )

    @classmethod
    def load_file(cls, path: Path) -> BridgeGateModel:
        with gzip.open(path, "rb") as fh:
            return cls.from_dict(json.loads(fh.read().decode("utf-8")))

    @classmethod
    @functools.lru_cache(maxsize=1)
    def load_default(cls) -> BridgeGateModel:
        res = importlib.resources.files("koharu.pipeline").joinpath("bridge_gate_v1.json.gz")
        with res.open("rb") as raw, gzip.open(raw, "rb") as fh:
            return cls.from_dict(json.loads(fh.read().decode("utf-8")))

    def predict_proba_vector(self, features: dict[str, float]) -> float:
        """Return `P(cohesive_paragraph)` in `[0, 1]`; drop wrapper when `< tau_drop`."""
        x = np.empty(len(self.columns), dtype=np.float64)
        for i, col in enumerate(self.columns):
            val = float(features[col])
            x[i] = val if math.isfinite(val) else 0.0

        lgb_raw = 0.0
        for tree in self.trees:
            f = tree.feat
            t = tree.thresh
            l_ch = tree.left
            r_ch = tree.right
            d_l = tree.default_left
            val_t = tree.leaf_val
            node = 0
            while True:
                fi = f[node]
                if fi < 0:
                    lgb_raw += val_t[node]
                    break
                xval = x[fi]
                if math.isnan(xval):
                    node = l_ch[node] if d_l[node] else r_ch[node]
                elif xval <= t[node]:
                    node = l_ch[node]
                else:
                    node = r_ch[node]

        lr_raw = float(np.dot((x - self.scaler_mean) / self.scaler_scale, self.lr_coef)) + (
            self.lr_intercept
        )
        comb = self.weight_lgbm * lgb_raw + self.weight_logreg * lr_raw
        comb = max(-40.0, min(40.0, comb))
        return 1.0 / (1.0 + math.exp(-comb))


def _box_area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter_area(a: Box, b: Box) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _box_iou(a: Box, b: Box) -> float:
    inter = _inter_area(a, b)
    union = _box_area(a) + _box_area(b) - inter
    return 0.0 if union <= 0.0 else inter / union


def _box_containment(inner: Box, outer: Box) -> float:
    ia = _box_area(inner)
    return 0.0 if ia <= 0.0 else _inter_area(inner, outer) / ia


def _neighbouring_lines(a: Box, b: Box) -> bool:
    v1, v2 = (a[3] - a[1]) > (a[2] - a[0]), (b[3] - b[1]) > (b[2] - b[0])
    if v1 != v2:
        return False
    across, along = (0, 1) if v1 else (1, 0)
    line = min(a[across + 2] - a[across], b[across + 2] - b[across])
    gap = max(a[across], b[across]) - min(a[across + 2], b[across + 2])
    shared = min(a[along + 2], b[along + 2]) - max(a[along], b[along])
    shorter = min(a[along + 2] - a[along], b[along + 2] - b[along])
    return gap <= line * _BRIDGE_NEIGHBOUR_GAP and shared >= shorter * _BRIDGE_NEIGHBOUR_SHARED


def _children_uf_components(child_boxes: Sequence[Box], bubble_boxes: Sequence[Box]) -> int:
    n = len(child_boxes)
    containers: list[int | None] = []
    for tb in child_boxes:
        best_b: int | None = None
        best_key: tuple[float, float] | None = None
        for b_idx, bb in enumerate(bubble_boxes):
            share = _box_containment(tb, bb)
            if share >= _BRIDGE_BUBBLE_CONTAINMENT:
                key = (share, -_box_area(bb))
                if best_key is None or key > best_key:
                    best_key, best_b = key, b_idx
        containers.append(best_b)

    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            b1, b2 = child_boxes[i], child_boxes[j]
            c1, c2 = containers[i], containers[j]
            same_allowed = (
                c1 is None
                or c2 is None
                or c1 == c2
                or _box_containment(bubble_boxes[c2], bubble_boxes[c1]) >= 0.5
                or _box_containment(bubble_boxes[c1], bubble_boxes[c2]) >= 0.5
            )
            same_text = _inter_area(b1, b2) >= min(_box_area(b1), _box_area(b2)) * 0.5
            if (same_allowed and same_text) or (c1 == c2 and _neighbouring_lines(b1, b2)):
                parent[root(j)] = root(i)
    return len({root(i) for i in range(n)})


def _box_gap_xy(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    dx = max(0.0, max(float(a[0]), float(b[0])) - min(float(a[2]), float(b[2])))
    dy = max(0.0, max(float(a[1]), float(b[1])) - min(float(a[3]), float(b[3])))
    return dx, dy, math.hypot(dx, dy)


def _mst_edges(boxes: np.ndarray) -> list[tuple[int, int, float, float, float]]:
    n = len(boxes)
    if n < 2:
        return []
    dist = np.zeros((n, n), dtype=np.float64)
    dxs = np.zeros((n, n), dtype=np.float64)
    dys = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy, d = _box_gap_xy(boxes[i], boxes[j])
            if d == 0.0:
                cx_i = 0.5 * (boxes[i, 0] + boxes[i, 2])
                cy_i = 0.5 * (boxes[i, 1] + boxes[i, 3])
                cx_j = 0.5 * (boxes[j, 0] + boxes[j, 2])
                cy_j = 0.5 * (boxes[j, 1] + boxes[j, 3])
                d_tie = 1e-4 * math.hypot(cx_i - cx_j, cy_i - cy_j)
            else:
                d_tie = d
            dist[i, j] = dist[j, i] = d_tie
            dxs[i, j] = dxs[j, i] = dx
            dys[i, j] = dys[j, i] = dy

    in_tree = [False] * n
    in_tree[0] = True
    edges: list[tuple[int, int, float, float, float]] = []
    for _ in range(n - 1):
        best: tuple[float, int, int] | None = None
        for u in range(n):
            if not in_tree[u]:
                continue
            for v in range(n):
                if in_tree[v]:
                    continue
                if best is None or dist[u, v] < best[0]:
                    best = (dist[u, v], u, v)
        assert best is not None
        _, u, v = best
        in_tree[v] = True
        dx, dy = float(dxs[u, v]), float(dys[u, v])
        edges.append((u, v, dx, dy, math.hypot(dx, dy)))
    return edges


def _union_fill_ratio(wrapper_box: np.ndarray, child_boxes: np.ndarray) -> float:
    wx0, wy0, wx1, wy1 = (float(v) for v in wrapper_box)
    ww = max(1e-3, wx1 - wx0)
    wh = max(1e-3, wy1 - wy0)
    grid = np.zeros((64, 64), dtype=np.uint8)
    for b in child_boxes:
        x0 = max(0, min(64, int(math.floor((float(b[0]) - wx0) / ww * 64.0))))
        y0 = max(0, min(64, int(math.floor((float(b[1]) - wy0) / wh * 64.0))))
        x1 = max(0, min(64, int(math.ceil((float(b[2]) - wx0) / ww * 64.0))))
        y1 = max(0, min(64, int(math.ceil((float(b[3]) - wy0) / wh * 64.0))))
        if x1 > x0 and y1 > y0:
            grid[y0:y1, x0:x1] = 1
    return float(grid.mean())


def _render_bridge_crop(
    image_rgb: np.ndarray, wrapper_bbox: Box, children_bboxes: Sequence[Box]
) -> tuple[np.ndarray, list[float], list[list[float]]]:
    """Crop padded region around wrapper + children at training-parity scale."""
    h, w = image_rgb.shape[:2]
    all_boxes = [wrapper_bbox, *children_bboxes]
    ux0 = min(b[0] for b in all_boxes)
    uy0 = min(b[1] for b in all_boxes)
    ux1 = max(b[2] for b in all_boxes)
    uy1 = max(b[3] for b in all_boxes)
    pad = max(48.0, 0.25 * max(ux1 - ux0, uy1 - uy0))
    cx0 = max(0, math.floor(ux0 - pad))
    cy0 = max(0, math.floor(uy0 - pad))
    cx1 = min(w, math.ceil(ux1 + pad))
    cy1 = min(h, math.ceil(uy1 + pad))
    sub = image_rgb[cy0:cy1, cx0:cx1]
    ch, cw = sub.shape[:2]
    sc = 1.0
    if min(cw, ch) < _CROP_MIN_SHORT:
        sc = _CROP_MIN_SHORT / max(1, min(cw, ch))
    if max(cw, ch) * sc > _CROP_MAX_LONG:
        sc = _CROP_MAX_LONG / max(1, max(cw, ch))
    if abs(sc - 1.0) > 0.01:
        nw = max(1, round(cw * sc))
        nh = max(1, round(ch * sc))
        crop_rgb = np.asarray(
            Image.fromarray(sub, mode="RGB").resize((nw, nh), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    else:
        nw, nh = cw, ch
        crop_rgb = sub

    def _map(b: Box) -> list[float]:
        return [
            round(max(0.0, min(float(nw), (b[0] - cx0) * sc)), 2),
            round(max(0.0, min(float(nh), (b[1] - cy0) * sc)), 2),
            round(max(0.0, min(float(nw), (b[2] - cx0) * sc)), 2),
            round(max(0.0, min(float(nh), (b[3] - cy0) * sc)), 2),
        ]

    return crop_rgb, _map(wrapper_bbox), [_map(cb) for cb in children_bboxes]


def _child_bg_fg_stats(
    rgb: np.ndarray, gray: np.ndarray, box: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray, float, float]:
    h, w = gray.shape
    x0 = max(0, min(w - 1, int(math.floor(float(box[0])))))
    y0 = max(0, min(h - 1, int(math.floor(float(box[1])))))
    x1 = max(x0 + 1, min(w, int(math.ceil(float(box[2])))))
    y1 = max(y0 + 1, min(h, int(math.ceil(float(box[3])))))

    patch_rgb = rgb[y0:y1, x0:x1].astype(np.float32)
    patch_g = gray[y0:y1, x0:x1].astype(np.float32)

    bx0, by0 = max(0, x0 - 2), max(0, y0 - 2)
    bx1, by1 = min(w, x1 + 2), min(h, y1 + 2)
    ring_rgb = rgb[by0:by1, bx0:bx1].astype(np.float32)
    ring_g = gray[by0:by1, bx0:bx1].astype(np.float32)
    rh, rw = ring_g.shape
    ring_mask = np.ones((rh, rw), dtype=bool)
    if rh > 4 and rw > 4:
        ring_mask[2 : rh - 2, 2 : rw - 2] = False
    bg_pixels_rgb = ring_rgb[ring_mask]
    bg_pixels_g = ring_g[ring_mask]
    if len(bg_pixels_g) == 0:
        bg_pixels_rgb = patch_rgb.reshape(-1, 3)
        bg_pixels_g = patch_g.reshape(-1)
    bg_rgb = np.median(bg_pixels_rgb, axis=0)
    bg_luma = float(np.median(bg_pixels_g))

    flat_rgb = patch_rgb.reshape(-1, 3)
    flat_g = patch_g.reshape(-1)
    cdist = np.linalg.norm(flat_rgb - bg_rgb[None, :], axis=1)
    if len(cdist) == 0:
        return bg_rgb, bg_luma, bg_rgb, bg_luma, 0.0
    thresh = max(30.0, float(np.percentile(cdist, 80)))
    fg_mask = cdist >= thresh
    if not np.any(fg_mask):
        top_idx = int(np.argmax(cdist))
        fg_rgb = flat_rgb[top_idx]
        fg_luma = float(flat_g[top_idx])
        ink_dens = 0.0
    else:
        fg_rgb = np.median(flat_rgb[fg_mask], axis=0)
        fg_luma = float(np.median(flat_g[fg_mask]))
        ink_dens = float((cdist >= 35.0).mean())
    return bg_rgb, bg_luma, fg_rgb, fg_luma, ink_dens


def _extract_gap_pixel_features(
    rgb: np.ndarray,
    wrapper_in_crop: Sequence[float],
    children_in_crop: Sequence[Sequence[float]],
) -> dict[str, float]:
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy) / (255.0 * 4.0)
    grad_x = np.abs(gx) / (255.0 * 4.0)
    grad_y = np.abs(gy) / (255.0 * 4.0)

    wbox = np.asarray(wrapper_in_crop, dtype=np.float64)
    cboxes = np.asarray(children_in_crop, dtype=np.float64)
    edges = _mst_edges(cboxes)
    ch_stats = [_child_bg_fg_stats(rgb, gray, b) for b in cboxes]

    gap_luma_p05: list[float] = []
    gap_line_dark: list[float] = []
    gap_line_bright: list[float] = []
    gap_line_edge: list[float] = []
    gap_edge_dens: list[float] = []
    gap_cstd: list[float] = []
    bg_rgb_d: list[float] = []
    bg_luma_d: list[float] = []
    fg_rgb_d: list[float] = []
    fg_luma_d: list[float] = []
    ink_ratio: list[float] = []

    for u, v, dx, dy, _d in edges:
        a, b = cboxes[u], cboxes[v]
        bg_u, bgl_u, fg_u, fgl_u, ink_u = ch_stats[u]
        bg_v, bgl_v, fg_v, fgl_v, ink_v = ch_stats[v]
        bg_rgb_d.append(float(np.linalg.norm(bg_u - bg_v)) / 441.67)
        bg_luma_d.append(abs(bgl_u - bgl_v) / 255.0)
        fg_rgb_d.append(float(np.linalg.norm(fg_u - fg_v)) / 441.67)
        fg_luma_d.append(abs(fgl_u - fgl_v) / 255.0)
        ink_ratio.append(max(ink_u, ink_v) / max(min(ink_u, ink_v), 0.02))

        if dy >= dx:
            y_lo = min(float(a[3]), float(b[3]))
            y_hi = max(float(a[1]), float(b[1]))
            if y_hi - y_lo < 3.0:
                mid = 0.5 * (y_lo + y_hi)
                y_lo, y_hi = mid - 2.0, mid + 2.0
            ov_x0 = max(float(a[0]), float(b[0]))
            ov_x1 = min(float(a[2]), float(b[2]))
            if ov_x1 - ov_x0 < 6.0:
                c_x0 = min(0.5 * (a[0] + a[2]), 0.5 * (b[0] + b[2]))
                c_x1 = max(0.5 * (a[0] + a[2]), 0.5 * (b[0] + b[2]))
                ov_x0, ov_x1 = c_x0 - 4.0, c_x1 + 4.0
            sx0 = max(0, min(w - 1, int(math.floor(ov_x0))))
            sx1 = max(sx0 + 1, min(w, int(math.ceil(ov_x1))))
            sy0 = max(0, min(h - 1, int(math.floor(y_lo))))
            sy1 = max(sy0 + 1, min(h, int(math.ceil(y_hi))))
            axis_reduce = 1
            dir_grad = grad_y[sy0:sy1, sx0:sx1]
        else:
            x_lo = min(float(a[2]), float(b[2]))
            x_hi = max(float(a[0]), float(b[0]))
            if x_hi - x_lo < 3.0:
                mid = 0.5 * (x_lo + x_hi)
                x_lo, x_hi = mid - 2.0, mid + 2.0
            ov_y0 = max(float(a[1]), float(b[1]))
            ov_y1 = min(float(a[3]), float(b[3]))
            if ov_y1 - ov_y0 < 6.0:
                c_y0 = min(0.5 * (a[1] + a[3]), 0.5 * (b[1] + b[3]))
                c_y1 = max(0.5 * (a[1] + a[3]), 0.5 * (b[1] + b[3]))
                ov_y0, ov_y1 = c_y0 - 4.0, c_y1 + 4.0
            sx0 = max(0, min(w - 1, int(math.floor(x_lo))))
            sx1 = max(sx0 + 1, min(w, int(math.ceil(x_hi))))
            sy0 = max(0, min(h - 1, int(math.floor(ov_y0))))
            sy1 = max(sy0 + 1, min(h, int(math.ceil(ov_y1))))
            axis_reduce = 0
            dir_grad = grad_x[sy0:sy1, sx0:sx1]

        strip_g = gray[sy0:sy1, sx0:sx1].astype(np.float32) / 255.0
        strip_rgb = rgb[sy0:sy1, sx0:sx1].astype(np.float32) / 255.0
        strip_gm = grad_mag[sy0:sy1, sx0:sx1]

        gap_luma_p05.append(float(np.percentile(strip_g, 5)))
        gap_line_dark.append(float(np.max((1.0 - strip_g).mean(axis=axis_reduce))))
        gap_line_bright.append(float(np.max(strip_g.mean(axis=axis_reduce))))
        gap_line_edge.append(float(np.max(dir_grad.mean(axis=axis_reduce))))
        gap_edge_dens.append(float(strip_gm.mean()))
        gap_cstd.append(float(strip_rgb.reshape(-1, 3).std(axis=0).mean()))

    wx0 = max(0, min(w - 1, int(math.floor(float(wbox[0])))))
    wy0 = max(0, min(h - 1, int(math.floor(float(wbox[1])))))
    wx1 = max(wx0 + 1, min(w, int(math.ceil(float(wbox[2])))))
    wy1 = max(wy0 + 1, min(h, int(math.ceil(float(wbox[3])))))
    nc_mask = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
    for b in cboxes:
        cx0 = max(0, min(wx1 - wx0, int(math.floor(float(b[0]))) - wx0))
        cy0 = max(0, min(wy1 - wy0, int(math.floor(float(b[1]))) - wy0))
        cx1 = max(0, min(wx1 - wx0, int(math.ceil(float(b[2]))) - wx0))
        cy1 = max(0, min(wy1 - wy0, int(math.ceil(float(b[3]))) - wy0))
        if cx1 > cx0 and cy1 > cy0:
            nc_mask[cy0:cy1, cx0:cx1] = False

    w_gm = grad_mag[wy0:wy1, wx0:wx1]
    w_rgb = rgb[wy0:wy1, wx0:wx1].astype(np.float32) / 255.0
    w_g = gray[wy0:wy1, wx0:wx1].astype(np.float32) / 255.0
    if np.any(nc_mask):
        nc_edge = float(w_gm[nc_mask].mean())
        nc_cstd = float(w_rgb[nc_mask].std(axis=0).mean())
        nc_g = w_g[nc_mask]
        nc_p05 = float(np.percentile(nc_g, 5))
        nc_p95 = float(np.percentile(nc_g, 95))
    else:
        nc_edge = 0.0
        nc_cstd = 0.0
        nc_p05 = float(np.percentile(w_g, 5))
        nc_p95 = float(np.percentile(w_g, 95))

    def _safe_max(xs: list[float]) -> float:
        return float(max(xs)) if xs else 0.0

    def _safe_min(xs: list[float]) -> float:
        return float(min(xs)) if xs else 0.0

    def _safe_med(xs: list[float]) -> float:
        return float(np.median(xs)) if xs else 0.0

    return {
        "gap_luma_p05_min": _safe_min(gap_luma_p05),
        "gap_luma_p05_med": _safe_med(gap_luma_p05),
        "gap_line_dark_max": _safe_max(gap_line_dark),
        "gap_line_dark_med": _safe_med(gap_line_dark),
        "gap_line_bright_max": _safe_max(gap_line_bright),
        "gap_line_edge_max": _safe_max(gap_line_edge),
        "gap_line_edge_med": _safe_med(gap_line_edge),
        "gap_edge_density_max": _safe_max(gap_edge_dens),
        "gap_edge_density_med": _safe_med(gap_edge_dens),
        "gap_color_std_max": _safe_max(gap_cstd),
        "gap_color_std_med": _safe_med(gap_cstd),
        "bg_rgb_dist_max": _safe_max(bg_rgb_d),
        "bg_rgb_dist_med": _safe_med(bg_rgb_d),
        "bg_luma_diff_max": _safe_max(bg_luma_d),
        "bg_luma_diff_med": _safe_med(bg_luma_d),
        "fg_rgb_dist_max": _safe_max(fg_rgb_d),
        "fg_rgb_dist_med": _safe_med(fg_rgb_d),
        "fg_luma_diff_max": _safe_max(fg_luma_d),
        "ink_density_ratio_max": _safe_max(ink_ratio),
        "nonchild_edge_density": nc_edge,
        "nonchild_color_std": nc_cstd,
        "nonchild_luma_p05": nc_p05,
        "nonchild_luma_p95": nc_p95,
    }


def _extract_bridge_features(
    image_rgb: np.ndarray,
    wrapper: LayoutDetection,
    children: Sequence[LayoutDetection],
    n_components_without: int,
) -> dict[str, float]:
    assert wrapper.check_logit is not None
    orig_h, orig_w = float(max(1, image_rgb.shape[0])), float(max(1, image_rgb.shape[1]))
    score = float(wrapper.score)
    c_scores = [float(c.score) for c in children]
    c_min, c_med, c_max = min(c_scores), float(np.median(c_scores)), max(c_scores)

    wbox_t = wrapper.bbox
    cboxes_t = [c.bbox for c in children]
    wbox = np.asarray(wbox_t, dtype=np.float64)
    cboxes = np.asarray(cboxes_t, dtype=np.float64)

    ww = max(1.0, float(wbox[2] - wbox[0]))
    wh = max(1.0, float(wbox[3] - wbox[1]))
    w_area = ww * wh
    cw = np.maximum(1.0, cboxes[:, 2] - cboxes[:, 0])
    ch = np.maximum(1.0, cboxes[:, 3] - cboxes[:, 1])
    c_area = cw * ch
    c_thick = np.minimum(cw, ch)
    thick_med = float(np.median(c_thick))
    thick_med_safe = max(2.0, thick_med)

    log_asp = np.log(cw / ch)
    horiz_frac = float((cw >= ch).mean())
    orient_agree = max(horiz_frac, 1.0 - horiz_frac)

    edges = _mst_edges(cboxes)
    gaps = np.asarray([e[4] for e in edges], dtype=np.float64) if edges else np.zeros(1)
    gaps_norm = gaps / thick_med_safe

    x_ov_cnt = 0
    y_ov_cnt = 0
    for u, v, _dx, _dy, _d in edges:
        a, b = cboxes[u], cboxes[v]
        ov_x = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
        ov_y = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
        if ov_x >= 0.4 * min(float(cw[u]), float(cw[v])):
            x_ov_cnt += 1
        if ov_y >= 0.4 * min(float(ch[u]), float(ch[v])):
            y_ov_cnt += 1
    n_e = max(1, len(edges))

    centers = np.stack(
        [0.5 * (cboxes[:, 0] + cboxes[:, 2]), 0.5 * (cboxes[:, 1] + cboxes[:, 3])], axis=1
    )
    if len(centers) >= 3:
        centered = centers - centers.mean(axis=0, keepdims=True)
        svals = np.linalg.svd(centered, compute_uv=False)
        spread_2d = float(svals[1] / max(float(svals[0]), 1e-3))
    else:
        spread_2d = 0.0

    align_left = float(np.std(cboxes[:, 0]) / ww)
    align_right = float(np.std(cboxes[:, 2]) / ww)
    align_cx = float(np.std(centers[:, 0]) / ww)
    align_top = float(np.std(cboxes[:, 1]) / wh)
    align_cy = float(np.std(centers[:, 1]) / wh)

    max_pw = 0.0
    for i in range(len(cboxes)):
        for j in range(i + 1, len(cboxes)):
            _, _, d = _box_gap_xy(cboxes[i], cboxes[j])
            if d > max_pw:
                max_pw = d

    feats: dict[str, float] = {
        "score": score,
        "child_score_min": c_min,
        "child_score_med": c_med,
        "child_score_max": c_max,
        "score_gap_min": c_min - score,
        "score_gap_med": c_med - score,
        "score_gap_max": c_max - score,
        "score_ratio_med": score / max(c_med, 1e-4),
        "is_A1": float(score < c_min),
        "is_A3": float(score >= c_max),
        "check_logit": float(wrapper.check_logit),
        "n_children": float(len(children)),
        "log_n_children": math.log1p(float(len(children))),
        "n_components_without": float(n_components_without),
        "max_child_iou": float(max(_box_iou(wbox_t, cb) for cb in cboxes_t)),
        "area_ratio_sum_children": float(
            _box_area(wbox_t) / max(sum(_box_area(cb) for cb in cboxes_t), 1e-9)
        ),
        "union_fill_ratio": _union_fill_ratio(wbox, cboxes),
        "w_log_aspect": math.log(ww / wh),
        "w_rel_w": ww / orig_w,
        "w_rel_h": wh / orig_h,
        "w_rel_area": w_area / (orig_w * orig_h),
        "ch_w_med_rel": float(np.median(cw)) / ww,
        "ch_h_med_rel": float(np.median(ch)) / wh,
        "ch_thick_med_rel": thick_med / min(ww, wh),
        "ch_w_cv": float(np.std(cw) / max(float(np.mean(cw)), 1e-3)),
        "ch_h_cv": float(np.std(ch) / max(float(np.mean(ch)), 1e-3)),
        "ch_area_cv": float(np.std(c_area) / max(float(np.mean(c_area)), 1e-3)),
        "ch_thick_cv": float(np.std(c_thick) / max(float(np.mean(c_thick)), 1e-3)),
        "ch_thick_ratio_max_min": float(np.max(c_thick) / max(float(np.min(c_thick)), 1.0)),
        "ch_area_ratio_max_min": float(np.max(c_area) / max(float(np.min(c_area)), 1.0)),
        "ch_log_aspect_med": float(np.median(log_asp)),
        "ch_log_aspect_std": float(np.std(log_asp)),
        "ch_orient_agree": orient_agree,
        "mst_min_gap_norm": float(np.min(gaps_norm)),
        "mst_med_gap_norm": float(np.median(gaps_norm)),
        "mst_max_gap_norm": float(np.max(gaps_norm)),
        "mst_mean_gap_norm": float(np.mean(gaps_norm)),
        "mst_gap_cv": float(np.std(gaps_norm) / max(float(np.mean(gaps_norm)), 1e-3))
        if len(gaps_norm) >= 2
        else 0.0,
        "mst_x_ov_frac": x_ov_cnt / n_e,
        "mst_y_ov_frac": y_ov_cnt / n_e,
        "mst_2d_spread": spread_2d,
        "align_left_err": align_left,
        "align_right_err": align_right,
        "align_cx_err": align_cx,
        "align_top_err": align_top,
        "align_cy_err": align_cy,
        "best_axis_align_err": min(align_left, align_right, align_cx, align_top, align_cy),
        "pairwise_max_dist_norm": max_pw / thick_med_safe,
    }
    crop_rgb, w_local, ch_local = _render_bridge_crop(image_rgb, wbox_t, cboxes_t)
    feats.update(_extract_gap_pixel_features(crop_rgb, w_local, ch_local))
    return feats


def suppress_bridge_wrappers(
    image_rgb: np.ndarray,
    detections: list[LayoutDetection],
    *,
    model: BridgeGateModel | None = None,
    tau: float | None = None,
) -> list[LayoutDetection]:
    """Drop spurious coarse multi-block text wrappers before `merge_text_blocks()`.

    Only evaluates `text` detections that bridge `>= 2` mutually disjoint child `text`
    detections across distinct union-find components. Detections without `check_logit`
    are left untouched.
    """
    text_indices = [i for i, d in enumerate(detections) if d.label == "text"]
    if len(text_indices) < 3 or image_rgb.size == 0:
        return detections
    if any(detections[i].check_logit is None for i in text_indices):
        return detections

    bubble_boxes = [d.bbox for d in detections if d.label == "bubble"]
    text_boxes = [detections[i].bbox for i in text_indices]
    text_areas = [_box_area(b) for b in text_boxes]

    drop_indices: set[int] = set()
    gate_model: BridgeGateModel | None = model
    eff_tau: float | None = tau

    for pos_i, det_i in enumerate(text_indices):
        bi = text_boxes[pos_i]
        ai = text_areas[pos_i]
        child_pos: list[int] = []
        for pos_j, _det_j in enumerate(text_indices):
            if pos_i == pos_j:
                continue
            bj = text_boxes[pos_j]
            if (
                _box_containment(bj, bi) >= _BRIDGE_CHILD_CONTAINMENT
                and _box_iou(bj, bi) < LETTERING_NMS_IOU
                and ai > text_areas[pos_j] * _BRIDGE_CHILD_AREA_RATIO
            ):
                child_pos.append(pos_j)
        if len(child_pos) < 2:
            continue

        disj_pos: list[int] = []
        for cp in sorted(child_pos, key=lambda p: -detections[text_indices[p]].score):
            if all(
                _box_iou(text_boxes[cp], text_boxes[dp]) < _BRIDGE_CHILD_DISJOINT_IOU
                for dp in disj_pos
            ):
                disj_pos.append(cp)
        if len(disj_pos) < 2:
            continue

        n_comp = _children_uf_components([text_boxes[p] for p in disj_pos], bubble_boxes)
        if n_comp < 2:
            continue

        if gate_model is None:
            gate_model = BridgeGateModel.load_default()
        if eff_tau is None:
            eff_tau = gate_model.tau_drop

        feats = _extract_bridge_features(
            image_rgb,
            detections[det_i],
            [detections[text_indices[p]] for p in disj_pos],
            n_comp,
        )
        if gate_model.predict_proba_vector(feats) < eff_tau:
            drop_indices.add(det_i)

    if not drop_indices:
        return detections
    return [d for idx, d in enumerate(detections) if idx not in drop_indices]

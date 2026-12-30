"""Compact CPU bridge-wrapper gate for `koharu-layout-3` (`apexM7`).

Drops spurious coarse multi-block text wrappers before `merge_text_blocks()` using a
150-tree pure-Python LightGBM evaluator (`bridge_gate_v1.json.gz` from
`perennialtech/koharu-layout-3-onnx`, 26 runtime-parity features). Runs strictly on `text`
boxes bridging `>= 2` mutually disjoint child `text` boxes across distinct union-find
components; leaf detections are never dropped.
"""

from __future__ import annotations

import functools
import gzip
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from koharu.models.layout3 import BRIDGE_GATE_FILE, LETTERING_NMS_IOU, LayoutDetection

Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class _Tree:
    f: tuple[int, ...]
    t: tuple[float, ...]
    lc: tuple[int, ...]
    rc: tuple[int, ...]
    v: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class BridgeGateModel:
    columns: tuple[str, ...]
    tau_drop: float
    trees: tuple[_Tree, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BridgeGateModel:
        trees = tuple(
            _Tree(
                tuple(t["f"]),
                tuple(t["t"]),
                tuple(t["l"]),
                tuple(t["r"]),
                tuple(t["v"]),
            )
            for t in data["lgbm_trees"]
        )
        return cls(tuple(data["columns"]), float(data["tau_drop"]), trees)

    @classmethod
    def load_file(cls, path: Path) -> BridgeGateModel:
        with gzip.open(path, "rb") as fh:
            return cls.from_dict(json.loads(fh.read().decode("utf-8")))

    @classmethod
    @functools.lru_cache(maxsize=1)
    def load_default(cls) -> BridgeGateModel:
        return cls.load_file(BRIDGE_GATE_FILE.resolve())

    def predict_proba(self, features: dict[str, float]) -> float:
        x = [val if math.isfinite(val := float(features[c])) else 0.0 for c in self.columns]
        score = 0.0
        for tr in self.trees:
            node = 0
            while (fi := tr.f[node]) >= 0:
                node = tr.lc[node] if x[fi] <= tr.t[node] else tr.rc[node]
            score += tr.v[node]
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, score))))


def _mst_edges(boxes: np.ndarray) -> list[tuple[int, int, float, float, float]]:
    n = len(boxes)
    if n < 2:
        return []
    dx = np.maximum(
        0.0,
        np.maximum(boxes[:, None, 0], boxes[None, :, 0])
        - np.minimum(boxes[:, None, 2], boxes[None, :, 2]),
    )
    dy = np.maximum(
        0.0,
        np.maximum(boxes[:, None, 1], boxes[None, :, 1])
        - np.minimum(boxes[:, None, 3], boxes[None, :, 3]),
    )
    d = np.hypot(dx, dy)
    cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
    w = np.where(d == 0.0, 1e-4 * np.hypot(cx[:, None] - cx[None, :], cy[:, None] - cy[None, :]), d)
    seen = [False] * n
    seen[0] = True
    edges: list[tuple[int, int, float, float, float]] = []
    for _ in range(n - 1):
        _, u, v = min(
            (float(w[u, v]), u, v) for u in range(n) if seen[u] for v in range(n) if not seen[v]
        )
        seen[v] = True
        edges.append((u, v, float(dx[u, v]), float(dy[u, v]), float(d[u, v])))
    return edges


def _bg_fg_rgb(rgb: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = rgb.shape[:2]
    x0, y0 = (
        max(0, min(w - 1, math.floor(float(box[0])))),
        max(0, min(h - 1, math.floor(float(box[1])))),
    )
    x1, y1 = (
        max(x0 + 1, min(w, math.ceil(float(box[2])))),
        max(y0 + 1, min(h, math.ceil(float(box[3])))),
    )
    patch = rgb[y0:y1, x0:x1].astype(np.float32)
    ring = rgb[max(0, y0 - 2) : min(h, y1 + 2), max(0, x0 - 2) : min(w, x1 + 2)].astype(np.float32)
    rh, rw = ring.shape[:2]
    rmask = np.ones((rh, rw), dtype=bool)
    if rh > 4 and rw > 4:
        rmask[2 : rh - 2, 2 : rw - 2] = False
    bg = np.median(ring[rmask] if np.any(rmask) else patch.reshape(-1, 3), axis=0)
    flat = patch.reshape(-1, 3)
    cdist = np.linalg.norm(flat - bg[None, :], axis=1)
    if cdist.size == 0:
        return bg, bg
    fg_m = cdist >= max(30.0, float(np.percentile(cdist, 80)))
    return bg, np.median(flat[fg_m], axis=0) if np.any(fg_m) else flat[int(np.argmax(cdist))]


def _span(
    a0: float, a1: float, b0: float, b1: float, lo_min: float, pad: float
) -> tuple[float, float]:
    lo, hi = min(a1, b1), max(a0, b0)
    if hi - lo < lo_min:
        mid = 0.5 * (lo + hi)
        return mid - pad, mid + pad
    return lo, hi


def _pixel_features(image_rgb: np.ndarray, wb: Box, cbs: Sequence[Box]) -> dict[str, float]:
    ih, iw = image_rgb.shape[:2]
    all_b = (wb, *cbs)
    ux0, uy0 = min(b[0] for b in all_b), min(b[1] for b in all_b)
    ux1, uy1 = max(b[2] for b in all_b), max(b[3] for b in all_b)
    pad = max(48.0, 0.25 * max(ux1 - ux0, uy1 - uy0))
    cx0, cy0 = max(0, math.floor(ux0 - pad)), max(0, math.floor(uy0 - pad))
    sub = image_rgb[cy0 : min(ih, math.ceil(uy1 + pad)), cx0 : min(iw, math.ceil(ux1 + pad))]
    ch, cw = sub.shape[:2]
    if ch == 0 or cw == 0:
        return {
            "gap_line_dark_max": 0.0,
            "gap_line_edge_max": 0.0,
            "gap_color_std_med": 0.0,
            "bg_rgb_dist_max": 0.0,
            "fg_rgb_dist_max": 0.0,
            "fg_rgb_dist_med": 0.0,
            "nonchild_edge_density": 0.0,
        }
    sc = min(
        1280.0 / max(1, max(cw, ch)),
        384.0 / max(1, min(cw, ch)) if min(cw, ch) < 384 else 1.0,
    )
    if abs(sc - 1.0) > 0.01:
        nw, nh = max(1, round(cw * sc)), max(1, round(ch * sc))
        rgb = np.asarray(
            Image.fromarray(sub, "RGB").resize((nw, nh), Image.Resampling.LANCZOS), np.uint8
        )
        sx, sy = nw / float(cw), nh / float(ch)
    else:
        nw, nh, rgb = cw, ch, sub
        sx = sy = 1.0

    def _loc(b: Box) -> list[float]:
        return [
            round(max(0.0, min(float(nw), (b[0] - cx0) * sx)), 2),
            round(max(0.0, min(float(nh), (b[1] - cy0) * sy)), 2),
            round(max(0.0, min(float(nw), (b[2] - cx0) * sx)), 2),
            round(max(0.0, min(float(nh), (b[3] - cy0) * sy)), 2),
        ]

    wbox = np.asarray(_loc(wb), np.float64)
    cboxes = np.asarray([_loc(b) for b in cbs], np.float64)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag, agx, agy = np.hypot(gx, gy) / 1020.0, np.abs(gx) / 1020.0, np.abs(gy) / 1020.0

    ch_rgb = [_bg_fg_rgb(rgb, b) for b in cboxes]
    dark_l, edge_l, cstd_l, bg_d, fg_d = [], [], [], [], []
    for u, v, dx, dy, _ in _mst_edges(cboxes):
        a, b = cboxes[u], cboxes[v]
        bg_d.append(float(np.linalg.norm(ch_rgb[u][0] - ch_rgb[v][0])) / 441.67)
        fg_d.append(float(np.linalg.norm(ch_rgb[u][1] - ch_rgb[v][1])) / 441.67)
        if dy >= dx:
            y0, y1 = _span(a[1], a[3], b[1], b[3], 3.0, 2.0)
            x0, x1 = max(a[0], b[0]), min(a[2], b[2])
            if x1 - x0 < 6.0:
                ca, cb = 0.5 * (a[0] + a[2]), 0.5 * (b[0] + b[2])
                x0, x1 = min(ca, cb) - 4.0, max(ca, cb) + 4.0
            axis_r, dgrad = 1, agy
        else:
            x0, x1 = _span(a[0], a[2], b[0], b[2], 3.0, 2.0)
            y0, y1 = max(a[1], b[1]), min(a[3], b[3])
            if y1 - y0 < 6.0:
                ca, cb = 0.5 * (a[1] + a[3]), 0.5 * (b[1] + b[3])
                y0, y1 = min(ca, cb) - 4.0, max(ca, cb) + 4.0
            axis_r, dgrad = 0, agx
        sx0, sy0 = max(0, min(nw - 1, math.floor(x0))), max(0, min(nh - 1, math.floor(y0)))
        sx1, sy1 = max(sx0 + 1, min(nw, math.ceil(x1))), max(sy0 + 1, min(nh, math.ceil(y1)))
        sg = gray[sy0:sy1, sx0:sx1].astype(np.float32) / 255.0
        srgb = rgb[sy0:sy1, sx0:sx1].astype(np.float32) / 255.0
        dark_l.append(float(np.max((1.0 - sg).mean(axis=axis_r))))
        edge_l.append(float(np.max(dgrad[sy0:sy1, sx0:sx1].mean(axis=axis_r))))
        cstd_l.append(float(srgb.reshape(-1, 3).std(axis=0).mean()))

    wx0, wy0 = max(0, min(nw - 1, math.floor(wbox[0]))), max(0, min(nh - 1, math.floor(wbox[1])))
    wx1, wy1 = max(wx0 + 1, min(nw, math.ceil(wbox[2]))), max(wy0 + 1, min(nh, math.ceil(wbox[3])))
    nc = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
    for b in cboxes:
        bx0 = max(0, min(wx1 - wx0, math.floor(b[0]) - wx0))
        by0 = max(0, min(wy1 - wy0, math.floor(b[1]) - wy0))
        bx1 = max(0, min(wx1 - wx0, math.ceil(b[2]) - wx0))
        by1 = max(0, min(wy1 - wy0, math.ceil(b[3]) - wy0))
        nc[by0:by1, bx0:bx1] = False
    return {
        "gap_line_dark_max": max(dark_l, default=0.0),
        "gap_line_edge_max": max(edge_l, default=0.0),
        "gap_color_std_med": float(np.median(cstd_l)) if cstd_l else 0.0,
        "bg_rgb_dist_max": max(bg_d, default=0.0),
        "fg_rgb_dist_max": max(fg_d, default=0.0),
        "fg_rgb_dist_med": float(np.median(fg_d)) if fg_d else 0.0,
        "nonchild_edge_density": float(gmag[wy0:wy1, wx0:wx1][nc].mean()) if np.any(nc) else 0.0,
    }


def _extract_features(
    image_rgb: np.ndarray,
    wrapper: LayoutDetection,
    check_logit: float,
    children: Sequence[LayoutDetection],
    area_fn: Any,
    iou_fn: Any,
) -> dict[str, float]:
    oh, ow = float(max(1, image_rgb.shape[0])), float(max(1, image_rgb.shape[1]))
    cs = [float(c.score) for c in children]
    c_med, c_max = float(np.median(cs)), max(cs)
    wb, cbs = wrapper.bbox, [c.bbox for c in children]
    cboxes = np.asarray(cbs, dtype=np.float64)
    ww, wh = max(1.0, wb[2] - wb[0]), max(1.0, wb[3] - wb[1])
    cw = np.maximum(1.0, cboxes[:, 2] - cboxes[:, 0])
    ch = np.maximum(1.0, cboxes[:, 3] - cboxes[:, 1])
    thick_med = float(np.median(np.minimum(cw, ch)))
    log_asp = np.log(cw / ch)
    gaps = np.asarray([e[4] for e in _mst_edges(cboxes)], dtype=np.float64) / max(2.0, thick_med)
    return {
        "score": float(wrapper.score),
        "child_score_min": min(cs),
        "child_score_med": c_med,
        "child_score_max": c_max,
        "score_gap_med": c_med - float(wrapper.score),
        "score_gap_max": c_max - float(wrapper.score),
        "check_logit": check_logit,
        "n_children": float(len(children)),
        "max_child_iou": float(max(iou_fn(wb, cb) for cb in cbs)),
        "area_ratio_sum_children": float(area_fn(wb) / max(sum(area_fn(cb) for cb in cbs), 1e-9)),
        "w_log_aspect": math.log(ww / wh),
        "w_rel_area": (ww * wh) / (ow * oh),
        "ch_thick_med_rel": thick_med / min(ww, wh),
        "ch_log_aspect_med": float(np.median(log_asp)),
        "ch_log_aspect_std": float(np.std(log_asp)),
        "align_left_err": float(np.std(cboxes[:, 0]) / ww),
        "align_cx_err": float(np.std(0.5 * (cboxes[:, 0] + cboxes[:, 2])) / ww),
        "mst_med_gap_norm": float(np.median(gaps)) if gaps.size else 0.0,
        "mst_max_gap_norm": float(np.max(gaps)) if gaps.size else 0.0,
        **_pixel_features(image_rgb, wb, cbs),
    }


def _uf_find(parent: list[int], k: int) -> int:
    while parent[k] != k:
        parent[k] = parent[parent[k]]
        k = parent[k]
    return k


def suppress_bridge_wrappers(
    image_rgb: np.ndarray,
    detections: list[LayoutDetection],
    *,
    model: BridgeGateModel | None = None,
    tau: float | None = None,
) -> list[LayoutDetection]:
    """Drop spurious coarse multi-block text wrappers before `merge_text_blocks()`."""
    from koharu.pipeline.detection import (
        SAME_TEXT_MIN_CONTAINMENT,
        _area,
        _assign_text_bubbles,
        _containment,
        _inter_area,
        _iou,
        _neighbouring_lines,
    )

    text_idx = [i for i, d in enumerate(detections) if d.label == "text"]
    if len(text_idx) < 3 or image_rgb.size == 0:
        return detections
    if all(detections[i].check_logit is None for i in text_idx):
        return detections

    t_boxes = [detections[i].bbox for i in text_idx]
    t_areas = [_area(b) for b in t_boxes]
    containers = _assign_text_bubbles(detections, text_idx)
    drop: set[int] = set()
    gate, eff_tau = model, tau

    for pi, det_i in enumerate(text_idx):
        chk = detections[det_i].check_logit
        if chk is None:
            continue
        bi, ai = t_boxes[pi], t_areas[pi]
        cands = [
            pj
            for pj in range(len(text_idx))
            if pj != pi
            and _containment(bi, t_boxes[pj]) >= SAME_TEXT_MIN_CONTAINMENT
            and _iou(bi, t_boxes[pj]) < LETTERING_NMS_IOU
            and ai > t_areas[pj] * 1.15
        ]
        disj: list[int] = []
        for cp in sorted(cands, key=lambda p: -detections[text_idx[p]].score):
            if all(_iou(t_boxes[cp], t_boxes[dp]) < 0.10 for dp in disj):
                disj.append(cp)
        if len(disj) < 2:
            continue

        c_boxes = [t_boxes[p] for p in disj]
        c_bubs = [containers[p] for p in disj]
        parent = list(range(len(c_boxes)))
        for a in range(len(c_boxes)):
            for b in range(a + 1, len(c_boxes)):
                ca, cb = c_bubs[a], c_bubs[b]
                same_ok = (
                    ca is None
                    or cb is None
                    or ca == cb
                    or _containment(detections[ca].bbox, detections[cb].bbox) >= 0.5
                    or _containment(detections[cb].bbox, detections[ca].bbox) >= 0.5
                )
                same_t = (
                    _inter_area(c_boxes[a], c_boxes[b])
                    >= min(_area(c_boxes[a]), _area(c_boxes[b])) * SAME_TEXT_MIN_CONTAINMENT
                )
                if (same_ok and same_t) or (
                    ca == cb and _neighbouring_lines(c_boxes[a], c_boxes[b])
                ):
                    parent[_uf_find(parent, b)] = _uf_find(parent, a)
        if len({_uf_find(parent, k) for k in range(len(c_boxes))}) < 2:
            continue

        gate = gate or BridgeGateModel.load_default()
        eff_tau = gate.tau_drop if eff_tau is None else eff_tau
        feats = _extract_features(
            image_rgb,
            detections[det_i],
            chk,
            [detections[text_idx[p]] for p in disj],
            _area,
            _iou,
        )
        if gate.predict_proba(feats) < eff_tau:
            drop.add(det_i)

    return [d for idx, d in enumerate(detections) if idx not in drop] if drop else detections

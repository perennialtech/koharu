"""Lightweight typography measurement directly on `koharu-layout-3` lettering masks.

Measures writing direction, clockwise tilt, line breadth (em size), ink/paper
color, and neural outline color/width.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from koharu.models.layout3 import LayoutMask

MIN_TILT_GAIN_OVER_UPRIGHT = 1.035
MIN_TILT_GAIN_OVER_MEAN = 1.15
UPRIGHT = 3.0


@dataclass(frozen=True, slots=True)
class Outline:
    color: tuple[int, int, int]
    width: float


@dataclass(frozen=True, slots=True)
class MeasuredTypography:
    vertical: bool
    tilt: float
    size: float
    ink: tuple[int, int, int] | None
    paper: tuple[int, int, int] | None
    outline: Outline | None


@dataclass(slots=True)
class _Line:
    start: int
    breadth: int
    length: float
    ink: int


def _axis_energy(vals: np.ndarray, bin_size: float) -> float:
    lo, hi = float(vals.min()), float(vals.max())
    n_bins = int(math.floor((hi - lo) / bin_size)) + 2
    f = (vals - lo) / bin_size
    i = np.minimum(np.floor(f).astype(np.intp), n_bins - 2)
    t = np.clip(f - i, 0.0, 1.0).astype(np.float64)
    hist = np.bincount(i, weights=1.0 - t, minlength=n_bins) + np.bincount(
        i + 1, weights=t, minlength=n_bins
    )
    return float(np.dot(hist, hist))


def measure_typography(
    mask: LayoutMask,
    page_rgb: np.ndarray,
    strokes: LayoutMask | None = None,
    neural_outline: LayoutMask | None = None,
) -> MeasuredTypography | None:
    """Measure typography directly on `koharu-layout-3` stroke and outline masks."""
    page_h, page_w = page_rgb.shape[:2]
    if mask.width == 0 or mask.height == 0 or page_w == 0 or page_h == 0:
        return None
    primary = (
        strokes if (strokes is not None and strokes.width > 0 and strokes.height > 0) else mask
    )
    left = min(primary.x, max(0, page_w - 1))
    top = min(primary.y, max(0, page_h - 1))
    right = min(primary.x + primary.width, page_w)
    bottom = min(primary.y + primary.height, page_h)
    if right <= left or bottom <= top:
        return None
    width, height = right - left, bottom - top
    crop = page_rgb[top:bottom, left:right]

    mask_ink = _extract_mask_window(primary, left, top, width, height)
    raw_fg = int(np.count_nonzero(mask_ink))
    if raw_fg == 0:
        return None
    is_solid_box = strokes is None and raw_fg == width * height
    ink = _solid_box_ink(crop, page_rgb, left, top, right, bottom) if is_solid_box else mask_ink

    ys, xs = np.nonzero(ink)
    ink_count = int(ys.size)
    if ink_count == 0:
        return None
    pts_x, pts_y = xs.astype(np.float32), ys.astype(np.float32)
    if ink_count > 4096:
        idx = (np.arange(4096, dtype=np.int64) * ink_count) // 4096
        pts_x, pts_y = pts_x[idx], pts_y[idx]

    bin_size = max(float(max(width, height)) / 256.0, 1.0)

    def projection_energy(deg: float) -> float:
        rad = math.radians(deg)
        s, c = math.sin(rad), math.cos(rad)
        return _axis_energy(pts_x * c + pts_y * s, bin_size) + _axis_energy(
            pts_y * c - pts_x * s, bin_size
        )

    zero_energy = projection_energy(0.0)
    coarse_degs = [float(step) for step in range(-45, 45)]
    coarse_energies = [projection_energy(d) for d in coarse_degs]
    best_i = int(np.argmax(coarse_energies))
    best_deg, best_energy = coarse_degs[best_i], coarse_energies[best_i]
    for q in range(-4, 5):
        folded = ((best_deg + q * 0.25 + 45.0) % 90.0) - 45.0
        e = projection_energy(folded)
        if e > best_energy:
            best_energy, best_deg = e, folded

    mean_energy = sum(coarse_energies) / 90.0
    angle = (
        0.0
        if (
            best_energy <= zero_energy * MIN_TILT_GAIN_OVER_UPRIGHT
            or best_energy <= mean_energy * MIN_TILT_GAIN_OVER_MEAN
        )
        else best_deg
    )

    rad = math.radians(angle)
    s, c = math.sin(rad), math.cos(rad)
    u = pts_x * c + pts_y * s
    v = pts_y * c - pts_x * s
    extent_x = float(u.max() - u.min()) + 1.0
    extent_y = float(v.max() - v.min()) + 1.0
    longer_down = height > width if abs(extent_x - extent_y) < 1.0 else extent_y > extent_x
    upright = 0.0 if abs(angle) < UPRIGHT else angle
    down = 2.0 * extent_y >= extent_x and _separated_lines(ink, upright, True)
    across = 2.0 * extent_x >= extent_y and _separated_lines(ink, upright, False)
    vertical = longer_down if down == across else down

    solid = float(ink_count) > 0.8 * extent_x * extent_y
    length = extent_y if vertical else extent_x
    stroke_w = _find_stroke_width(ink, 0.15)
    resolution = math.degrees(
        math.atan((stroke_w if stroke_w is not None else 1.0) / max(length, 1e-6))
    )
    tilt = 0.0 if (abs(angle) < UPRIGHT or (not solid and abs(angle) < resolution)) else angle
    size = _breadth(ink, vertical, tilt)

    combined = None if is_solid_box else mask
    paper_color = _sample_paper(crop, ink, combined, page_rgb, left, top, right, bottom)
    ink_color = _sample_ink(crop, ink, paper_color)
    measured_outline = (
        _measure_neural_outline(page_rgb, ink, left, top, neural_outline, ink_color, paper_color)
        if neural_outline is not None
        else None
    )
    return MeasuredTypography(
        vertical=vertical,
        tilt=tilt,
        size=size,
        ink=ink_color,
        paper=paper_color,
        outline=measured_outline,
    )


def _extract_mask_window(
    mask: LayoutMask, left: int, top: int, width: int, height: int
) -> np.ndarray:
    out = np.zeros((height, width), dtype=np.uint8)
    ov = mask.overlap(left, top, width, height)
    if ov is not None:
        dy, dx, sy, sx = ov
        out[dy, dx] = np.where(mask.pixels[sy, sx] != 0, 255, 0).astype(np.uint8)
    return out


def _solid_box_ink(
    crop: np.ndarray, page_rgb: np.ndarray, left: int, top: int, right: int, bottom: int
) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    otsu_thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = int(otsu_thr) + 1

    page_h, page_w = page_rgb.shape[:2]
    x0, y0 = max(0, left - 2), max(0, top - 2)
    x1, y1 = min(page_w, right + 2), min(page_h, bottom + 2)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    border_rgb = page_rgb[y0:y1, x0:x1][(xx < left) | (xx >= right) | (yy < top) | (yy >= bottom)]
    if border_rgb.shape[0] == 0:
        dark_is_ink = int(np.count_nonzero(gray < threshold)) <= gray.size // 2
    else:
        border_gray = cv2.cvtColor(border_rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2GRAY).ravel()
        dark_is_ink = float(np.median(border_gray)) >= threshold
    ink = ((gray < threshold) if dark_is_ink else (gray >= threshold)).astype(np.uint8) * 255
    return ink if np.any(ink) else np.full(gray.shape, 255, dtype=np.uint8)


def _color_median(colors: np.ndarray) -> tuple[int, int, int]:
    m = np.median(colors, axis=0).astype(int)
    return (int(m[0]), int(m[1]), int(m[2]))


def _sample_paper(
    crop: np.ndarray,
    ink: np.ndarray,
    combined: LayoutMask | None,
    page_rgb: np.ndarray,
    left: int,
    top: int,
    right: int,
    bottom: int,
) -> tuple[int, int, int] | None:
    height, width = ink.shape
    exclude_ink = (
        cv2.dilate(ink, np.ones((5, 5), dtype=np.uint8)) != 0
        if int(np.count_nonzero(ink)) <= 128
        else (ink != 0)
    )
    if combined is not None:
        valid = (~(_extract_mask_window(combined, left, top, width, height) != 0)) & (~exclude_ink)
    else:
        valid = ~exclude_ink

    pixels = crop[valid]
    if pixels.shape[0] > 0:
        return _dominant_bin_color(pixels)

    page_h, page_w = page_rgb.shape[:2]
    if combined is not None:
        b_left, b_top = min(combined.x, page_w), min(combined.y, page_h)
        b_right = min(combined.x + combined.width, page_w)
        b_bottom = min(combined.y + combined.height, page_h)
    else:
        b_left, b_top, b_right, b_bottom = left, top, right, bottom

    x0, y0 = max(0, b_left - 3), max(0, b_top - 3)
    x1, y1 = min(page_w, b_right + 3), min(page_h, b_bottom + 3)
    if x1 <= x0 or y1 <= y0:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    ring = (xx + 2 < b_left) | (xx >= b_right + 2) | (yy + 2 < b_top) | (yy >= b_bottom + 2)
    if combined is not None:
        ring &= _extract_mask_window(combined, x0, y0, x1 - x0, y1 - y0) == 0
    samples = page_rgb[y0:y1, x0:x1][ring]
    return _color_median(samples) if samples.shape[0] > 0 else None


def _dominant_bin_color(
    pixels: np.ndarray, paper: tuple[int, int, int] | None = None
) -> tuple[int, int, int]:
    b = (pixels >> 4).astype(np.int32)
    keys = (b[:, 0] << 8) | (b[:, 1] << 4) | b[:, 2]
    counts = np.bincount(keys, minlength=4096)
    nz = np.flatnonzero(counts)
    cnts = counts[nz]
    means = np.column_stack(
        [
            np.bincount(keys, weights=pixels[:, c], minlength=4096)[nz].astype(np.int64) // cnts
            for c in range(3)
        ]
    )
    if paper is not None:
        contrast = np.max(np.abs(means - np.array(paper, dtype=np.int64)), axis=1)
        best = int(np.lexsort((nz, contrast, cnts))[-1])
    else:
        best = int(np.lexsort((nz, cnts))[-1])
    return (int(means[best, 0]), int(means[best, 1]), int(means[best, 2]))


def _sample_ink(
    crop: np.ndarray, ink: np.ndarray, paper: tuple[int, int, int] | None
) -> tuple[int, int, int] | None:
    fg = crop[ink != 0]
    if fg.shape[0] == 0:
        return None
    if paper is None:
        return _dominant_bin_color(fg)
    diff = np.max(np.abs(fg.astype(np.int16) - np.array(paper, dtype=np.int16)), axis=1)
    kept = fg[diff * 4 >= int(diff.max()) * 3]
    return _dominant_bin_color(kept, paper=paper) if kept.shape[0] > 0 else None


def _measure_neural_outline(
    page_rgb: np.ndarray,
    strokes: np.ndarray,
    left: int,
    top: int,
    outline: LayoutMask,
    ink_color: tuple[int, int, int] | None,
    paper_color: tuple[int, int, int] | None,
) -> Outline | None:
    if not outline.is_valid:
        return None
    page_h, page_w = page_rgb.shape[:2]
    ox1, oy1 = min(outline.x + outline.width, page_w), min(outline.y + outline.height, page_h)
    if ox1 <= outline.x or oy1 <= outline.y:
        return None
    colors = page_rgb[outline.y : oy1, outline.x : ox1][
        outline.pixels[: oy1 - outline.y, : ox1 - outline.x] != 0
    ]
    if colors.shape[0] < 16:
        return None
    color = _color_median(colors)
    if ink_color is not None and max(abs(color[c] - ink_color[c]) for c in range(3)) <= 48:
        return None
    if paper_color is not None and max(abs(color[c] - paper_color[c]) for c in range(3)) <= 32:
        return None

    sh, sw = strokes.shape
    x0, y0 = min(left, outline.x), min(top, outline.y)
    x1, y1 = max(left + sw, outline.x + outline.width), max(top + sh, outline.y + outline.height)
    stroke_canvas = np.ones((y1 - y0, x1 - x0), dtype=np.uint8)
    stroke_canvas[top - y0 : top - y0 + sh, left - x0 : left - x0 + sw] = (strokes == 0).astype(
        np.uint8
    )
    dist = cv2.distanceTransform(stroke_canvas, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    ol_bool = outline.pixels != 0
    padded = np.pad(ol_bool, 1, mode="constant", constant_values=False)
    touches_outside = ol_bool & (
        (~padded[:-2, 1:-1]) | (~padded[2:, 1:-1]) | (~padded[1:-1, :-2]) | (~padded[1:-1, 2:])
    )
    ly, lx = np.nonzero(touches_outside)
    if ly.size == 0:
        return None
    valid = dist[outline.y + ly - y0, outline.x + lx - x0]
    valid = valid[valid >= 1.0]
    if valid.size < 8:
        return None
    valid.sort()
    return Outline(color=color, width=max(1.0, float(round(float(valid[valid.size // 2])))))


def _median_line(lines: list[_Line]) -> _Line | None:
    if not lines:
        return None
    ordered = sorted(lines, key=lambda ln: (ln.breadth, ln.ink))
    total = sum(ln.ink for ln in lines)
    seen = 0
    for ln in ordered:
        seen += ln.ink
        if 2 * seen >= total:
            return ln
    return ordered[-1]


def _breadth(ink: np.ndarray, vertical: bool, tilt: float) -> float:
    ls = _lines(ink, vertical, tilt)
    mid = _median_line(ls)
    assert mid is not None
    med_broad = _median_line([ln for ln in ls if ln.breadth >= mid.breadth])
    assert med_broad is not None
    return float(med_broad.breadth)


def _lines(ink: np.ndarray, vertical: bool, tilt: float) -> list[_Line]:
    rad = math.radians(tilt)
    s, c = math.sin(rad), math.cos(rad)
    ys, xs = np.nonzero(ink)
    fx, fy = xs.astype(np.float32), ys.astype(np.float32)
    u, v = fx * c + fy * s, fy * c - fx * s
    across, along = (u, v) if vertical else (v, u)
    bins = (across - float(across.min())).astype(np.intp)
    prof_len = int(bins.max()) + 1
    profile = np.bincount(bins, minlength=prof_len).astype(np.int64)
    peak = int(profile.max()) if prof_len > 0 else 0

    def runs(gap: int) -> list[_Line]:
        edges = np.diff(np.concatenate(([False], profile > gap, [False])).astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        return [
            _Line(int(a), int(b - a), 0.0, int(profile[a:b].sum()))
            for a, b in zip(starts, ends, strict=True)
        ]

    def measure_lengths(ls: list[_Line]) -> None:
        line_of = np.full(prof_len, -1, dtype=np.int32)
        for idx, ln in enumerate(ls):
            line_of[ln.start : ln.start + ln.breadth] = idx
        assigned = line_of[bins]
        for idx, ln in enumerate(ls):
            vals = along[assigned == idx]
            if vals.size > 0:
                ln.length = float(vals.max() - vals.min()) + 1.0

    def merge_connected(ls: list[_Line], max_valley: int | None, gap: int) -> list[_Line]:
        def bridgeable(left: _Line, right: _Line) -> bool:
            valley = profile[left.start + left.breadth : right.start]
            return (max_valley is None or valley.size <= max_valley) and bool(
                np.all(2 * valley > gap)
            )

        if not any(bridgeable(ls[i], ls[i + 1]) for i in range(len(ls) - 1)):
            return ls

        num_labels, labels = cv2.connectedComponents((ink != 0).astype(np.uint8), connectivity=8)
        pt_labels = labels[ys, xs]
        pt_rows = np.rint(along).astype(np.int32)
        first_bin = np.full(num_labels, prof_len + 1, dtype=np.int32)
        last_bin = np.zeros(num_labels, dtype=np.int32)
        np.minimum.at(first_bin, pt_labels, bins)
        np.maximum.at(last_bin, pt_labels, bins)

        merges: list[bool] = []
        for i in range(len(ls) - 1):
            left, right = ls[i], ls[i + 1]
            if not bridgeable(left, right):
                merges.append(False)
                continue
            left_end = left.start + left.breadth

            def side_shared(ln: _Line, _le: int = left_end, _rs: int = right.start) -> bool:
                in_ln = (bins >= ln.start) & (bins < ln.start + ln.breadth)
                lbls = pt_labels[in_ln]
                crosses = (first_bin[lbls] < _le) & (last_bin[lbls] >= _rs)
                if 2 * int(np.count_nonzero(crosses)) < ln.ink:
                    return False
                if max_valley is not None:
                    return True
                rows = pt_rows[in_ln]
                if rows.size == 0:
                    return False
                line_span = max(1, int(rows.max()) - int(rows.min()) + 1)
                return 2 * int(np.unique(rows[crosses]).size) >= line_span

            merges.append(
                (side_shared(left) or side_shared(right))
                if max_valley is not None
                else (side_shared(left) and side_shared(right))
            )

        merged: list[_Line] = []
        for idx, ln in enumerate(ls):
            if idx > 0 and merges[idx - 1]:
                prev = merged[-1]
                prev.ink += ln.ink + int(profile[prev.start + prev.breadth : ln.start].sum())
                prev.breadth = ln.start + ln.breadth - prev.start
            else:
                merged.append(ln)
        return merged

    gap = peak // 8
    ls = runs(gap)
    if any(2 * ln.breadth > prof_len for ln in ls):
        stronger = peak // 4
        tighter = merge_connected(runs(stronger), None, stronger)
        measure_lengths(tighter)
        med = _median_line(tighter)
        if med is not None:
            b = med.breadth
            if (
                sum(
                    1
                    for ln in tighter
                    if 2 * ln.breadth > b and ln.breadth < 2 * b and ln.length >= 3.0 * b
                )
                >= 3
            ):
                ls, gap = tighter, stronger

    ls = merge_connected(ls, 4, gap)
    if ls:
        first, last = ls[0], ls[-1]
        start = first.start
        while start > 0 and 2 * int(profile[start - 1]) > gap:
            start -= 1
        first.ink += int(profile[start : first.start].sum())
        first.breadth += first.start - start
        first.start = start

        end = last.start + last.breadth
        while end < prof_len and 2 * int(profile[end]) > gap:
            last.ink += int(profile[end])
            last.breadth += 1
            end += 1

    measure_lengths(ls)
    return ls


def _separated_lines(ink: np.ndarray, tilt: float, vertical: bool) -> bool:
    def broad(ls: list[_Line]) -> list[_Line]:
        mid = _median_line(ls)
        return [ln for ln in ls if 2 * ln.breadth > mid.breadth] if mid is not None else ls

    along = broad(_lines(ink, vertical, tilt))
    across = broad(_lines(ink, not vertical, tilt))
    line = _median_line(along)
    if line is None:
        return False

    def median_gap(ls: list[_Line]) -> float:
        gaps = [float(ls[i + 1].start - ls[i].start - ls[i].breadth) for i in range(len(ls) - 1)]
        return float(np.median(gaps)) if gaps else 0.0

    line_gap, glyph_gap = median_gap(along), median_gap(across)
    glyphs = 2.5 if len(along) >= 3 else 3.0
    return (
        line.length >= glyphs * float(line.breadth)
        and line_gap > glyph_gap
        and line_gap >= 1.5 * glyph_gap
    )


def _multi_line_breadth(ink: np.ndarray, vertical: bool) -> float | None:
    ls = _lines(ink, vertical, 0.0)
    mid = _median_line(ls)
    if mid is None:
        return None
    broad = [ln for ln in ls if 2 * ln.breadth > mid.breadth]
    if len(broad) < 2:
        return None
    line = _median_line(broad)
    if line is None or line.length < 2.5 * float(line.breadth):
        return None
    med_broad = _median_line([ln for ln in broad if ln.breadth >= line.breadth])
    return float((med_broad or line).breadth)


def measure_mask_lines(
    mask: LayoutMask,
    bbox: tuple[float, float, float, float],
    strokes: LayoutMask | None = None,
) -> tuple[bool | None, float, float]:
    """Estimate `(vertical, line_height, column_width)` from a sparse mask or bbox.

    `vertical` is `True` for vertical columns, `False` for horizontal lines, or `None`
    when the mask has no multi-line separation and the bbox is near-square.
    """
    w = max(0.0, bbox[2] - bbox[0])
    h = max(0.0, bbox[3] - bbox[1])
    src = strokes if (strokes is not None and strokes.is_valid and np.any(strokes.pixels)) else mask
    if src.is_valid:
        fg = int(np.count_nonzero(src.pixels))
        if fg > 0 and not (strokes is None and fg == src.width * src.height):
            sep_v = 2.0 * h >= w and _separated_lines(src.pixels, 0.0, True)
            sep_h = _separated_lines(src.pixels, 0.0, False)
            if sep_v != sep_h:
                if sep_v:
                    return True, h, _breadth(src.pixels, True, 0.0)
                return False, _breadth(src.pixels, False, 0.0), w
            if h >= w * 1.35:
                return True, h, _multi_line_breadth(src.pixels, True) or w
            if w >= h * 1.35:
                return False, _multi_line_breadth(src.pixels, False) or h, w
            return None, h, w
    if h >= w * 1.35:
        return True, h, w
    if w >= h * 1.35:
        return False, h, w
    return None, h, w


def _find_stroke_width(ink: np.ndarray, threshold: float) -> float | None:
    fg = np.pad((ink != 0).astype(np.uint8), 1, mode="constant", constant_values=0)
    dist = np.minimum(np.rint(cv2.distanceTransform(fg, cv2.DIST_C, 3)), 255).astype(np.int32)
    hist = np.bincount(dist.ravel(), minlength=256)
    boundary = int(hist[1])
    if boundary < 2:
        return None
    deep = np.flatnonzero(hist[1:] > threshold * float(boundary))
    if deep.size == 0:
        return None
    deepest = int(deep[-1]) + 1
    last = int(hist[deepest]) + (int(hist[deepest + 1]) if deepest + 1 < 256 else 0)
    distance_width = 2.0 * (float(deepest - 1) + float(last) / float(boundary))
    return (float(hist[1:].sum()) / float(boundary // 2) + distance_width) * 0.5

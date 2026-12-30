"""Detection postprocessing: bubble refiner, NMS, merging, layout order, and typography."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from koharu.models.bubbles import ComicTextBubbleDetection, ComicTextBubbleLabel
from koharu.models.layout3 import LayoutDetection, LayoutDetections, LayoutMask
from koharu.models.panels import MangaPanelDetection
from koharu.models.typography import measure_typography

COLOR_SNAP_DARK = 88
COLOR_SNAP_LIGHT = 191
DUPLICATE_IOU = 0.5
DIALOGUE_MASK_CONTAINMENT_THRESHOLD = 0.9
MERGE_CONTAINER_CONTAINMENT_THRESHOLD = 0.6
TEXT_BLOCK_GAP = 0.6
PARAGRAPH_STACK_GAP = 1.5
SAME_LINE_GAP = 1.0
SAME_LINE_MIN_SHARED = 0.6
SAME_LINE_MAX_HEIGHT_RATIO = 1.6
NEIGHBOURING_LINE_MIN_SHARED = 0.5
SAME_TEXT_MIN_CONTAINMENT = 0.5
SPLIT_BUBBLE_MIN_SHARE = 0.2
WRAPPER_SCORE_DOMINANCE_MARGIN = 0.12
WRAPPER_UNCOVERED_INK_RATIO = 0.15
WRAPPER_UNCOVERED_INK_MIN_PX = 64
BUBBLE_RIM_MIN_CONTAINMENT = 0.25

CLASSICAL_BUBBLE_PAPER_TOL = 24.0
CLASSICAL_BUBBLE_MAX_Q75 = 18.0
CLASSICAL_BUBBLE_MAX_BORDER_TOUCH = 0.65
CLASSICAL_BUBBLE_MIN_GROWN_ELLIPSE_SHARE = 0.25
CLASSICAL_BUBBLE_CORE_RADIUS_SQ = 0.36

Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class InferredTypography:
    size: float
    color: tuple[int, int, int]
    paper_color: tuple[int, int, int]
    stroke_color: tuple[int, int, int] | None
    stroke_width: float | None
    angle_degrees: float
    writing_mode: str  # "horizontal" | "vertical"


@dataclass(frozen=True, slots=True)
class LayoutItem:
    index: int
    bubble: int | None


@dataclass(slots=True)
class ProcessedDetectionPage:
    detections: list[LayoutDetection]
    layout: list[LayoutItem]
    inferred: list[InferredTypography | None]
    page_text_mask: np.ndarray  # (H, W) uint8


def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter_area(a: Box, b: Box) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _iou(a: Box, b: Box) -> float:
    inter = _inter_area(a, b)
    union = _area(a) + _area(b) - inter
    return 0.0 if union <= 0.0 else inter / union


def _containment(container: Box, value: Box) -> float:
    va = _area(value)
    return 0.0 if va <= 0.0 else _inter_area(container, value) / va


def _stamp_mask(target: np.ndarray, mask: LayoutMask, ox: int = 0, oy: int = 0) -> None:
    th, tw = target.shape[:2]
    ov = mask.overlap(ox, oy, tw, th)
    if ov is not None:
        dy, dx, sy, sx = ov
        target[dy, dx][mask.pixels[sy, sx] != 0] = 255


def _convex_hull_mask(x: int, y: int, bw: int, bh: int, pixels: np.ndarray) -> LayoutMask:
    ys, xs = np.nonzero(pixels)
    if ys.size >= 3:
        hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32), clockwise=False)
        if hull.shape[0] >= 3:
            filled = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillConvexPoly(filled, hull.reshape(-1, 2), 255)
            return LayoutMask(x, y, bw, bh, filled)
    return LayoutMask(x, y, bw, bh, pixels.copy())


def classical_bubble_contour(
    image_rgb: np.ndarray, bbox: Box, detections: Sequence[LayoutDetection]
) -> LayoutMask:
    """Deterministic interior flood-fill + convex-hull bubble refiner inside an ogkalu box."""
    img_h, img_w = image_rgb.shape[:2]
    x0, y0 = min(img_w, max(0, math.floor(bbox[0]))), min(img_h, max(0, math.floor(bbox[1])))
    x1, y1 = min(img_w, max(0, math.ceil(bbox[2]))), min(img_h, max(0, math.ceil(bbox[3])))
    bw, bh = max(0, x1 - x0), max(0, y1 - y0)
    if bw == 0 or bh == 0:
        return LayoutMask()

    rx, ry = max(bw * 0.5, 1e-6), max(bh * 0.5, 1e-6)
    yy = (np.arange(bh, dtype=np.float32) + 0.5 - ry) / ry
    xx = (np.arange(bw, dtype=np.float32) + 0.5 - rx) / rx
    r2 = xx[None, :] ** 2 + yy[:, None] ** 2
    ell = r2 <= 1.0
    ell_count = int(np.count_nonzero(ell))
    core = r2 <= CLASSICAL_BUBBLE_CORE_RADIUS_SQ
    base = np.where(ell, 255, 0).astype(np.uint8)

    text_crop = np.zeros((bh, bw), dtype=np.uint8)
    for det in detections:
        if det.label == "text":
            _stamp_mask(text_crop, det.mask, x0, y0)
    has_text = bool(np.any(text_crop))
    if has_text:
        base[text_crop != 0] = 255

    if bh < 12 or bw < 12:
        return _convex_hull_mask(x0, y0, bw, bh, base)

    ink_dil = (
        cv2.dilate(text_crop, np.ones((3, 3), dtype=np.uint8)) != 0
        if has_text
        else np.zeros((bh, bw), dtype=bool)
    )
    crop_rgb = image_rgb[y0:y1, x0:x1].astype(np.float32)
    core_pixels = crop_rgb[core & (~ink_dil)]
    if core_pixels.shape[0] < 16:
        return _convex_hull_mask(x0, y0, bw, bh, base)

    med = np.median(core_pixels, axis=0)
    q75 = float(np.percentile(np.max(np.abs(core_pixels - med), axis=1), 75.0))
    if q75 > CLASSICAL_BUBBLE_MAX_Q75:
        return _convex_hull_mask(x0, y0, bw, bh, base)

    tol = max(CLASSICAL_BUBBLE_PAPER_TOL, q75 * 2.5 + 10.0)
    near_paper = np.max(np.abs(crop_rgb - med), axis=2) <= tol
    seeds = core & near_paper
    if not np.any(seeds):
        return _convex_hull_mask(x0, y0, bw, bh, base)

    _, cc = cv2.connectedComponents((near_paper | ink_dil).astype(np.uint8), connectivity=4)
    seed_ids = np.unique(cc[seeds])
    seed_ids = seed_ids[seed_ids != 0]
    if seed_ids.size == 0:
        return _convex_hull_mask(x0, y0, bw, bh, base)
    grown = np.isin(cc, seed_ids)
    border_grown = int(
        np.count_nonzero(grown[0, :])
        + np.count_nonzero(grown[-1, :])
        + np.count_nonzero(grown[:, 0])
        + np.count_nonzero(grown[:, -1])
    )
    if (
        border_grown / (2 * (bw + bh)) > CLASSICAL_BUBBLE_MAX_BORDER_TOUCH
        or int(np.count_nonzero(grown)) < CLASSICAL_BUBBLE_MIN_GROWN_ELLIPSE_SHARE * ell_count
    ):
        return _convex_hull_mask(x0, y0, bw, bh, base)

    base[grown] = 255
    return _convex_hull_mask(x0, y0, bw, bh, base)


def combine_detections(
    image_rgb: np.ndarray,
    layout: LayoutDetections,
    panels: Sequence[MangaPanelDetection],
    comic: Sequence[ComicTextBubbleDetection],
    bubble_threshold: float,
) -> list[LayoutDetection]:
    w, h = float(layout.image_width), float(layout.image_height)
    page: Box = (0.0, 0.0, w, h)
    combined = [d for d in layout.detections if _inter_area(d.bbox, page) > 0.0]

    for panel in panels:
        b = (
            max(0.0, min(w, panel.bbox[0])),
            max(0.0, min(h, panel.bbox[1])),
            max(0.0, min(w, panel.bbox[2])),
            max(0.0, min(h, panel.bbox[3])),
        )
        if _area(b) >= 1.0:
            combined.append(LayoutDetection("panel", panel.score, b, 0, LayoutMask()))

    for bubble in comic:
        if bubble.label != ComicTextBubbleLabel.BUBBLE or bubble.score <= bubble_threshold:
            continue
        b = (
            max(0.0, min(w, bubble.bbox[0])),
            max(0.0, min(h, bubble.bbox[1])),
            max(0.0, min(w, bubble.bbox[2])),
            max(0.0, min(h, bubble.bbox[3])),
        )
        if _area(b) < 1.0:
            continue
        mask = classical_bubble_contour(image_rgb, b, combined)
        combined.append(
            LayoutDetection("bubble", bubble.score, b, int(np.count_nonzero(mask.pixels)), mask)
        )
    return combined


def non_maximum_suppression(
    detections: list[LayoutDetection], threshold: float = DUPLICATE_IOU
) -> list[LayoutDetection]:
    ordered = sorted(detections, key=lambda d: (-d.score, d.bbox[1], -d.bbox[0], d.label))
    kept: list[LayoutDetection] = []
    for det in ordered:
        if det.label != "text" and any(
            ex.label == det.label and _iou(ex.bbox, det.bbox) >= threshold for ex in kept
        ):
            continue
        kept.append(det)
    return kept


def _mask_containment(container: LayoutMask, inner: LayoutMask, inner_box: Box) -> float | None:
    """Fraction of `inner`'s foreground pixels (within `inner_box`) covered by `container`."""
    if not inner.is_valid:
        return None
    left, top = max(math.floor(inner_box[0]), inner.x), max(math.floor(inner_box[1]), inner.y)
    right = min(math.ceil(inner_box[2]), inner.x + inner.width)
    bottom = min(math.ceil(inner_box[3]), inner.y + inner.height)
    if left >= right or top >= bottom:
        return None
    fg = int(
        np.count_nonzero(
            inner.pixels[top - inner.y : bottom - inner.y, left - inner.x : right - inner.x]
        )
    )
    if fg == 0:
        return None
    ov = container.overlap(left, top, right - left, bottom - top)
    if ov is None:
        return 0.0
    dy, dx, cy, cx = ov
    t_sub = inner.pixels[
        top - inner.y + dy.start : top - inner.y + dy.stop,
        left - inner.x + dx.start : left - inner.x + dx.stop,
    ]
    return int(np.count_nonzero((t_sub != 0) & (container.pixels[cy, cx] != 0))) / fg


def _has_fg(mask: LayoutMask) -> bool:
    return mask.is_valid and bool(np.any(mask.pixels))


def _union_masks(masks: Sequence[LayoutMask]) -> LayoutMask | None:
    valid = [m for m in masks if m.is_valid]
    if not valid:
        return None
    x0, y0 = min(m.x for m in valid), min(m.y for m in valid)
    x1, y1 = max(m.x + m.width for m in valid), max(m.y + m.height for m in valid)
    canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    for m in valid:
        _stamp_mask(canvas, m, x0, y0)
    return LayoutMask(x0, y0, x1 - x0, y1 - y0, canvas)


def _union_detection(
    detections: Sequence[LayoutDetection], group: Sequence[int]
) -> LayoutDetection:
    bbox: Box = (
        min(detections[i].bbox[0] for i in group),
        min(detections[i].bbox[1] for i in group),
        max(detections[i].bbox[2] for i in group),
        max(detections[i].bbox[3] for i in group),
    )
    mask = _union_masks([detections[i].mask for i in group]) or LayoutMask()
    strokes = [detections[i].stroke_mask for i in group if detections[i].stroke_mask is not None]
    outlines = [detections[i].outline_mask for i in group if detections[i].outline_mask is not None]
    area_val = int(np.count_nonzero(mask.pixels))
    return LayoutDetection(
        label=detections[group[0]].label,
        score=max(detections[i].score for i in group),
        bbox=bbox,
        area=area_val,
        mask=mask,
        stroke_mask=_union_masks(strokes) if strokes else None,
        outline_mask=_union_masks(outlines) if outlines else None,
    )


def _replace_with_unions(
    detections: list[LayoutDetection], groups: Sequence[Sequence[int]]
) -> list[LayoutDetection]:
    if not groups:
        return detections
    absorbed = {i for g in groups for i in g}
    return [d for idx, d in enumerate(detections) if idx not in absorbed] + [
        _union_detection(detections, g) for g in groups
    ]


def _neighbouring_lines(a: Box, b: Box) -> bool:
    v1, v2 = (a[3] - a[1]) > (a[2] - a[0]), (b[3] - b[1]) > (b[2] - b[0])
    if v1 != v2:
        return False
    across, along = (0, 1) if v1 else (1, 0)
    line = min(a[across + 2] - a[across], b[across + 2] - b[across])
    gap = max(a[across], b[across]) - min(a[across + 2], b[across + 2])
    shared = min(a[along + 2], b[along + 2]) - max(a[along], b[along])
    shorter = min(a[along + 2] - a[along], b[along + 2] - b[along])
    return gap <= line * TEXT_BLOCK_GAP and shared >= shorter * NEIGHBOURING_LINE_MIN_SHARED


def _containers_compatible(detections: Sequence[LayoutDetection], c1: int, c2: int) -> bool:
    return (
        c1 == c2
        or _containment(detections[c1].bbox, detections[c2].bbox) >= 0.5
        or _containment(detections[c2].bbox, detections[c1].bbox) >= 0.5
    )


def _same_allowed(detections: Sequence[LayoutDetection], c1: int | None, c2: int | None) -> bool:
    return c1 is None or c2 is None or _containers_compatible(detections, c1, c2)


def _bubble_overlap(bubble: LayoutDetection, text: LayoutDetection, bubble_has_fg: bool) -> float:
    mc = _mask_containment(bubble.mask, text.mask, text.bbox) if bubble_has_fg else None
    return mc if mc is not None else _containment(bubble.bbox, text.bbox)


def _sparse_ink_mask(det: LayoutDetection) -> LayoutMask | None:
    """Return a non-solid lettering mask when available; ignore solid-box fallback masks."""
    src = (
        det.stroke_mask if (det.stroke_mask is not None and _has_fg(det.stroke_mask)) else det.mask
    )
    if not src.is_valid:
        return None
    fg = int(np.count_nonzero(src.pixels))
    if fg == 0 or (det.stroke_mask is None and fg == src.width * src.height):
        return None
    return src


def _has_uncovered_ink(det: LayoutDetection, subs: Sequence[LayoutDetection]) -> bool:
    """True when `det` owns substantial foreground ink absent from all `subs` masks."""
    src = _sparse_ink_mask(det)
    if src is None:
        return False
    fg = int(np.count_nonzero(src.pixels))
    covered = np.zeros((src.height, src.width), dtype=bool)
    for sub in subs:
        if (
            sub.mask.is_valid
            and (ov := sub.mask.overlap(src.x, src.y, src.width, src.height)) is not None
        ):
            dy, dx, sy, sx = ov
            covered[dy, dx] |= sub.mask.pixels[sy, sx] != 0
    uncovered = int(np.count_nonzero((src.pixels != 0) & (~covered)))
    return (
        uncovered >= WRAPPER_UNCOVERED_INK_MIN_PX and uncovered >= fg * WRAPPER_UNCOVERED_INK_RATIO
    )


def _mask_line_runs(src: LayoutMask, vertical: bool) -> list[int]:
    prof = np.count_nonzero(src.pixels, axis=0 if vertical else 1)
    peak = int(prof.max()) if prof.size > 0 else 0
    if peak == 0:
        return []
    above = prof > (peak // 8)
    edges = np.diff(np.concatenate(([False], above, [False])).astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    runs = [int(b - a) for a, b in zip(starts, ends, strict=True)]
    significant = [r for r in runs if r >= 3]
    return significant or runs


def _line_thickness(det: LayoutDetection, vertical: bool) -> tuple[float, int]:
    """Estimate single-line/column thickness and run count from a sparse mask or bbox."""
    src = _sparse_ink_mask(det)
    if src is not None:
        runs = _mask_line_runs(src, vertical)
        if len(runs) >= 2:
            return float(np.median(runs)), len(runs)
    b = det.bbox
    return ((b[2] - b[0]) if vertical else (b[3] - b[1])), 1


def _component_line_thickness(dets: Sequence[LayoutDetection], vertical: bool) -> tuple[float, int]:
    pairs = [_line_thickness(d, vertical) for d in dets]
    ts = [t for t, _ in pairs]
    max_runs = max(n for _, n in pairs)
    hi = max(ts)
    kept = [t for t in ts if t >= hi * 0.25] or ts
    return float(np.median(kept)), max_runs


def _comps_cross_bubbles(
    detections: Sequence[LayoutDetection],
    touched_ks: Sequence[int],
    kept_conts: Sequence[int | None],
) -> bool:
    bubs = [kept_conts[k] for k in touched_ks if kept_conts[k] is not None]
    return any(
        not _containers_compatible(detections, bubs[i], bubs[j])
        for i in range(len(bubs))
        for j in range(i + 1, len(bubs))
    )


def _same_paragraph_stack(
    detections: Sequence[LayoutDetection],
    touched_comps: Sequence[Sequence[int]],
    kept_texts: Sequence[int],
    kept_conts: Sequence[int | None],
    c_cur: int | None,
    bubble_fg: dict[int, bool],
) -> bool:
    """True when sub-blocks form one aligned line/column stack without crossing bubbles."""
    touched_ks = [k for comp in touched_comps for k in comp]
    bubs = [kept_conts[k] for k in touched_ks if kept_conts[k] is not None]
    if c_cur is not None:
        bubs.append(c_cur)
    for i in range(len(bubs)):
        for j in range(i + 1, len(bubs)):
            if not _containers_compatible(detections, bubs[i], bubs[j]):
                return False
    if bubs:
        ref_b = c_cur if c_cur is not None else bubs[0]
        if any(
            kept_conts[k] is None
            and _bubble_overlap(detections[ref_b], detections[kept_texts[k]], bubble_fg[ref_b])
            < BUBBLE_RIM_MIN_CONTAINMENT
            for k in touched_ks
        ):
            return False

    comp_boxes: list[Box] = []
    comp_dets: list[list[LayoutDetection]] = []
    for comp in touched_comps:
        ds = [detections[kept_texts[k]] for k in comp]
        bs = [d.bbox for d in ds]
        comp_boxes.append(
            (
                min(b[0] for b in bs),
                min(b[1] for b in bs),
                max(b[2] for b in bs),
                max(b[3] for b in bs),
            )
        )
        comp_dets.append(ds)

    lt_h = [_component_line_thickness(ds, False) for ds in comp_dets]
    lt_v = [_component_line_thickness(ds, True) for ds in comp_dets]

    # 1. Same-line horizontal split (words/fragments on one horizontal line).
    if all((b[2] - b[0]) >= (b[3] - b[1]) for b in comp_boxes):
        order_x = sorted(range(len(comp_boxes)), key=lambda i: comp_boxes[i][0])
        ok = True
        for i1, i2 in zip(order_x, order_x[1:], strict=False):
            a, b = comp_boxes[i1], comp_boxes[i2]
            ha, hb = a[3] - a[1], b[3] - b[1]
            min_h, max_h = min(ha, hb), max(ha, hb)
            line_h = min(lt_h[i1][0], lt_h[i2][0])
            shared_y = min(a[3], b[3]) - max(a[1], b[1])
            gap_x = b[0] - a[2]
            if not (
                max_h <= line_h * 1.8
                and max_h <= min_h * SAME_LINE_MAX_HEIGHT_RATIO
                and shared_y >= min_h * SAME_LINE_MIN_SHARED
                and -line_h * 0.5 <= gap_x <= line_h * SAME_LINE_GAP
            ):
                ok = False
                break
        if ok:
            return True

    # 2. Stacked horizontal lines (vertical=False) or vertical columns (vertical=True).
    for vertical in (False, True):
        if vertical:
            # Reject clearly horizontal multi-line masks or side-by-side non-vertical blocks.
            if any(
                lt_h[i][1] >= 2
                and lt_v[i][1] < 2
                and lt_h[i][0] < (comp_boxes[i][3] - comp_boxes[i][1]) * 0.65
                for i in range(len(comp_boxes))
            ):
                continue
            all_raw = [d for ds in comp_dets for d in ds]
            has_tall_raw = any(
                (d.bbox[3] - d.bbox[1]) >= (d.bbox[2] - d.bbox[0]) * 1.5
                or _line_thickness(d, True)[1] >= 2
                for d in all_raw
            )
            has_wide_raw = any(
                (d.bbox[2] - d.bbox[0]) > (d.bbox[3] - d.bbox[1]) * 1.35
                and _line_thickness(d, True)[1] < 2
                for d in all_raw
            )
            if not has_tall_raw or has_wide_raw:
                continue
        else:
            # Reject stacking tall single-column vertical blocks along Y.
            if any(
                (comp_boxes[i][3] - comp_boxes[i][1]) > (comp_boxes[i][2] - comp_boxes[i][0]) * 1.35
                and lt_h[i][1] < 2
                for i in range(len(comp_boxes))
            ):
                continue

        across, along = (0, 1) if vertical else (1, 0)
        lts = lt_v if vertical else lt_h
        order = sorted(range(len(comp_boxes)), key=lambda i: comp_boxes[i][across])
        ok = True
        for i1, i2 in zip(order, order[1:], strict=False):
            a, b = comp_boxes[i1], comp_boxes[i2]
            shared = min(a[along + 2], b[along + 2]) - max(a[along], b[along])
            min_len = min(a[along + 2] - a[along], b[along + 2] - b[along])
            line_t = min(lts[i1][0], lts[i2][0])
            gap = b[across] - a[across + 2]
            if not (
                shared >= min_len * NEIGHBOURING_LINE_MIN_SHARED
                and -line_t * 0.5 <= gap <= line_t * PARAGRAPH_STACK_GAP
            ):
                ok = False
                break
        if ok:
            return True
    return False


def merge_text_blocks(detections: list[LayoutDetection]) -> list[LayoutDetection]:
    texts = [i for i, d in enumerate(detections) if d.label == "text"]
    bubbles = [i for i, d in enumerate(detections) if d.label == "bubble"]
    bubble_fg = {i: _has_fg(detections[i].mask) for i in bubbles}

    cont_by_idx: dict[int, int | None] = {}
    for idx in texts:
        text = detections[idx]
        best_bubble: int | None = None
        best_key: tuple[float, float] | None = None
        for b_idx in bubbles:
            share = _bubble_overlap(detections[b_idx], text, bubble_fg[b_idx])
            if share >= MERGE_CONTAINER_CONTAINMENT_THRESHOLD:
                key = (share, -_area(detections[b_idx].bbox))
                if best_key is None or key > best_key:
                    best_key, best_bubble = key, b_idx
        cont_by_idx[idx] = best_bubble

    # Process text proposals bottom-up (smallest area first) so coarse multi-scale D-FINE wrapper
    # boxes that span >= 2 disconnected blocks or separate speech bubbles are suppressed instead of
    # transitively chaining unrelated regions into one mega-box.
    ordered = sorted(texts, key=lambda idx: (_area(detections[idx].bbox), -detections[idx].score))
    kept_texts: list[int] = []
    kept_conts: list[int | None] = []
    parent: list[int] = []
    suppressed: set[int] = set()

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def can_merge(t1: int, c1: int | None, t2: int, c2: int | None) -> bool:
        b1, b2 = detections[t1].bbox, detections[t2].bbox
        same_allowed = _same_allowed(detections, c1, c2)
        same_text = _inter_area(b1, b2) >= min(_area(b1), _area(b2)) * SAME_TEXT_MIN_CONTAINMENT
        return (same_allowed and same_text) or (c1 == c2 and _neighbouring_lines(b1, b2))

    for t_idx in ordered:
        b_cur = detections[t_idx].bbox
        c_cur = cont_by_idx[t_idx]
        if kept_texts:
            touched_roots: set[int] = set()
            for k, kt in enumerate(kept_texts):
                if not _same_allowed(detections, c_cur, kept_conts[k]):
                    continue
                bk = detections[kt].bbox
                if (
                    _inter_area(b_cur, bk)
                    >= min(_area(b_cur), _area(bk)) * SAME_TEXT_MIN_CONTAINMENT
                ):
                    touched_roots.add(root(k))
            if len(touched_roots) >= 2:
                comps_by_root: dict[int, list[int]] = {r: [] for r in touched_roots}
                for k in range(len(kept_texts)):
                    rk = root(k)
                    if rk in comps_by_root:
                        comps_by_root[rk].append(k)
                touched_comps = list(comps_by_root.values())
                touched_ks = [k for comp in touched_comps for k in comp]
                if _comps_cross_bubbles(detections, touched_ks, kept_conts):
                    suppressed.add(t_idx)
                    continue
                in_single_bubble = c_cur is not None and all(
                    _containers_compatible(detections, c_cur, kept_conts[k])
                    if kept_conts[k] is not None
                    else _bubble_overlap(
                        detections[c_cur], detections[kept_texts[k]], bubble_fg[c_cur]
                    )
                    >= BUBBLE_RIM_MIN_CONTAINMENT
                    for k in touched_ks
                )
                max_child_score = max(detections[kept_texts[k]].score for k in touched_ks)
                score_dominant = (
                    detections[t_idx].score >= max_child_score + WRAPPER_SCORE_DOMINANCE_MARGIN
                )
                has_unique_ink = _has_uncovered_ink(
                    detections[t_idx], [detections[kept_texts[k]] for k in touched_ks]
                )
                if (
                    not in_single_bubble
                    and not score_dominant
                    and not has_unique_ink
                    and not _same_paragraph_stack(
                        detections, touched_comps, kept_texts, kept_conts, c_cur, bubble_fg
                    )
                ):
                    suppressed.add(t_idx)
                    continue

        new_k = len(kept_texts)
        kept_texts.append(t_idx)
        kept_conts.append(c_cur)
        parent.append(new_k)
        for k in range(new_k):
            if can_merge(t_idx, c_cur, kept_texts[k], kept_conts[k]):
                parent[root(new_k)] = root(k)

    groups_map: dict[int, list[int]] = {}
    for k, t_idx in enumerate(kept_texts):
        groups_map.setdefault(root(k), []).append(t_idx)
    groups = [g for g in groups_map.values() if len(g) > 1]
    absorbed = suppressed | {i for g in groups for i in g}
    if not absorbed:
        return detections
    return [d for idx, d in enumerate(detections) if idx not in absorbed] + [
        _union_detection(detections, g) for g in groups
    ]


def join_split_bubbles(detections: list[LayoutDetection]) -> list[LayoutDetection]:
    bubbles = [i for i, d in enumerate(detections) if d.label == "bubble"]
    fg_bubbles = [detections[i].mask for i in bubbles if _has_fg(detections[i].mask)]
    used = [False] * len(detections)
    groups: list[list[int]] = []
    for text in (d for d in detections if d.label == "text"):
        if not _has_fg(text.mask):
            continue
        if any(
            (_mask_containment(bm, text.mask, text.bbox) or 0.0)
            >= DIALOGUE_MASK_CONTAINMENT_THRESHOLD
            for bm in fg_bubbles
        ):
            continue
        parts = [
            b
            for b in bubbles
            if not used[b] and _containment(detections[b].bbox, text.bbox) >= SPLIT_BUBBLE_MIN_SHARE
        ]
        if len(parts) < 2:
            continue
        union = _union_detection(detections, parts)
        if (
            _mask_containment(union.mask, text.mask, text.bbox) or 0.0
        ) < DIALOGUE_MASK_CONTAINMENT_THRESHOLD:
            continue
        for p in parts:
            used[p] = True
        groups.append(parts)
    return _replace_with_unions(detections, groups)


def suppress_nested_bubbles(detections: list[LayoutDetection]) -> list[LayoutDetection]:
    nested_cont = 0.85
    bubbles = [i for i, d in enumerate(detections) if d.label == "bubble"]
    if len(bubbles) < 2:
        return detections
    texts = [i for i, d in enumerate(detections) if d.label == "text" and _has_fg(d.mask)]

    def bubble_texts(b_idx: int) -> list[int]:
        bm = detections[b_idx].mask
        if not _has_fg(bm):
            return []
        return [
            ti
            for ti in texts
            if (_mask_containment(bm, detections[ti].mask, detections[ti].bbox) or 0.0)
            >= DIALOGUE_MASK_CONTAINMENT_THRESHOLD
        ]

    def ellipse_nested(outer: Box, inner: Box) -> bool:
        orx, ory = (outer[2] - outer[0]) * 0.5, (outer[3] - outer[1]) * 0.5
        irx, iry = (inner[2] - inner[0]) * 0.5, (inner[3] - inner[1]) * 0.5
        if orx <= 0 or ory <= 0 or irx <= 0 or iry <= 0:
            return False
        x0, y0, x1, y1 = (
            math.floor(inner[0]),
            math.floor(inner[1]),
            math.ceil(inner[2]),
            math.ceil(inner[3]),
        )
        if x1 <= x0 or y1 <= y0:
            return False
        px = np.arange(x0, x1, dtype=np.float32) + 0.5
        py = np.arange(y0, y1, dtype=np.float32) + 0.5
        in_e = ((px[None, :] - (inner[0] + irx)) / irx) ** 2 + (
            (py[:, None] - (inner[1] + iry)) / iry
        ) ** 2 <= 1.0
        total = int(np.count_nonzero(in_e))
        if total == 0:
            return False
        out_e = ((px[None, :] - (outer[0] + orx)) / orx) ** 2 + (
            (py[:, None] - (outer[1] + ory)) / ory
        ) ** 2 <= 1.0
        return int(np.count_nonzero(in_e & out_e)) / total >= nested_cont

    drop = [False] * len(detections)
    for outer in sorted(bubbles, key=lambda b: _area(detections[b].bbox), reverse=True):
        if drop[outer]:
            continue
        outer_has_fg = _has_fg(detections[outer].mask)
        inners = []
        for inner in bubbles:
            if (
                inner == outer
                or drop[inner]
                or _area(detections[inner].bbox) >= _area(detections[outer].bbox)
            ):
                continue
            if _containment(detections[outer].bbox, detections[inner].bbox) < nested_cont:
                continue
            if not ellipse_nested(detections[outer].bbox, detections[inner].bbox):
                continue
            if outer_has_fg:
                mc = _mask_containment(
                    detections[outer].mask, detections[inner].mask, detections[inner].bbox
                )
                if mc is not None and mc < nested_cont:
                    continue
            inners.append(inner)
        if not inners:
            continue
        outer_texts = set(bubble_texts(outer))
        inner_sets = [(inner, bubble_texts(inner)) for inner in inners]
        inner_texts = {t for _, ts in inner_sets for t in ts}
        if inner_texts and not any(t not in inner_texts for t in outer_texts):
            drop[outer] = True
        else:
            for inner, ts in inner_sets:
                if ts and all(t in outer_texts for t in ts):
                    drop[inner] = True
    return [d for idx, d in enumerate(detections) if not drop[idx]]


def _reads_before(a: Box, b: Box) -> bool:
    for e in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        ea = (
            a[0] + max(0.0, a[2] - a[0]) * e,
            a[1] + max(0.0, a[3] - a[1]) * e,
            a[2] - max(0.0, a[2] - a[0]) * e,
            a[3] - max(0.0, a[3] - a[1]) * e,
        )
        eb = (
            b[0] + max(0.0, b[2] - b[0]) * e,
            b[1] + max(0.0, b[3] - b[1]) * e,
            b[2] - max(0.0, b[2] - b[0]) * e,
            b[3] - max(0.0, b[3] - b[1]) * e,
        )
        if ea[3] <= eb[1] or eb[3] <= ea[1]:
            return ea[3] <= eb[1]
        if ea[0] >= eb[2] or eb[0] >= ea[2]:
            return ea[0] >= eb[2]
    ya, yb = a[1] + a[3], b[1] + b[3]
    return ya < yb if ya != yb else (b[0] + b[2]) < (a[0] + a[2])


def _gutter_order(detections: Sequence[LayoutDetection], items: list[int]) -> list[int]:
    if len(items) < 2:
        return items
    for axis in (1, 0):
        groups: list[list[int]] = []
        end = -math.inf
        for idx in sorted(items, key=lambda i: detections[i].bbox[axis]):
            bbox = detections[idx].bbox
            if groups and bbox[axis] < end:
                groups[-1].append(idx)
            else:
                groups.append([idx])
            end = max(end, bbox[axis + 2])
        if len(groups) > 1:
            if axis == 0:
                groups.reverse()
            return [i for g in groups for i in _gutter_order(detections, g)]

    unread = [
        [
            idx,
            sum(
                1
                for o in items
                if o != idx and _reads_before(detections[o].bbox, detections[idx].bbox)
            ),
        ]
        for idx in items
    ]
    result: list[int] = []
    while unread:
        best_pos = min(
            range(len(unread)),
            key=lambda p: (
                unread[p][1],
                detections[unread[p][0]].bbox[1] + detections[unread[p][0]].bbox[3],
                -(detections[unread[p][0]].bbox[0] + detections[unread[p][0]].bbox[2]),
                unread[p][0],
            ),
        )
        chosen = unread.pop(best_pos)[0]
        result.append(chosen)
        for entry in unread:
            if _reads_before(detections[chosen].bbox, detections[entry[0]].bbox):
                entry[1] -= 1
    return result


def _holding_panel(
    detections: Sequence[LayoutDetection], bbox: Box, panels: Sequence[int]
) -> int | None:
    best_panel: int | None = None
    best_key: tuple[float, float] | None = None
    for panel in panels:
        share = _containment(detections[panel].bbox, bbox)
        if share >= 0.25:
            key = (share, -_area(detections[panel].bbox))
            if best_key is None or key > best_key:
                best_key, best_panel = key, panel
    if best_panel is not None or not panels:
        return best_panel

    def distance(p: int) -> float:
        o = detections[p].bbox
        return math.hypot(
            max(0.0, o[0] - bbox[2], bbox[0] - o[2]), max(0.0, o[1] - bbox[3], bbox[1] - o[3])
        )

    def spanned(p: int) -> float:
        o = detections[p].bbox
        return (min(o[3], bbox[3]) - max(o[1], bbox[1])) / max(bbox[3] - bbox[1], 1e-7)

    if spanned(min(panels, key=distance)) <= 0.0:
        return None
    cands = [
        p
        for p in panels
        if spanned(p) >= 0.5
        and distance(p) <= min(bbox[2] - bbox[0], detections[p].bbox[2] - detections[p].bbox[0])
    ]
    return min(cands, key=distance) if cands else None


def layout_order(detections: Sequence[LayoutDetection]) -> list[LayoutItem]:
    panels = [i for i, d in enumerate(detections) if d.label == "panel"]
    bubbles = [i for i, d in enumerate(detections) if d.label == "bubble" and _has_fg(d.mask)]
    children: list[list[int]] = [[] for _ in detections]
    roots: list[int] = []
    others: list[LayoutItem] = []

    for idx, det in enumerate(detections):
        bbox = det.bbox
        if det.label == "panel":
            outers = [
                p
                for p in panels
                if _area(detections[p].bbox) > _area(bbox)
                and _containment(detections[p].bbox, bbox) >= 0.9
            ]
            parent = min(outers, key=lambda p: _area(detections[p].bbox)) if outers else None
        elif det.label == "text":
            bubble_match: int | None = None
            best_key: tuple[float, int] | None = None
            for b_idx in bubbles:
                share = _mask_containment(detections[b_idx].mask, det.mask, bbox)
                if share is not None and share >= DIALOGUE_MASK_CONTAINMENT_THRESHOLD:
                    key = (share, -detections[b_idx].area)
                    if best_key is None or key > best_key:
                        best_key, bubble_match = key, b_idx
            parent = (
                bubble_match
                if bubble_match is not None
                else _holding_panel(detections, bbox, panels)
            )
        elif det.label == "bubble":
            parent = _holding_panel(detections, bbox, panels)
        else:
            others.append(LayoutItem(idx, None))
            continue
        (children[parent] if parent is not None else roots).append(idx)

    order: list[LayoutItem] = []

    def visit(items: list[int], bubble: int | None) -> None:
        for i in _gutter_order(detections, items):
            order.append(LayoutItem(i, bubble))
            if children[i]:
                nested, children[i] = children[i], []
                visit(nested, i if detections[i].label == "bubble" else None)

    visit(roots, None)
    order.extend(others)
    return order


def normalize_text_color(color: tuple[int, int, int]) -> tuple[int, int, int]:
    if max(color) <= COLOR_SNAP_DARK:
        return (0, 0, 0)
    if min(color) >= COLOR_SNAP_LIGHT:
        return (255, 255, 255)
    return color


def _color_lies_between(
    candidate: tuple[int, int, int], start: tuple[int, int, int], end: tuple[int, int, int]
) -> bool:
    d = np.array(end, dtype=np.float64) - np.array(start, dtype=np.float64)
    len_sq = float(np.dot(d, d))
    if len_sq <= 1e-12:
        return False
    c_vec = np.array(candidate, dtype=np.float64) - np.array(start, dtype=np.float64)
    proj = float(np.dot(c_vec, d)) / len_sq
    if not (0.0 <= proj <= 1.0):
        return False
    return float(np.sum((c_vec - d * proj) ** 2)) <= (24.0**2) * 3.0


def infer_typography(
    image_rgb: np.ndarray, detection: LayoutDetection
) -> InferredTypography | None:
    measured = measure_typography(
        detection.mask,
        image_rgb,
        strokes=detection.stroke_mask,
        neural_outline=detection.outline_mask,
    )
    if measured is None:
        return None
    paper = measured.paper if measured.paper is not None else (255, 255, 255)
    raw_ink = measured.ink if measured.ink is not None else (0, 0, 0)
    color = normalize_text_color(raw_ink)
    outline = measured.outline
    if outline is not None and (
        normalize_text_color(outline.color) == color
        or _color_lies_between(outline.color, raw_ink, paper)
    ):
        outline = None
    return InferredTypography(
        size=measured.size,
        color=color,
        paper_color=paper,
        stroke_color=normalize_text_color(outline.color) if outline is not None else None,
        stroke_width=outline.width if outline is not None else None,
        angle_degrees=measured.tilt,
        writing_mode="vertical" if measured.vertical else "horizontal",
    )


def rectangle_points(bbox: Box) -> list[list[float]]:
    left, top, right, bottom = bbox
    w, h = max(right - left, 1.0), max(bottom - top, 1.0)
    return [[left, top], [left + w, top], [left + w, top + h], [left, top + h]]


def rotated_rectangle_points(detection: LayoutDetection, angle_degrees: float) -> list[list[float]]:
    rad = math.radians(angle_degrees)
    s, c = math.sin(rad), math.cos(rad)
    mask = detection.mask
    if mask.is_valid:
        ys, xs = np.nonzero(mask.pixels)
        if ys.size > 0:
            fx = (xs + mask.x).astype(np.float64)
            fy = (ys + mask.y).astype(np.float64)
            u = fx * c + fy * s
            v = fy * c - fx * s
            u0 = float(u.min()) + min(0.0, c) + min(0.0, s)
            u1 = float(u.max()) + max(0.0, c) + max(0.0, s)
            v0 = float(v.min()) + min(0.0, c) + min(0.0, -s)
            v1 = float(v.max()) + max(0.0, c) + max(0.0, -s)
            return [
                [u_ * c - v_ * s, u_ * s + v_ * c]
                for u_, v_ in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
            ]
    left, top, right, bottom = detection.bbox
    corners = ((left, top), (right, top), (right, bottom), (left, bottom))
    us = [x * c + y * s for x, y in corners]
    vs = [y * c - x * s for x, y in corners]
    u0, u1, v0, v1 = min(us), max(us), min(vs), max(vs)
    return [
        [u_ * c - v_ * s, u_ * s + v_ * c] for u_, v_ in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
    ]


def text_points(detection: LayoutDetection, angle_degrees: float | None) -> list[list[float]]:
    return (
        rectangle_points(detection.bbox)
        if angle_degrees is None
        else rotated_rectangle_points(detection, angle_degrees)
    )


def bubble_points(detection: LayoutDetection) -> list[list[float]]:
    mask = detection.mask
    if mask.is_valid:
        ys, xs = np.nonzero(mask.pixels)
        if ys.size > 0:
            hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32), clockwise=False)
            if hull.shape[0] >= 3:
                return [[float(p[0][0] + mask.x), float(p[0][1] + mask.y)] for p in hull]
    return rectangle_points(detection.bbox)


def postprocess_page(
    image_rgb: np.ndarray, detections: list[LayoutDetection]
) -> ProcessedDetectionPage:
    dets = non_maximum_suppression(detections, DUPLICATE_IOU)
    dets = merge_text_blocks(dets)
    dets = join_split_bubbles(dets)
    dets = suppress_nested_bubbles(dets)
    layout = layout_order(dets)
    inferred = [
        infer_typography(image_rgb, dets[item.index]) if dets[item.index].label == "text" else None
        for item in layout
    ]
    h, w = image_rgb.shape[:2]
    page_text_mask = np.zeros((h, w), dtype=np.uint8)
    for det in dets:
        if det.label == "text":
            _stamp_mask(page_text_mask, det.mask)
    return ProcessedDetectionPage(dets, layout, inferred, page_text_mask)

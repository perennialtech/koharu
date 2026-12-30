"""Unit tests for detection postprocessing, typography, OCR crops, inpainting, and CUDA lane."""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest

from koharu.models.bubbles import ComicTextBubbleDetection, ComicTextBubbleLabel
from koharu.models.layout3 import LayoutDetection, LayoutDetections, LayoutMask
from koharu.models.panels import MangaPanelDetection
from koharu.pipeline.detection import (
    classical_bubble_contour,
    combine_detections,
    infer_typography,
    join_split_bubbles,
    layout_order,
    merge_text_blocks,
    non_maximum_suppression,
    normalize_text_color,
    postprocess_page,
    rotated_rectangle_points,
)
from koharu.pipeline.inpainting import (
    LAMA_TILE_CONTEXT,
    TILE_SIZE,
    FlatFillRegion,
    inpaint_tiled,
    inpaint_tiles,
)
from koharu.pipeline.ocr import CropWindow, normalize_ocr_text
from koharu.pipeline.orchestrator import AcceleratorGate, Stage
from koharu.pipeline.translator import is_ocr_stroke_noise
from koharu.runtime.trt import is_out_of_memory


def _full_mask(x: int, y: int, w: int, h: int) -> LayoutMask:
    return LayoutMask(x=x, y=y, width=w, height=h, pixels=np.full((h, w), 255, dtype=np.uint8))


def _box_det(label: str, score: float, bbox: tuple[float, float, float, float]) -> LayoutDetection:
    x0, y0 = math.floor(bbox[0]), math.floor(bbox[1])
    w = max(1, math.ceil(bbox[2]) - x0)
    h = max(1, math.ceil(bbox[3]) - y0)
    return LayoutDetection(
        label=label, score=score, bbox=bbox, area=w * h, mask=_full_mask(x0, y0, w, h)
    )


def _rect_region(left: int, top: int, right: int, bottom: int) -> FlatFillRegion:
    return FlatFillRegion(
        bounds=(left, top, right, bottom),
        polygon=[(left, top), (right, top), (right, bottom), (left, bottom)],
    )


def test_classical_bubble_contour_recovers_rect_and_falls_back_on_art() -> None:
    rect_page = np.full((100, 120, 3), 140, dtype=np.uint8)
    rect_page[12:88, 12:108] = 0
    rect_page[14:86, 14:106] = 252
    rect_mask = classical_bubble_contour(rect_page, (10.0, 10.0, 110.0, 90.0), [])
    assert rect_mask.contains(16, 16)
    assert rect_mask.contains(103, 83)

    yy, xx = np.mgrid[0:100, 0:120]
    noisy = np.empty((100, 120, 3), dtype=np.uint8)
    v = np.where((xx + yy) % 2 == 0, 40, 220).astype(np.uint8)
    noisy[:, :, 0] = v
    noisy[:, :, 1] = 255 - v
    noisy[:, :, 2] = v
    fb = classical_bubble_contour(noisy, (10.0, 10.0, 110.0, 90.0), [])
    assert fb.contains(60, 50)
    assert not fb.contains(12, 12)


def test_combine_detections_and_postprocess_excludes_onomatopoeia_from_text_mask() -> None:
    text = LayoutDetection("text", 0.92, (20.0, 20.0, 40.0, 80.0), 1200, _full_mask(20, 20, 20, 60))
    ono = LayoutDetection(
        "onomatopoeia", 0.90, (120.0, 20.0, 140.0, 50.0), 600, _full_mask(120, 20, 20, 30)
    )
    layout = LayoutDetections(200, 120, [text, ono])
    panels = [MangaPanelDetection(0.95, (0.0, 0.0, 200.0, 120.0))]
    comic = [
        ComicTextBubbleDetection(ComicTextBubbleLabel.BUBBLE, 0.9, (10.0, 10.0, 55.0, 90.0)),
        ComicTextBubbleDetection(ComicTextBubbleLabel.TEXT_FREE, 0.9, (150.0, 10.0, 180.0, 60.0)),
    ]
    img = np.full((120, 200, 3), 255, dtype=np.uint8)
    combined = combine_detections(img, layout, panels, comic, 0.5)
    processed = postprocess_page(img, combined)
    labels = [d.label for d in processed.detections]
    assert labels.count("text") == 1
    assert labels.count("bubble") == 1
    assert labels.count("panel") == 1
    assert processed.page_text_mask[30, 30] == 255
    assert processed.page_text_mask[30, 130] == 0


def test_merge_text_blocks_join_bubbles_nms_and_layout_order() -> None:
    dets = [
        _box_det("text", 0.8, (0.0, 0.0, 150.0, 100.0)),
        _box_det("text", 0.9, (0.0, 0.0, 100.0, 100.0)),
        _box_det("bubble", 0.7, (0.0, 0.0, 100.0, 100.0)),
        _box_det("bubble", 0.5, (5.0, 5.0, 105.0, 105.0)),
        _box_det("text", 0.6, (200.0, 0.0, 250.0, 50.0)),
    ]
    dets = non_maximum_suppression(dets, 0.5)
    dets = merge_text_blocks(dets)
    assert len([d for d in dets if d.label == "text"]) == 2
    assert [d.score for d in dets if d.label == "bubble"] == [0.7]

    split = [
        _box_det("bubble", 0.9, (4380.0, 4876.0, 4782.0, 6045.0)),
        _box_det("bubble", 0.9, (3808.0, 4894.0, 4513.0, 6630.0)),
        _box_det("text", 0.9, (3967.0, 5052.0, 4628.0, 6543.0)),
    ]
    joined = join_split_bubbles(split)
    bubbles = [d.bbox for d in joined if d.label == "bubble"]
    assert bubbles == [(3808.0, 4876.0, 4782.0, 6630.0)]

    ordered_dets = [
        _box_det("text", 0.63, (20.0, 30.0, 70.0, 70.0)),
        _box_det("bubble", 0.7, (10.0, 20.0, 80.0, 80.0)),
        _box_det("panel", 0.9, (100.0, 0.0, 200.0, 200.0)),
        _box_det("text", 0.62, (130.0, 110.0, 180.0, 150.0)),
        _box_det("bubble", 0.8, (120.0, 20.0, 190.0, 80.0)),
        _box_det("panel", 0.9, (0.0, 0.0, 95.0, 200.0)),
        _box_det("text", 0.61, (130.0, 30.0, 180.0, 70.0)),
        _box_det("bubble", 0.7, (120.0, 100.0, 190.0, 160.0)),
    ]
    text_scores = [
        ordered_dets[item.index].score
        for item in layout_order(ordered_dets)
        if ordered_dets[item.index].label == "text"
    ]
    assert text_scores == [0.61, 0.62, 0.63]


def test_merge_text_blocks_suppresses_coarse_wrappers_without_splitting_paragraphs() -> None:
    # 1. Coarse unbubbled wrapper spanning two separate columns must not fuse them.
    side_by_side = [
        _box_det("text", 0.96, (100.0, 200.0, 300.0, 280.0)),
        _box_det("text", 0.95, (440.0, 200.0, 640.0, 280.0)),
        _box_det("text", 0.55, (95.0, 195.0, 645.0, 285.0)),
    ]
    merged_cols = sorted(
        (d.bbox for d in merge_text_blocks(side_by_side) if d.label == "text"),
        key=lambda b: b[0],
    )
    assert merged_cols == [(100.0, 200.0, 300.0, 280.0), (440.0, 200.0, 640.0, 280.0)]

    # 2. Coarse wrapper bridging two distinct speech bubbles must not merge across bubbles.
    two_bubbles = [
        _box_det("bubble", 0.95, (10.0, 10.0, 150.0, 110.0)),
        _box_det("bubble", 0.95, (170.0, 10.0, 310.0, 110.0)),
        _box_det("text", 0.94, (25.0, 30.0, 135.0, 90.0)),
        _box_det("text", 0.93, (185.0, 30.0, 295.0, 90.0)),
        _box_det("text", 0.52, (20.0, 25.0, 300.0, 95.0)),
    ]
    merged_bub = sorted(
        (d.bbox for d in merge_text_blocks(two_bubbles) if d.label == "text"),
        key=lambda b: b[0],
    )
    assert merged_bub == [(25.0, 30.0, 135.0, 90.0), (185.0, 30.0, 295.0, 90.0)]

    # 3. Aligned stacked horizontal paragraph lines (moderate line spacing) stay merged.
    paragraph = [
        _box_det("text", 0.94, (50.0, 100.0, 350.0, 120.0)),
        _box_det("text", 0.93, (50.0, 140.0, 340.0, 160.0)),
        _box_det("text", 0.80, (48.0, 98.0, 352.0, 162.0)),
    ]
    merged_para = [d.bbox for d in merge_text_blocks(paragraph) if d.label == "text"]
    assert merged_para == [(48.0, 98.0, 352.0, 162.0)]

    # 4. Aligned adjacent vertical columns stay merged.
    vertical_block = [
        _box_det("text", 0.94, (100.0, 50.0, 124.0, 260.0)),
        _box_det("text", 0.93, (144.0, 52.0, 168.0, 255.0)),
        _box_det("text", 0.80, (98.0, 48.0, 170.0, 262.0)),
    ]
    merged_vert = [d.bbox for d in merge_text_blocks(vertical_block) if d.label == "text"]
    assert merged_vert == [(98.0, 48.0, 170.0, 262.0)]

    # 5. Wrapper cleanly inside a single speech bubble stays merged.
    in_one_bubble = [
        _box_det("bubble", 0.95, (10.0, 10.0, 300.0, 260.0)),
        _box_det("text", 0.92, (40.0, 30.0, 150.0, 70.0)),
        _box_det("text", 0.91, (40.0, 150.0, 260.0, 230.0)),
        _box_det("text", 0.81, (38.0, 28.0, 262.0, 232.0)),
    ]
    merged_one_bub = [d.bbox for d in merge_text_blocks(in_one_bubble) if d.label == "text"]
    assert merged_one_bub == [(38.0, 28.0, 262.0, 232.0)]

    # 6. Vertically stacked unbubbled blocks separated by a large empty gap do not merge.
    far_vertical = [
        _box_det("text", 0.95, (50.0, 50.0, 350.0, 70.0)),
        _box_det("text", 0.94, (50.0, 250.0, 350.0, 270.0)),
        _box_det("text", 0.50, (48.0, 48.0, 352.0, 272.0)),
    ]
    merged_far = sorted(
        (d.bbox for d in merge_text_blocks(far_vertical) if d.label == "text"),
        key=lambda b: b[1],
    )
    assert merged_far == [(50.0, 50.0, 350.0, 70.0), (50.0, 250.0, 350.0, 270.0)]

    # 7. High-score parent over weaker partial fragments stays kept (not suppressed by sub-boxes),
    # while a tiny-margin wrapper (0.81 over 0.80) over separate columns is still suppressed.
    parent_over_fragments = [
        _box_det("text", 0.65, (264.0, 184.0, 502.0, 218.0)),
        _box_det("text", 0.60, (425.0, 223.0, 592.0, 258.0)),
        _box_det("text", 0.96, (263.0, 184.0, 592.0, 258.0)),
    ]
    merged_dom = [d.bbox for d in merge_text_blocks(parent_over_fragments) if d.label == "text"]
    assert merged_dom == [(263.0, 184.0, 592.0, 258.0)]

    thin_margin_wrapper = [
        _box_det("text", 0.80, (100.0, 200.0, 300.0, 280.0)),
        _box_det("text", 0.80, (440.0, 200.0, 640.0, 280.0)),
        _box_det("text", 0.81, (95.0, 195.0, 645.0, 285.0)),
    ]
    merged_thin = sorted(
        (d.bbox for d in merge_text_blocks(thin_margin_wrapper) if d.label == "text"),
        key=lambda b: b[0],
    )
    assert merged_thin == [(100.0, 200.0, 300.0, 280.0), (440.0, 200.0, 640.0, 280.0)]

    # 8. High-score cross-bubble wrapper must NEVER override incompatible bubbles.
    high_score_cross_bubble = [
        _box_det("bubble", 0.95, (10.0, 10.0, 150.0, 110.0)),
        _box_det("bubble", 0.95, (170.0, 10.0, 310.0, 110.0)),
        _box_det("text", 0.60, (25.0, 30.0, 135.0, 90.0)),
        _box_det("text", 0.60, (185.0, 30.0, 295.0, 90.0)),
        _box_det("text", 0.95, (20.0, 25.0, 300.0, 95.0)),
    ]
    merged_x_bub = sorted(
        (d.bbox for d in merge_text_blocks(high_score_cross_bubble) if d.label == "text"),
        key=lambda b: b[0],
    )
    assert merged_x_bub == [(25.0, 30.0, 135.0, 90.0), (185.0, 30.0, 295.0, 90.0)]

    # 9. Valid bubbled text whose AABB clips a tiny box in an adjacent bubble is NOT deleted.
    adjacent_bubble_clip = [
        _box_det("bubble", 0.95, (10.0, 10.0, 150.0, 150.0)),
        _box_det("bubble", 0.95, (140.0, 10.0, 280.0, 150.0)),
        _box_det("text", 0.85, (30.0, 40.0, 120.0, 80.0)),
        _box_det("text", 0.85, (145.0, 50.0, 165.0, 70.0)),
        LayoutDetection(
            "text",
            0.90,
            (25.0, 35.0, 165.0, 120.0),
            100 * 80,
            _full_mask(25, 35, 100, 80),
        ),
    ]
    merged_adj = sorted(
        (d.bbox for d in merge_text_blocks(adjacent_bubble_clip) if d.label == "text"),
        key=lambda b: b[0],
    )
    assert merged_adj == [(25.0, 35.0, 165.0, 120.0), (145.0, 50.0, 165.0, 70.0)]

    # 10. Bubble text must not fuse with an outside free-text block, even with a high-score wrapper,
    # and a bubbled wrapper (`c_cur = B1`) must not merge a component containing an incompatible B2.
    for w_score in (0.65, 0.96):
        bubble_plus_free = [
            _box_det("bubble", 0.95, (10.0, 10.0, 200.0, 200.0)),
            _box_det("text", 0.70, (30.0, 30.0, 170.0, 150.0)),
            _box_det("text", 0.70, (30.0, 220.0, 170.0, 250.0)),
            _box_det("text", w_score, (25.0, 25.0, 175.0, 255.0)),
        ]
        merged_bf = sorted(
            (d.bbox for d in merge_text_blocks(bubble_plus_free) if d.label == "text"),
            key=lambda b: b[1],
        )
        assert merged_bf == [(30.0, 30.0, 170.0, 150.0), (30.0, 220.0, 170.0, 250.0)]

    cross_via_rim = [
        _box_det("bubble", 0.95, (10.0, 10.0, 200.0, 200.0)),
        _box_det("bubble", 0.95, (210.0, 10.0, 400.0, 200.0)),
        _box_det("text", 0.70, (220.0, 40.0, 270.0, 100.0)),
        _box_det("text", 0.70, (165.0, 40.0, 275.0, 100.0)),
        _box_det("text", 0.70, (-15.0, 40.0, 35.0, 100.0)),
        _box_det("text", 0.95, (10.0, 35.0, 230.0, 105.0)),
    ]
    merged_rim = sorted(
        (d.bbox for d in merge_text_blocks(cross_via_rim) if d.label == "text"),
        key=lambda b: b[0],
    )
    assert merged_rim == [(-15.0, 40.0, 35.0, 100.0), (165.0, 40.0, 275.0, 100.0)]

    # 11. Solid-box fallback: side-by-side portrait cards and stacked vertical columns must not
    # fuse; same-line horizontal split (including narrow trailing punctuation) and vertical block
    # with short trailing column stay merged.
    portrait_cards = [
        _box_det("text", 0.95, (100.0, 200.0, 300.0, 410.0)),
        _box_det("text", 0.94, (440.0, 200.0, 640.0, 410.0)),
        _box_det("text", 0.55, (95.0, 195.0, 645.0, 415.0)),
    ]
    merged_cards = sorted(
        (d.bbox for d in merge_text_blocks(portrait_cards) if d.label == "text"),
        key=lambda b: b[0],
    )
    assert merged_cards == [(100.0, 200.0, 300.0, 410.0), (440.0, 200.0, 640.0, 410.0)]

    stacked_vertical_panels = [
        _box_det("text", 0.95, (100.0, 50.0, 130.0, 250.0)),
        _box_det("text", 0.94, (100.0, 400.0, 130.0, 600.0)),
        _box_det("text", 0.55, (95.0, 45.0, 135.0, 605.0)),
    ]
    merged_vpanels = sorted(
        (d.bbox for d in merge_text_blocks(stacked_vertical_panels) if d.label == "text"),
        key=lambda b: b[1],
    )
    assert merged_vpanels == [(100.0, 50.0, 130.0, 250.0), (100.0, 400.0, 130.0, 600.0)]

    same_line_split = [
        _box_det("text", 0.85, (100.0, 100.0, 200.0, 130.0)),
        _box_det("text", 0.84, (215.0, 100.0, 230.0, 130.0)),
        _box_det("text", 0.80, (98.0, 98.0, 232.0, 132.0)),
    ]
    merged_sline = [d.bbox for d in merge_text_blocks(same_line_split) if d.label == "text"]
    assert merged_sline == [(98.0, 98.0, 232.0, 132.0)]

    jp_short_tail_col = [
        _box_det("text", 0.94, (140.0, 50.0, 165.0, 200.0)),
        _box_det("text", 0.92, (110.0, 50.0, 135.0, 75.0)),
        _box_det("text", 0.80, (108.0, 48.0, 167.0, 202.0)),
    ]
    merged_jptail = [d.bbox for d in merge_text_blocks(jp_short_tail_col) if d.label == "text"]
    assert merged_jptail == [(108.0, 48.0, 167.0, 202.0)]


def test_merge_text_blocks_sparse_multiglyph_masks() -> None:
    def _glyph_grid(
        score: float,
        x0: int,
        y0: int,
        *,
        cols: int,
        rows: int,
        gw: int = 20,
        gh: int = 20,
        gx_gap: int = 6,
        gy_gap: int = 6,
        pad: int = 2,
    ) -> LayoutDetection:
        w = pad * 2 + cols * gw + (cols - 1) * gx_gap
        h = pad * 2 + rows * gh + (rows - 1) * gy_gap
        pix = np.zeros((h, w), dtype=np.uint8)
        for r in range(rows):
            ry = pad + r * (gh + gy_gap)
            for c in range(cols):
                cx = pad + c * (gw + gx_gap)
                pix[ry : ry + gh, cx : cx + gw] = 255
        m = LayoutMask(x=x0, y=y0, width=w, height=h, pixels=pix)
        return LayoutDetection(
            "text",
            score,
            (float(x0), float(y0), float(x0 + w), float(y0 + h)),
            int(np.count_nonzero(pix)),
            m,
            stroke_mask=m,
        )

    def _wrap_sparse(score: float, subs: list[LayoutDetection]) -> LayoutDetection:
        x0 = min(d.mask.x for d in subs)
        y0 = min(d.mask.y for d in subs)
        x1 = max(d.mask.x + d.mask.width for d in subs)
        y1 = max(d.mask.y + d.mask.height for d in subs)
        pix = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        for d in subs:
            pix[
                d.mask.y - y0 : d.mask.y - y0 + d.mask.height,
                d.mask.x - x0 : d.mask.x - x0 + d.mask.width,
            ] |= d.mask.pixels
        m = LayoutMask(x=x0, y=y0, width=x1 - x0, height=y1 - y0, pixels=pix)
        return LayoutDetection(
            "text",
            score,
            (float(x0), float(y0), float(x1), float(y1)),
            int(np.count_nonzero(pix)),
            m,
            stroke_mask=m,
        )

    # 1. Adjacent vertical CJK columns with separated per-character masks must stay merged
    # (both equal-height and short trailing column).
    col_r = _glyph_grid(0.94, 140, 50, cols=1, rows=6)
    col_l = _glyph_grid(0.93, 96, 50, cols=1, rows=6)
    col_wrap = _wrap_sparse(0.80, [col_r, col_l])
    merged_jp = [d.bbox for d in merge_text_blocks([col_r, col_l, col_wrap]) if d.label == "text"]
    assert merged_jp == [col_wrap.bbox]

    tail_l = _glyph_grid(0.92, 108, 50, cols=1, rows=1)
    tail_wrap = _wrap_sparse(0.80, [col_r, tail_l])
    merged_tail = [
        d.bbox for d in merge_text_blocks([col_r, tail_l, tail_wrap]) if d.label == "text"
    ]
    assert merged_tail == [tail_wrap.bbox]

    # 2. Vertically stacked vertical CJK panels (close 30px vertical gap) must NOT merge along Y.
    v_top = _glyph_grid(0.94, 100, 50, cols=1, rows=5)
    v_bot = _glyph_grid(0.93, 100, int(v_top.bbox[3]) + 30, cols=1, rows=5)
    v_wrap = _wrap_sparse(0.55, [v_top, v_bot])
    merged_vstack = sorted(
        (d.bbox for d in merge_text_blocks([v_top, v_bot, v_wrap]) if d.label == "text"),
        key=lambda b: b[1],
    )
    assert merged_vstack == [v_top.bbox, v_bot.bbox]

    # 3. Side-by-side multi-line horizontal cards with separated glyph masks (both moderate and
    # tight line spacing, close 32px X gap) must NOT merge as vertical columns or same-line splits.
    for line_gap in (16, 8):
        card_l = _glyph_grid(0.94, 50, 100, cols=6, rows=2, gx_gap=6, gy_gap=line_gap)
        card_r = _glyph_grid(
            0.93, int(card_l.bbox[2]) + 32, 100, cols=6, rows=2, gx_gap=6, gy_gap=line_gap
        )
        card_wrap = _wrap_sparse(0.55, [card_l, card_r])
        merged_cards = sorted(
            (d.bbox for d in merge_text_blocks([card_l, card_r, card_wrap]) if d.label == "text"),
            key=lambda b: b[0],
        )
        assert merged_cards == [card_l.bbox, card_r.bbox]

    # 4. Sparse wrapper with genuine uncovered middle-line ink stays kept, while ink belonging
    # to a 3rd kept box merely clipped by the wrapper (< 50% containment) must NOT trigger keep.
    top_line = _glyph_grid(0.90, 50, 100, cols=6, rows=1)
    mid_line = _glyph_grid(0.85, 50, 160, cols=6, rows=1)
    bot_line = _glyph_grid(0.90, 50, 220, cols=6, rows=1)
    mid_wrap = _wrap_sparse(0.85, [top_line, mid_line, bot_line])
    merged_mid = [
        d.bbox for d in merge_text_blocks([top_line, bot_line, mid_wrap]) if d.label == "text"
    ]
    assert merged_mid == [mid_wrap.bbox]

    c1 = _glyph_grid(0.95, 50, 100, cols=6, rows=1)
    c2 = _glyph_grid(0.94, 350, 100, cols=6, rows=1)
    c3 = _glyph_grid(0.94, 550, 100, cols=6, rows=1)
    clip_x1 = int(c3.bbox[0] + (c3.bbox[2] - c3.bbox[0]) * 0.45)
    clip_h = int(c1.bbox[3] - c1.bbox[1])
    clip_pix = np.zeros((clip_h, clip_x1 - 50), dtype=np.uint8)
    for d in (c1, c2, c3):
        ov = d.mask.overlap(50, 100, clip_x1 - 50, clip_h)
        if ov is not None:
            dy, dx, sy, sx = ov
            clip_pix[dy, dx] |= d.mask.pixels[sy, sx]
    clip_m = LayoutMask(50, 100, clip_x1 - 50, clip_h, clip_pix)
    clip_wrap = LayoutDetection(
        "text",
        0.50,
        (50.0, 100.0, float(clip_x1), float(100 + clip_h)),
        int(np.count_nonzero(clip_pix)),
        clip_m,
        stroke_mask=clip_m,
    )
    merged_clip = sorted(
        (d.bbox for d in merge_text_blocks([c1, c2, c3, clip_wrap]) if d.label == "text"),
        key=lambda b: b[0],
    )
    assert merged_clip == [c1.bbox, c2.bbox, c3.bbox]


def test_typography_tilt_orientation_color_and_neural_outline() -> None:
    assert normalize_text_color((20, 31, 24)) == (0, 0, 0)
    assert normalize_text_color((230, 240, 250)) == (255, 255, 255)
    assert normalize_text_color((255, 0, 0)) == (255, 0, 0)

    def make_masked(lw: float, lh: float, deg: float, color: tuple[int, int, int]):
        img = np.full((96, 96, 3), (200, 180, 160), dtype=np.uint8)
        yy, xx = np.mgrid[0:96, 0:96]
        dx = xx + 0.5 - 48.0
        dy = yy + 0.5 - 48.0
        s, c = math.sin(math.radians(deg)), math.cos(math.radians(deg))
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        fg = (np.abs(lx) <= lw * 0.5) & (np.abs(ly) <= lh * 0.5)
        img[fg] = color
        mask = LayoutMask(0, 0, 96, 96, np.where(fg, 255, 0).astype(np.uint8))
        return img, LayoutDetection("text", 1.0, (0.0, 0.0, 96.0, 96.0), int(fg.sum()), mask)

    h_img, h_det = make_masked(52.0, 12.0, 12.0, (24, 80, 160))
    h_typo = infer_typography(h_img, h_det)
    assert h_typo is not None
    assert abs(h_typo.angle_degrees - 12.0) < 1.0
    assert h_typo.color == (24, 80, 160)
    assert h_typo.writing_mode == "horizontal"

    v_img, v_det = make_masked(12.0, 52.0, 9.0, (120, 80, 40))
    v_typo = infer_typography(v_img, v_det)
    assert v_typo is not None
    assert abs(v_typo.angle_degrees - 9.0) < 1.0
    assert v_typo.writing_mode == "vertical"

    # Neural outline width measurement.
    for sw in (2, 3, 5):
        img = np.full((96, 96, 3), (16, 24, 88), dtype=np.uint8)
        comb = np.zeros((96, 96), dtype=np.uint8)
        stroke = np.zeros((96, 96), dtype=np.uint8)
        outline = np.zeros((96, 96), dtype=np.uint8)
        comb[38:58, 20:76] = 255
        stroke[38 + sw : 58 - sw, 20 + sw : 76 - sw] = 255
        outline = np.where((comb != 0) & (stroke == 0), 255, 0).astype(np.uint8)
        img[outline != 0] = (255, 255, 255)
        img[stroke != 0] = (0, 0, 0)
        det = LayoutDetection(
            "text",
            1.0,
            (20.0, 38.0, 76.0, 58.0),
            int(np.count_nonzero(comb)),
            LayoutMask(0, 0, 96, 96, comb),
            stroke_mask=LayoutMask(0, 0, 96, 96, stroke),
            outline_mask=LayoutMask(0, 0, 96, 96, outline),
        )
        typo = infer_typography(img, det)
        assert typo is not None
        assert typo.color == (0, 0, 0)
        assert typo.stroke_color == (255, 255, 255)
        assert typo.stroke_width == float(sw)


def test_ocr_deskew_neighbor_blanking_and_dot_normalization() -> None:
    for text in ("☐ ☐ ☐", "□\n□", "○●●", "● ● ●", "⬛\ufe0f⬛\ufe0f⬛\ufe0f", "・ ●  ・ ●"):
        assert normalize_ocr_text(text) == "…"
    for text in ("待って…", "・・・", "♡♡", "♪♪", "○○…", "☐", "●待って"):
        assert normalize_ocr_text(text) == text

    for deg in (-25.0, 22.0):
        s, c = math.sin(math.radians(deg)), math.cos(math.radians(deg))
        cx, cy = 73.0, 49.0
        paper = (211, 182, 157)
        yy, xx = np.mgrid[0:100, 0:120]
        dx, dy = xx + 0.5 - cx, yy + 0.5 - cy
        u, v = dx * c + dy * s, dy * c - dx * s
        src = np.full((100, 120, 3), paper, dtype=np.uint8)
        src[(np.abs(u) < 18.0) & (np.abs(v) < 2.0)] = (8, 8, 8)
        pts = [
            [cx + ux * c - vy * s, cy + ux * s + vy * c]
            for ux, vy in ((-20, -4), (20, -4), (20, 4), (-20, 4))
        ]
        win = CropWindow.from_points(120, 100, pts)
        assert win is not None
        upright = np.asarray(win.crop(src, 0, []))
        for x in range(5, 35):
            assert upright[4, x, 0] < 40
            assert tuple(int(v) for v in upright[0, x]) == paper

    # Rotated geometry keeps tall center glyph.
    det = _box_det("text", 0.9, (10.0, 20.0, 110.0, 60.0))
    pts = rotated_rectangle_points(det, 15.0)
    assert len(pts) == 4


def test_inpainting_flat_fill_crossing_rule_halo_and_tiling() -> None:
    # Uniform bubble fills with 0 inference calls.
    img = np.full((96, 96, 3), (240, 241, 242), dtype=np.uint8)
    mask = np.zeros((96, 96), dtype=np.uint8)
    img[40:56, 32:64] = (20, 20, 20)
    mask[40:56, 32:64] = 255
    calls = 0

    def fail_inf(c: np.ndarray, m: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return c

    out = inpaint_tiled(
        img,
        mask,
        [_rect_region(0, 0, 96, 96)],
        LAMA_TILE_CONTEXT,
        lambda w, h: None,
        fail_inf,
    )
    assert calls == 0
    assert np.all(out == np.array([240, 241, 242], dtype=np.uint8))

    # Exterior halo ring-6 edits apply inside ring6, not 8px out.
    bg = np.array([20, 40, 60], dtype=np.uint8)
    img2 = np.broadcast_to(bg, (64, 64, 3)).copy()
    mask2 = np.zeros((64, 64), dtype=np.uint8)
    mask2[24:36, 24:36] = 255

    def halo_inf(tile: np.ndarray, _m: np.ndarray) -> np.ndarray:
        res = tile.copy()
        res[28, 28] = (10, 20, 30)
        res[28, 21] = (200, 200, 200)
        res[28, 16] = (250, 0, 0)
        return res

    out2 = inpaint_tiled(img2, mask2, [], LAMA_TILE_CONTEXT, lambda w, h: None, halo_inf)
    assert tuple(out2[28, 28]) == (10, 20, 30)
    assert tuple(out2[28, 21]) == (200, 200, 200)
    assert tuple(out2[28, 16]) == (20, 40, 60)

    # Oversized mask splits into 2 tiles bounded by TILE_SIZE + 2*context.
    big_mask = np.zeros((300, 1000), dtype=np.uint8)
    big_mask[100:120, 50:850] = 255
    _, tiles = inpaint_tiles(big_mask, LAMA_TILE_CONTEXT)
    assert len(tiles) == 2
    for t in tiles:
        assert t.crop[2] - t.crop[0] <= TILE_SIZE + LAMA_TILE_CONTEXT * 2


@pytest.mark.asyncio
async def test_accelerator_gate_prioritizes_ocr_then_detection_then_inpainting() -> None:
    gate = AcceleratorGate()
    await gate.acquire(Stage.DETECTION)
    order: list[Stage] = []

    async def waiter(st: Stage) -> None:
        await gate.acquire(st)
        order.append(st)
        gate.release()

    t_inp = asyncio.create_task(waiter(Stage.INPAINTING))
    t_det = asyncio.create_task(waiter(Stage.DETECTION))
    t_ocr = asyncio.create_task(waiter(Stage.OCR))
    await asyncio.sleep(0)
    gate.release()
    await asyncio.gather(t_inp, t_det, t_ocr)
    assert order == [Stage.OCR, Stage.DETECTION, Stage.INPAINTING]


def test_oom_detection_and_ocr_stroke_noise() -> None:
    assert is_out_of_memory(RuntimeError("CUDA_ERROR_OUT_OF_MEMORY"))
    assert is_out_of_memory(RuntimeError("Error Code 2: OutOfMemory"))
    assert is_out_of_memory(RuntimeError("Failed to allocate memory for requested buffer"))
    assert not is_out_of_memory(RuntimeError("invalid shape"))

    assert is_ocr_stroke_noise("l|I")
    assert is_ocr_stroke_noise("|||")
    assert is_ocr_stroke_noise("l/I")
    assert not is_ocr_stroke_noise("I")
    assert not is_ocr_stroke_noise("Hello")
    assert not is_ocr_stroke_noise("待って")


def test_build_render_scene_and_render_layers_parity() -> None:
    import io
    import json

    from koharu._render import PageRenderer
    from PIL import Image

    from koharu.pipeline.orchestrator import build_render_scene

    renderer = PageRenderer()
    assert renderer.render_layers(json.dumps({"width": 160, "height": 120})) == []

    w, h = 240, 160
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    layout = LayoutDetections(
        w,
        h,
        [
            LayoutDetection(
                "text", 0.92, (140.0, 20.0, 220.0, 70.0), 4000, _full_mask(140, 20, 80, 50)
            ),
            LayoutDetection(
                "text", 0.91, (20.0, 20.0, 100.0, 70.0), 4000, _full_mask(20, 20, 80, 50)
            ),
        ],
    )
    panels = [MangaPanelDetection(0.95, (0.0, 0.0, float(w), float(h)))]
    comic = [ComicTextBubbleDetection(ComicTextBubbleLabel.BUBBLE, 0.9, (10.0, 10.0, 115.0, 85.0))]
    page = postprocess_page(img, combine_detections(img, layout, panels, comic, 0.5))

    # Leave text 0 untranslated to verify `text_index` stays aligned to `scene["texts"]`.
    scene = build_render_scene(page, target_language="en", translations=[None, "Hello!"])
    assert (scene["width"], scene["height"]) == (w, h)
    assert len(scene["panels"]) == 1
    assert len(scene["bubbles"]) == 1
    assert len(scene["texts"]) == 2
    scene_json = json.dumps(scene)

    layers = renderer.render_layers(scene_json)
    assert len(layers) == 1
    layer = layers[0]
    assert layer["text_index"] == 1
    assert layer["font_size"] > 0.0
    assert layer["missing_glyph"] is False

    lw, lh = layer["width"], layer["height"]
    rgba = np.frombuffer(layer["rgba"], dtype=np.uint8).reshape(lh, lw, 4)
    assert np.any(rgba[:, :, 3] > 16)
    assert (
        max(rgba[0, :, 3].max(), rgba[-1, :, 3].max(), rgba[:, 0, 3].max(), rgba[:, -1, 3].max())
        == 0
    )

    # Compositing isolated layers onto the page background must match `render_page`.
    page_rgb = np.asarray(
        Image.open(io.BytesIO(renderer.render_page(img.tobytes(), False, scene_json))).convert(
            "RGB"
        )
    )
    comp = img.astype(np.float64)
    x0, y0 = layer["left"], layer["top"]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(w, x0 + lw), min(h, y0 + lh)
    sub = rgba[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
    alpha = sub[:, :, 3:4].astype(np.float64) / 255.0
    comp[dy0:dy1, dx0:dx1] = comp[dy0:dy1, dx0:dx1] * (1.0 - alpha) + sub[:, :, :3] * alpha
    assert int(np.max(np.abs(page_rgb.astype(np.int16) - np.rint(comp).astype(np.int16)))) <= 2


@pytest.mark.asyncio
async def test_pipeline_detect_page_and_ocr_page_stage_methods() -> None:
    from types import SimpleNamespace

    from PIL import Image

    from koharu.pipeline.orchestrator import Pipeline, PipelineConfig

    img_rgb = np.full((120, 200, 3), 255, dtype=np.uint8)
    pil_img = Image.fromarray(img_rgb, mode="RGB")

    pipe = Pipeline(PipelineConfig(accept_dinov3_license=True))
    pipe._stream = SimpleNamespace(close=lambda: None)  # type: ignore[assignment]
    pipe._det_models = SimpleNamespace(
        layout=SimpleNamespace(
            inference=lambda _im: LayoutDetections(
                200,
                120,
                [
                    LayoutDetection(
                        "text", 0.92, (20.0, 20.0, 80.0, 70.0), 3000, _full_mask(20, 20, 60, 50)
                    )
                ],
            )
        ),
        panels=SimpleNamespace(
            inference=lambda _im, _thr: [MangaPanelDetection(0.95, (0.0, 0.0, 200.0, 120.0))]
        ),
        bubbles=SimpleNamespace(
            inference=lambda _im, _thr: [
                ComicTextBubbleDetection(ComicTextBubbleLabel.BUBBLE, 0.9, (10.0, 10.0, 95.0, 85.0))
            ]
        ),
        close=lambda: None,
    )  # type: ignore[assignment]
    pipe._ocr_model = SimpleNamespace(
        inference=lambda crops: ["テスト" for _ in crops],
        close=lambda: None,
    )  # type: ignore[assignment]
    try:
        page = await pipe.detect_page(pil_img)
        assert page is not None
        assert any(d.label == "text" for d in page.detections)
        ocr_res = await pipe.ocr_page(img_rgb, page)
        assert ocr_res is not None
        targets, texts = ocr_res
        assert len(targets) == 1
        assert texts == ["テスト"]
    finally:
        await pipe.close()

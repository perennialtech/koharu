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


def test_bridge_gate_model_and_wrapper_suppression(monkeypatch: pytest.MonkeyPatch) -> None:
    from koharu.pipeline.bridge_gate import (
        BridgeGateModel,
        _pixel_features,
        suppress_bridge_wrappers,
    )

    # Offline 1-tree gate: drops bridges with dark divider (>0.5) & high bg contrast (>0.3).
    model = BridgeGateModel.from_dict(
        {
            "columns": ["gap_line_dark_max", "bg_rgb_dist_max"],
            "tau_drop": 0.5,
            "lgbm_trees": [
                {
                    "f": [0, -1, 1, -1, -1],
                    "t": [0.5, 0.0, 0.3, 0.0, 0.0],
                    "l": [1, -1, 3, -1, -1],
                    "r": [2, -1, 4, -1, -1],
                    "v": [0.0, 2.0, 0.0, 1.5, -2.5],
                }
            ],
        }
    )
    monkeypatch.setattr(BridgeGateModel, "load_default", classmethod(lambda _cls: model))

    # Synthetic 3-cell stat card (white header + black divider + dark blue value cells)
    img_split = np.full((360, 400, 3), 245, dtype=np.uint8)
    img_split[45:70, 35:190] = (20, 20, 20)
    img_split[130:138, 20:380] = (0, 0, 0)
    img_split[138:320, 20:380] = (30, 45, 130)
    img_split[185:220, 40:150] = (250, 250, 250)
    img_split[185:220, 230:350] = (250, 250, 250)

    c1 = LayoutDetection(
        "text", 0.96, (30.0, 40.0, 195.0, 75.0), 1000, _full_mask(30, 40, 165, 35), check_logit=8.5
    )
    c2 = LayoutDetection(
        "text",
        0.95,
        (35.0, 180.0, 155.0, 225.0),
        1000,
        _full_mask(35, 180, 120, 45),
        check_logit=8.4,
    )
    c3 = LayoutDetection(
        "text",
        0.95,
        (225.0, 180.0, 355.0, 225.0),
        1000,
        _full_mask(225, 180, 130, 45),
        check_logit=8.3,
    )
    wrap_bad = LayoutDetection(
        "text",
        0.44,
        (25.0, 35.0, 360.0, 230.0),
        3000,
        _full_mask(25, 35, 335, 195),
        check_logit=1.2,
    )

    no_logit = [
        LayoutDetection("text", d.score, d.bbox, d.area, d.mask) for d in (c1, c2, c3, wrap_bad)
    ]
    assert len(suppress_bridge_wrappers(img_split, no_logit, model=model)) == 4
    # Mixed child check_logit=None still gates wrapper with check_logit.
    assert len(suppress_bridge_wrappers(img_split, [*no_logit[:3], wrap_bad], model=model)) == 3
    assert len(suppress_bridge_wrappers(img_split, [c1, c2, c3, wrap_bad], model=model)) == 3
    assert (
        len(
            [
                d
                for d in postprocess_page(img_split, [c1, c2, c3, wrap_bad]).detections
                if d.label == "text"
            ]
        )
        == 3
    )
    assert len(suppress_bridge_wrappers(img_split, [c1, c2], model=model, tau=1.0)) == 2

    # Cohesive 2-line paragraph with gap > 0.6*line_h (30px > 21px) so model.predict_proba runs.
    img_para = np.full((360, 400, 3), 250, dtype=np.uint8)
    img_para[90:115, 80:280] = (20, 20, 20)
    img_para[155:180, 80:280] = (20, 20, 20)
    p1 = LayoutDetection(
        "text", 0.86, (75.0, 85.0, 285.0, 120.0), 1000, _full_mask(75, 85, 210, 35), check_logit=8.0
    )
    p2 = LayoutDetection(
        "text",
        0.87,
        (75.0, 150.0, 285.0, 185.0),
        1000,
        _full_mask(75, 150, 210, 35),
        check_logit=8.1,
    )
    wrap_good = LayoutDetection(
        "text",
        0.96,
        (72.0, 82.0, 288.0, 188.0),
        2000,
        _full_mask(72, 82, 216, 106),
        check_logit=9.4,
    )
    assert len(suppress_bridge_wrappers(img_para, [p1, p2, wrap_good], model=model)) == 3
    assert len(suppress_bridge_wrappers(img_para, [p1, p2, wrap_good], model=model, tau=1.0)) == 2
    assert (
        len(
            [
                d
                for d in postprocess_page(img_para, [p1, p2, wrap_good]).detections
                if d.label == "text"
            ]
        )
        == 1
    )

    # Regression 1: unresized crop in 0.99<=sc<=1.01 band (width=1290) keeps exact alignment.
    wide = np.full((420, 1290, 3), 245, dtype=np.uint8)
    wide[:, 1020:1025] = 0
    pf_wide = _pixel_features(
        wide,
        (50.0, 50.0, 1240.0, 360.0),
        [(60.0, 60.0, 1010.0, 350.0), (1035.0, 60.0, 1230.0, 350.0)],
    )
    assert pf_wide["gap_line_dark_max"] > 0.9

    # Regression 2: out-of-bounds empty crop returns zeroed pixel features cleanly.
    pf_oob = _pixel_features(
        img_split,
        (900.0, 900.0, 1100.0, 1100.0),
        [(910.0, 910.0, 980.0, 980.0), (1010.0, 910.0, 1090.0, 980.0)],
    )
    assert pf_oob["gap_line_dark_max"] == 0.0

    # Regression 3: mask-first bubble containment (bubble bbox covers both lines, mask only line 1).
    bmask = np.zeros((200, 300), dtype=np.uint8)
    bmask[0:60, :] = 255
    bub = LayoutDetection(
        "bubble",
        0.9,
        (50.0, 40.0, 350.0, 240.0),
        int(bmask.sum() // 255),
        LayoutMask(50, 40, 300, 200, bmask),
    )
    l1 = LayoutDetection(
        "text", 0.95, (70.0, 45.0, 230.0, 80.0), 1000, _full_mask(70, 45, 160, 35), check_logit=8.5
    )
    l2 = LayoutDetection(
        "text", 0.95, (70.0, 90.0, 230.0, 125.0), 1000, _full_mask(70, 90, 160, 35), check_logit=8.5
    )
    lw = LayoutDetection(
        "text", 0.45, (65.0, 40.0, 235.0, 130.0), 2000, _full_mask(65, 40, 170, 90), check_logit=1.0
    )
    assert len(suppress_bridge_wrappers(img_split, [bub, l1, l2, lw], model=model, tau=1.0)) == 3


@pytest.mark.asyncio
async def test_mega_block_sub_crop_ocr_fallback() -> None:
    from types import SimpleNamespace

    from koharu.pipeline.ocr import _needs_sub_crop_ocr, join_sub_ocr_texts, prepare_ocr_targets
    from koharu.pipeline.orchestrator import Pipeline, PipelineConfig

    assert not _needs_sub_crop_ocr(300, 400)
    assert not _needs_sub_crop_ocr(680, 680)
    assert _needs_sub_crop_ocr(1000, 1000)
    assert _needs_sub_crop_ocr(200, 2800)
    assert join_sub_ocr_texts(["Line 1 ", "   ", "•••"]) == "Line 1\n…"

    # Normal-sized merged block (< 1024 patches) keeps single-crop OCR unchanged.
    small_img = np.full((300, 300, 3), 245, dtype=np.uint8)
    s1 = LayoutDetection("text", 0.95, (20.0, 20.0, 200.0, 60.0), 1000, _full_mask(20, 20, 180, 40))
    s2 = LayoutDetection(
        "text", 0.94, (20.0, 70.0, 200.0, 110.0), 1000, _full_mask(20, 70, 180, 40)
    )
    small_page = postprocess_page(small_img, [s1, s2])
    small_targets = prepare_ocr_targets(small_img, small_page)
    assert len(small_targets) == 1
    assert small_targets[0].sub_crops == ()

    # Oversized merged mega-block (1000x1000 -> scale 0.512 < 0.75) with wrapper + 2 disjoint
    # children (+ a near-duplicate of child 1) prepares 2 reading-ordered crisp child sub_crops.
    big_img = np.full((1100, 1100, 3), 245, dtype=np.uint8)
    big_img[100:220, 80:460] = (15, 15, 15)
    big_img[820:960, 600:1020] = (15, 15, 15)
    c_top = LayoutDetection(
        "text", 0.95, (70.0, 90.0, 470.0, 230.0), 5000, _full_mask(70, 90, 400, 140)
    )
    c_top_dup = LayoutDetection(
        "text", 0.70, (72.0, 92.0, 468.0, 228.0), 4800, _full_mask(72, 92, 396, 136)
    )
    c_bot = LayoutDetection(
        "text", 0.94, (590.0, 810.0, 1030.0, 970.0), 5000, _full_mask(590, 810, 440, 160)
    )
    mega_wrap = LayoutDetection(
        "text", 0.88, (50.0, 50.0, 1050.0, 1050.0), 10000, _full_mask(50, 50, 1000, 1000)
    )
    big_page = postprocess_page(big_img, [c_bot, mega_wrap, c_top_dup, c_top])
    text_dets = [d for d in big_page.detections if d.label == "text"]
    assert len(text_dets) == 1
    assert [sd.bbox for sd in text_dets[0].sub_detections] == [c_top.bbox, c_bot.bbox]

    big_targets = prepare_ocr_targets(big_img, big_page)
    assert len(big_targets) == 1
    assert len(big_targets[0].sub_crops) == 2
    assert big_targets[0].sub_crops[0].size == (400, 140)
    assert big_targets[0].sub_crops[1].size == (440, 160)

    # Pipeline.ocr_page dispatches the 2 child crops in one batched call and joins with "\n".
    seen_sizes: list[tuple[int, int]] = []
    pipe = Pipeline(PipelineConfig(accept_dinov3_license=True))
    pipe._stream = SimpleNamespace(close=lambda: None)  # type: ignore[assignment]
    pipe._ocr_model = SimpleNamespace(
        inference=lambda crops: (
            seen_sizes.extend(c.size for c in crops) or ["첫 번째 줄", "두 번째 줄"]
        ),
        close=lambda: None,
    )  # type: ignore[assignment]
    try:
        res = await pipe.ocr_page(big_img, big_page)
        assert res is not None
        targets, texts = res
        assert len(targets) == 1
        assert seen_sizes == [(400, 140), (440, 160)]
        assert texts == ["첫 번째 줄\n두 번째 줄"]
    finally:
        await pipe.close()

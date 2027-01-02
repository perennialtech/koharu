"""Unit tests for Torch-free ML models and preprocessing/postprocessing."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest
from PIL import Image

from koharu.models.bubbles import ComicTextBubbleLabel, postprocess_bubbles, preprocess_bubbles
from koharu.models.hayai_ocr import (
    DOWNSCALE,
    MAX_CAP,
    MAX_NEW_TOKENS,
    MAX_PATCH_SIDE,
    MIN_CAP,
    PATCH_SIZE,
    TEXT_ROPE_OFFSET,
    HayaiTokenizer,
    aa_bilinear_weights,
    bayes_mbr_select,
    budget,
    build_prefill_mask,
    detect_repetition_loop,
    select_cap,
    target_size,
)
from koharu.models.lama_halo import crop_size, signed_distance
from koharu.models.layout3 import (
    ChooseRule,
    Layout3Thresholds,
    LayoutDetection,
    LayoutDetections,
    LayoutMask,
    ModelHyperparams,
    choose_and_filter,
    compute_vertical_windows,
    decode_half,
    encode_half,
    merge_vertical_window_detections,
    select_bucket,
)
from koharu.models.panels import decode_panels, preprocess_panel
from koharu.runtime.hf import DINOV3_LICENSE_URL, require_dinov3_license


def test_never_imports_torch() -> None:
    assert "torch" not in sys.modules


def test_dinov3_license_fails_closed() -> None:
    with pytest.raises(RuntimeError) as exc_info:
        require_dinov3_license(False)
    msg = str(exc_info.value)
    assert DINOV3_LICENSE_URL in msg
    assert "--accept-dinov3-license" in msg
    assert "KOHARU_ACCEPT_DINOV3_LICENSE=1" in msg
    require_dinov3_license(True)


def test_select_bucket_matches_apexm7_pipeline() -> None:
    assert (select_bucket(1080, 770).bucket_h, select_bucket(1080, 770).bucket_w) == (1536, 1088)
    assert (select_bucket(1170, 1654).bucket_h, select_bucket(1170, 1654).bucket_w) == (1088, 1536)
    assert (select_bucket(1000, 1000).bucket_h, select_bucket(1000, 1000).bucket_w) == (1280, 1280)
    assert (select_bucket(2000, 900).bucket_h, select_bucket(2000, 900).bucket_w) == (1536, 768)
    assert (select_bucket(2074, 3840).bucket_h, select_bucket(2074, 3840).bucket_w) == (864, 1536)


def test_bf16_and_fp16_round_trip() -> None:
    vals = np.array([-3.5, -0.125, 0.0, 1.0, 2.25, 42.0], dtype=np.float32)
    for prec in ("bf16", "fp16"):
        enc = encode_half(vals, prec)
        dec = decode_half(enc, prec)
        np.testing.assert_allclose(dec, vals, rtol=1e-2, atol=1e-3)


def test_choose_and_filter_applies_second_chance_nms_and_dialogue_first() -> None:
    cfg = ModelHyperparams(
        vit_scale=0.5625,
        proposals=100,
        bar=0.4,
        rule=ChooseRule(share=0.7, bar=0.4, second_chance=0.2),
        low=-4.0,
    )
    boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [100.0, 100.0, 160.0, 160.0],
            [102.0, 102.0, 158.0, 158.0],
            [200.0, 200.0, 260.0, 260.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.80, 0.70, 0.55, 0.30], dtype=np.float32)
    kinds = np.array([1, 0, 0, 1], dtype=np.int64)
    check = np.array([2.0, 0.0, 0.0, 3.0], dtype=np.float32)

    sel = choose_and_filter(cfg, boxes, scores, kinds, check, Layout3Thresholds())
    assert sel.n_text == 1
    assert [p.index for p in sel.proposals] == [1, 0, 3]
    assert [p.is_text for p in sel.proposals] == [True, False, False]
    assert [p.check_logit for p in sel.proposals] == pytest.approx([0.0, 2.0, 3.0])


def test_panel_decode_and_preprocess() -> None:
    img = Image.new("RGBA", (120, 80), (40, 80, 120, 128))
    np.testing.assert_array_equal(preprocess_panel(img), preprocess_panel(img.convert("RGB")))

    dets = np.zeros((300, 4), dtype=np.float32)
    labels = np.full((300, 5), -10.0, dtype=np.float32)
    labels[0, 0] = 5.0
    dets[0] = [0.5, 0.5, 0.4, 0.4]
    labels[1, 1] = 0.5
    dets[1] = [0.25, 0.5, 0.5, 1.0]
    labels[2, 1] = 3.0
    dets[2] = [0.75, 0.5, 0.5, 1.0]

    out = decode_panels(dets, labels, 100, 200, 0.45)
    assert len(out) == 2
    assert out[0].score > out[1].score
    assert out[0].bbox == (50.0, 0.0, 100.0, 200.0)
    assert out[1].bbox == (0.0, 0.0, 50.0, 200.0)


def test_bubbles_preprocess_and_postprocess() -> None:
    img = Image.new("RGBA", (200, 150), (10, 20, 30, 50))
    np.testing.assert_array_equal(preprocess_bubbles(img), preprocess_bubbles(img.convert("RGB")))

    logits = np.full((300, 3), -10.0, dtype=np.float32)
    boxes = np.zeros((300, 4), dtype=np.float32)
    logits[5, 0] = 4.0
    boxes[5] = [0.5, 0.5, 0.5, 0.5]
    dets = postprocess_bubbles(logits, boxes, 100, 200, 0.5)
    assert len(dets) == 1
    assert dets[0].label == ComicTextBubbleLabel.BUBBLE
    assert dets[0].bbox == (25.0, 50.0, 75.0, 150.0)


def test_hayai_v28_auto_budget_and_rope_clamp() -> None:
    crops = [
        (32, 32, 128, 128, 128),
        (150, 50, 192, 384, 128),
        (200, 60, 192, 384, 128),
        (64, 180, 192, 128, 368),
        (60, 200, 192, 128, 384),
        (300, 80, 256, 480, 128),
        (400, 100, 256, 512, 128),
        (408, 376, 384, 320, 304),
        (120, 900, 384, 112, 848),
        (900, 120, 256, 672, 96),
        (700, 300, 512, 544, 240),
        (1024, 1024, 512, 352, 352),
        (2000, 2000, 512, 352, 352),
    ]
    for h, w, expected_b, exp_h, exp_w in crops:
        picked = budget(h, w)
        assert picked == expected_b, f"{h}x{w}: got {picked}"
        assert target_size(h, w, picked) == (exp_h, exp_w), f"{h}x{w}"

    # Extreme aspect-ratio banners must never let merged vision RoPE coords collide with
    # TEXT_ROPE_OFFSET (64.0): max merged side <= 64 (coords 0..63 < 64.0).
    assert target_size(75, 1637, 1024) == (96, 2048)
    assert target_size(40, 2400, 512) == (48, 2048)
    assert target_size(100, 2500, 768) == (96, 2048)
    for h, w in ((75, 1637), (1637, 75), (40, 2400), (2400, 40), (16, 4000)):
        for lim in (512, 768, 1024):
            th, tw = target_size(h, w, lim)
            ph, pw = th // PATCH_SIZE, tw // PATCH_SIZE
            assert ph <= MAX_PATCH_SIDE and pw <= MAX_PATCH_SIDE, f"{h}x{w}@{lim}: {ph}x{pw}"
            assert ph * pw <= lim, f"{h}x{w}@{lim}: {ph * pw}"
            mh = (ph + DOWNSCALE - 1) // DOWNSCALE
            mw = (pw + DOWNSCALE - 1) // DOWNSCALE
            assert max(mh, mw) <= int(TEXT_ROPE_OFFSET), f"{h}x{w}@{lim}: merged {mh}x{mw}"


def test_hayai_tokenizer_furigana_mbr_and_cap() -> None:
    tok = HayaiTokenizer(
        {
            "model": {"type": "BPE", "vocab": {"Ġ": 0, "ã": 1, "ģ": 2, "Ĥ": 3, "[UNK]": 4}},
            "decoder": {"type": "ByteLevel"},
            "added_tokens": [
                {"id": 4, "content": "[UNK]", "special": True},
                {"id": 5, "content": "<bos>", "special": True},
                {"id": 6, "content": "<eos>", "special": True},
                {"id": 7, "content": "<pad>", "special": True},
                {"id": 8, "content": "<furigana>", "special": True},
                {"id": 9, "content": "<ruby>", "special": False},
                {"id": 10, "content": "<rt>", "special": False},
                {"id": 11, "content": "</rt>", "special": False},
                {"id": 12, "content": "</ruby>", "special": False},
            ],
        }
    )
    assert tok.furigana_token_id == 8
    assert tok.decode([5, 0, 1, 2, 3, 4, 6, 7]) == " あ"
    assert tok.decode([8, 9, 1, 2, 3, 10, 1, 2, 3, 11, 12, 6]) == "<ruby>あ<rt>あ</rt></ruby>"
    assert tok.decode([1]) == "\ufffd"
    with pytest.raises(ValueError):
        tok.decode([13])

    # Bayesian MBR consensus picks majority high-confidence string over a low-confidence outlier.
    winner, tier = bayes_mbr_select(
        [
            ("hello", 192, {"min_logp": -0.6, "mean_logp": -0.3, "sum_logp": -1.5}),
            ("hello!", 256, {"min_logp": -0.05, "mean_logp": -0.02, "sum_logp": -0.1}),
            ("hello!", 512, {"min_logp": -0.04, "mean_logp": -0.01, "sum_logp": -0.08}),
        ]
    )
    assert winner == "hello!" and tier == 512

    assert detect_repetition_loop([42] * 15) is None
    assert detect_repetition_loop([101, 202] * 10) is None
    assert detect_repetition_loop([7, 8, 9] + [101, 202] * 11) == 5
    assert detect_repetition_loop([5] + [99] * 16) == 4
    assert detect_repetition_loop([1, 2] + [10, 11, 12, 13, 14, 15] * 7) == 8

    for m in (1, 16, 64, 65, 128, 256, 257, 512):
        cap = select_cap(m)
        assert MIN_CAP <= cap <= MAX_CAP
        assert m + MAX_NEW_TOKENS <= cap

    mask = build_prefill_mask([(2, 2), (1, 2)], 4, 8)
    assert mask[0, 0, 4, 4] == 0.0
    assert math.isinf(mask[0, 0, 0, 4]) and mask[0, 0, 0, 4] < 0
    assert mask[1, 0, 4, 0] == 0.0 and mask[1, 0, 4, 4] == 0.0
    assert math.isinf(mask[1, 0, 4, 2]) and mask[1, 0, 4, 2] < 0

    w16 = aa_bilinear_weights(16, 16)
    np.testing.assert_allclose(w16, np.eye(16), atol=1e-6)
    for out_sz in (1, 4, 8, 12, 20, 32):
        np.testing.assert_allclose(aa_bilinear_weights(16, out_sz).sum(axis=1), 1.0, atol=1e-5)


def test_lama_signed_distance_and_crop_size() -> None:
    mask = np.zeros((5, 5), dtype=np.float32)
    mask[2, 2] = 1.0
    sd = signed_distance(mask)
    assert abs(float(sd[2, 2]) - 1.0 / 64.0) < 1e-6
    assert abs(float(sd[1, 2]) - (-1.0 / 64.0)) < 1e-6
    assert abs(float(sd[1, 1]) - (-math.sqrt(2.0) / 64.0)) < 1e-6
    assert abs(float(sd[0, 0]) - (-math.sqrt(8.0) / 64.0)) < 1e-6

    np.testing.assert_array_equal(signed_distance(np.zeros((3, 3), dtype=np.float32)), -1.0)
    np.testing.assert_array_equal(signed_distance(np.ones((3, 3), dtype=np.float32)), 1.0)

    assert crop_size(200, 200) == (512, 512)
    assert crop_size(500, 700) == (512, 768)
    assert crop_size(700, 500) == (768, 512)
    assert crop_size(700, 700) == (768, 768)
    assert crop_size(800, 500) is None


def test_vertical_window_slicing_and_merge() -> None:
    from PIL import Image

    from koharu.models.layout3 import KoharuLayout3, Layout3Thresholds

    # Empty image validation and narrow strips where win_h >= orig_h.
    with pytest.raises(ValueError, match="empty image"):
        compute_vertical_windows(0, 400)
    with pytest.raises(ValueError, match="empty image"):
        compute_vertical_windows(400, 0)
    assert compute_vertical_windows(500, 100) == [(0, 500)]

    # Normal pages (AR <= 2.5) stay single-window bit-identical.
    assert compute_vertical_windows(1500, 1000) == [(0, 1500)]
    assert compute_vertical_windows(2500, 1000) == [(0, 2500)]

    # Tall strips (AR > 2.5) produce uniformly spaced overlapping 2:1 windows covering [0, orig_h].
    wins = compute_vertical_windows(2000, 400)
    assert wins == [(0, 800), (400, 1200), (800, 1600), (1200, 2000)]

    # Stride-boundary heights avoid 1-pixel duplicate trailing windows.
    wins_edge = compute_vertical_windows(2641, 800)
    assert len(wins_edge) == 3
    assert wins_edge[0] == (0, 1600) and wins_edge[-1] == (1041, 2641)
    assert wins_edge[1][0] > 400 and wins_edge[2][0] - wins_edge[1][0] > 400

    def _det(
        label: str,
        score: float,
        bbox: tuple[float, float, float, float],
        check_logit: float | None = None,
    ) -> LayoutDetection:
        x0, y0, x1, y1 = (int(v) for v in bbox)
        px = np.full((max(1, y1 - y0), max(1, x1 - x0)), 255, dtype=np.uint8)
        m = LayoutMask(x=x0, y=y0, width=px.shape[1], height=px.shape[0], pixels=px)
        return LayoutDetection(
            label=label,
            score=score,
            bbox=bbox,
            area=int(px.size),
            mask=m,
            stroke_mask=m,
            outline_mask=m,
            check_logit=check_logit,
        )

    # Window 0 [0, 800), Window 1 [520, 1320) on a 400x1320 strip.
    # 1) Normal overlap duplicate at y=[600, 660]: keep higher-score W1 copy with shifted masks.
    # 2) Box clipped at W0 bottom edge y=[720, 800] vs full W1 y=[200, 310] -> [720, 830]:
    #    unclipped W1 must suppress clipped W0 even if W0 has higher score.
    # 3) Giant SFX spanning the full overlap: W0 [480, 800] + W1 [0, 340] -> [520, 860]
    #    stitches into [480, 860] with unioned mask/stroke_mask/outline_mask.
    w0 = LayoutDetections(
        400,
        800,
        [
            _det("text", 0.85, (20.0, 600.0, 120.0, 660.0), check_logit=4.0),
            _det("text", 0.99, (150.0, 720.0, 250.0, 800.0), check_logit=5.0),
            _det("onomatopoeia", 0.88, (300.0, 480.0, 360.0, 800.0), check_logit=6.2),
        ],
    )
    w1 = LayoutDetections(
        400,
        800,
        [
            _det("text", 0.95, (20.0, 80.0, 120.0, 140.0), check_logit=7.5),
            _det("text", 0.90, (150.0, 200.0, 250.0, 310.0), check_logit=None),
            _det("onomatopoeia", 0.91, (300.0, 0.0, 360.0, 340.0), check_logit=8.1),
        ],
    )
    merged = merge_vertical_window_detections(400, 1320, [(0, 800, w0), (520, 1320, w1)])
    assert len(merged.detections) == 3
    assert [d.label for d in merged.detections] == ["text", "text", "onomatopoeia"]
    assert merged.detections[0].check_logit == pytest.approx(7.5)
    assert merged.detections[1].check_logit is None
    assert merged.detections[2].check_logit == pytest.approx(8.1)
    assert merged.detections[0].bbox == (20.0, 600.0, 120.0, 660.0)
    assert merged.detections[0].score == pytest.approx(0.95)
    assert merged.detections[0].mask.y == 600
    assert merged.detections[0].outline_mask is not None
    assert merged.detections[0].outline_mask.y == 600
    assert merged.detections[1].bbox == (150.0, 720.0, 250.0, 830.0)
    assert merged.detections[1].score == pytest.approx(0.90)
    assert merged.detections[2].bbox == (300.0, 480.0, 360.0, 860.0)
    assert merged.detections[2].area == 60 * 380
    assert merged.detections[2].mask.y == 480 and merged.detections[2].mask.height == 380
    assert merged.detections[2].stroke_mask is not None
    assert merged.detections[2].stroke_mask.y == 480
    assert merged.detections[2].outline_mask is not None
    assert merged.detections[2].outline_mask.height == 380

    # Regression 1: two legitimately coexisting overlapping boxes near the overlap band must NOT
    # falsely stitch their covered clipped halves into a truncated box that suppresses both.
    w0_ov = LayoutDetections(
        400,
        800,
        [
            _det("onomatopoeia", 0.80, (100.0, 480.0, 200.0, 680.0)),  # Box A unclipped
            _det("onomatopoeia", 0.90, (100.0, 530.0, 200.0, 800.0)),  # Box B clipped_bottom
        ],
    )
    w1_ov = LayoutDetections(
        400,
        800,
        [
            _det("onomatopoeia", 0.90, (100.0, 0.0, 200.0, 160.0)),  # Box A clipped_top [520,680]
            _det("onomatopoeia", 0.80, (100.0, 10.0, 200.0, 330.0)),  # Box B unclipped [530,850]
        ],
    )
    merged_ov = merge_vertical_window_detections(400, 1320, [(0, 800, w0_ov), (520, 1320, w1_ov)])
    assert [d.bbox for d in merged_ov.detections] == [
        (100.0, 480.0, 200.0, 680.0),
        (100.0, 530.0, 200.0, 850.0),
    ]

    # Regression 2: tall SFX spanning 4 windows [350, 1650] chains cleanly into 1 box.
    # Also verify a 3-window span [450, 1450] (unclipped top in w1, clipped fragment in w0/w3)
    # chains w1+w2 and suppresses redundant fragments from w0 and w3.
    w_chain = [
        (
            0,
            800,
            LayoutDetections(
                400,
                800,
                [
                    _det("onomatopoeia", 0.85, (50.0, 350.0, 120.0, 800.0)),
                    _det("onomatopoeia", 0.82, (220.0, 450.0, 290.0, 800.0)),
                ],
            ),
        ),
        (
            400,
            1200,
            LayoutDetections(
                400,
                800,
                [
                    _det("onomatopoeia", 0.86, (50.0, 0.0, 120.0, 800.0)),
                    _det("onomatopoeia", 0.87, (220.0, 50.0, 290.0, 800.0)),
                ],
            ),
        ),
        (
            800,
            1600,
            LayoutDetections(
                400,
                800,
                [
                    _det("onomatopoeia", 0.88, (50.0, 0.0, 120.0, 800.0)),
                    _det("onomatopoeia", 0.89, (220.0, 0.0, 290.0, 650.0)),
                ],
            ),
        ),
        (
            1200,
            2000,
            LayoutDetections(
                400,
                800,
                [
                    _det("onomatopoeia", 0.90, (50.0, 0.0, 120.0, 450.0)),
                    _det("onomatopoeia", 0.95, (220.0, 0.0, 290.0, 250.0)),
                ],
            ),
        ),
    ]
    merged_chain = merge_vertical_window_detections(400, 2000, w_chain)
    assert [d.bbox for d in merged_chain.detections] == [
        (50.0, 350.0, 120.0, 1650.0),
        (220.0, 450.0, 290.0, 1450.0),
    ]
    assert merged_chain.detections[0].area == 70 * 1300
    assert merged_chain.detections[1].area == 70 * 1000

    # Regression 3: a large unclipped SFX in the same or neighboring window must NOT suppress
    # a dialogue `text` box near a cut edge via clipped containment.
    w0_xl = LayoutDetections(
        400,
        800,
        [
            _det("onomatopoeia", 0.95, (50.0, 200.0, 350.0, 790.0)),
            _det("text", 0.85, (120.0, 750.0, 220.0, 798.0)),
        ],
    )
    w1_xl = LayoutDetections(
        400,
        800,
        [_det("onomatopoeia", 0.96, (50.0, 180.0, 350.0, 400.0))],
    )
    merged_xl = merge_vertical_window_detections(400, 1320, [(0, 800, w0_xl), (520, 1320, w1_xl)])
    assert any(
        d.label == "text" and d.bbox == (120.0, 750.0, 220.0, 798.0) for d in merged_xl.detections
    )

    # Dispatch check: KoharuLayout3.inference calls single-window path on AR <= 2.5 and
    # multi-window slicing on AR > 2.5, converting non-RGB inputs cleanly.
    seen_shapes: list[tuple[int, int, str]] = []
    stub = object.__new__(KoharuLayout3)

    def _fake_single(rgb_img: Image.Image, thresholds: object = None) -> LayoutDetections:
        seen_shapes.append((rgb_img.width, rgb_img.height, rgb_img.mode))
        return LayoutDetections(rgb_img.width, rgb_img.height, [])

    stub._inference_single = _fake_single  # type: ignore[method-assign]
    th = Layout3Thresholds(text=0.4)
    res_norm = stub.inference(Image.new("RGBA", (400, 800)), thresholds=th)
    assert (res_norm.image_width, res_norm.image_height) == (400, 800)
    assert seen_shapes == [(400, 800, "RGBA")]

    seen_shapes.clear()
    res_tall = stub.inference(Image.new("L", (400, 1320)), thresholds=th)
    assert (res_tall.image_width, res_tall.image_height) == (400, 1320)
    assert seen_shapes == [(400, 800, "RGB"), (400, 800, "RGB")]

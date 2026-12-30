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
    ModelHyperparams,
    choose_and_filter,
    decode_half,
    encode_half,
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


def test_hayai_v2_multi_tier_budget() -> None:
    crops = [
        (32, 32, 128, 128, 128),
        (150, 50, 128, 288, 96),
        (200, 60, 192, 384, 128),
        (64, 180, 192, 128, 368),
        (60, 200, 256, 144, 448),
        (300, 80, 256, 480, 128),
        (400, 100, 384, 608, 160),
        (408, 376, 512, 368, 352),
        (120, 900, 512, 128, 960),
        (900, 120, 512, 960, 128),
        (700, 300, 768, 672, 288),
        (402, 684, 1024, 384, 656),
        (1024, 1024, 1024, 512, 512),
        (2000, 2000, 1024, 512, 512),
    ]
    for h, w, expected_b, exp_h, exp_w in crops:
        picked = budget(h, w)
        assert picked == expected_b, f"{h}x{w}"
        assert target_size(h, w, picked) == (exp_h, exp_w), f"{h}x{w}"

    # Extreme aspect-ratio banners must never let merged vision RoPE coords collide with
    # TEXT_ROPE_OFFSET (64.0): max merged side <= 64 (coords 0..63 < 64.0).
    assert target_size(75, 1637, 1024) == (96, 2048)
    assert target_size(40, 2400, 512) == (48, 2048)
    assert budget(100, 2500) == 768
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


def test_hayai_tokenizer_loop_breaker_and_cap() -> None:
    tok = HayaiTokenizer(
        {
            "model": {"type": "BPE", "vocab": {"Ġ": 0, "ã": 1, "ģ": 2, "Ĥ": 3, "[UNK]": 4}},
            "decoder": {"type": "ByteLevel"},
            "added_tokens": [
                {"id": 4, "content": "[UNK]", "special": True},
                {"id": 5, "content": "<bos>", "special": True},
                {"id": 6, "content": "<eos>", "special": True},
                {"id": 7, "content": "<pad>", "special": True},
            ],
        }
    )
    assert tok.decode([5, 0, 1, 2, 3, 4, 6, 7]) == " あ"
    assert tok.decode([1]) == "\ufffd"
    with pytest.raises(ValueError):
        tok.decode([8])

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

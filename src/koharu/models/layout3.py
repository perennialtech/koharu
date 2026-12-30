"""Manga lettering detection & stroke/outline segmentation with `koharu-layout-3` (`apexM7`).

Uses a 2-profile (portrait/landscape) `ink_coarse` TensorRT-RTX session and GPU-resident
NVRTC kernels for 8-strip upsampling, box projection, and `ink_prior` packing.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from PIL import Image

from koharu.runtime.hf import (
    HuggingFaceFile,
    require_dinov3_license,
    tensorrt_cache_dir,
)
from koharu.runtime.kernels import get_layout3_kernels
from koharu.runtime.trt import DeviceBuffer, ShapeRange, Stream, TrtSession, probe_gpu

logger = logging.getLogger(__name__)

REPO = "perennialtech/koharu-layout-3-onnx"
REV = "0aa70988f6600a034a0502fae866be6a7c9c3558"
BRIDGE_GATE_FILE = HuggingFaceFile(REPO, REV, "bridge_gate_v1.json.gz")


def _hf(tag: str, suffix: str) -> HuggingFaceFile:
    return HuggingFaceFile(REPO, REV, f"{tag}/{suffix}")


BUCKETS_5: tuple[tuple[int, int], ...] = (
    (1536, 1088),
    (1088, 1536),
    (1280, 1280),
    (1536, 768),
    (864, 1536),
)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
LETTERING_NMS_IOU = 0.50
VERTICAL_SLICE_MIN_AR = 2.5
VERTICAL_SLICE_WINDOW_AR = 2.0
VERTICAL_SLICE_MIN_WINDOW_H = 512
VERTICAL_SLICE_OVERLAP_FRAC = 0.35
VERTICAL_SLICE_MIN_OVERLAP_PX = 128
VERTICAL_SLICE_CLIPPED_CONT_THR = 0.70
N_INK_STRIPS = 8
INK_HALO = 8
ROPE_HEAD_DIM = 64
ENC_DIM = 256
LAST_CHANNELS = 192
PROPOSALS = 100

Precision = Literal["bf16", "fp16"]


def encode_half(values: np.ndarray, precision: Precision) -> np.ndarray:
    """Encode float32 array to uint16 bit representation of BF16 or FP16."""
    arr = np.asarray(values, dtype=np.float32)
    if precision == "bf16":
        bits = arr.view(np.uint32)
        rounding = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
        return ((bits + rounding) >> np.uint32(16)).astype(np.uint16)
    return arr.astype(np.float16).view(np.uint16)


def decode_half(bits: np.ndarray, precision: Precision) -> np.ndarray:
    """Decode uint16 bit representation of BF16 or FP16 back to float32."""
    u16 = np.asarray(bits, dtype=np.uint16)
    if precision == "bf16":
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return u16.view(np.float16).astype(np.float32)


_EMPTY_MASK = np.empty((0, 0), dtype=np.uint8)


@dataclass(slots=True)
class LayoutMask:
    """Region-local uint8 binary mask (`0` or `255`) at page offset `(x, y)`."""

    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0
    pixels: np.ndarray = field(default_factory=lambda: _EMPTY_MASK)

    def __post_init__(self) -> None:
        if self.pixels.ndim == 1:
            self.pixels = self.pixels.reshape(self.height, self.width)

    @property
    def is_valid(self) -> bool:
        return self.pixels.shape == (self.height, self.width) and self.width > 0 and self.height > 0

    def overlap(
        self, ox: int, oy: int, width: int, height: int
    ) -> tuple[slice, slice, slice, slice] | None:
        """Return `(dst_y, dst_x, src_y, src_x)` overlapping `[ox, ox+width) x [oy, oy+height)`."""
        if not self.is_valid:
            return None
        x0, y0 = max(self.x, ox), max(self.y, oy)
        x1, y1 = min(self.x + self.width, ox + width), min(self.y + self.height, oy + height)
        if x1 <= x0 or y1 <= y0:
            return None
        return (
            slice(y0 - oy, y1 - oy),
            slice(x0 - ox, x1 - ox),
            slice(y0 - self.y, y1 - self.y),
            slice(x0 - self.x, x1 - self.x),
        )

    def contains(self, x: int, y: int) -> bool:
        lx = x - self.x
        ly = y - self.y
        if lx < 0 or ly < 0 or lx >= self.width or ly >= self.height or not self.is_valid:
            return False
        return bool(self.pixels[ly, lx] != 0)


@dataclass(slots=True)
class LayoutDetection:
    label: str
    score: float
    bbox: tuple[float, float, float, float]
    area: int
    mask: LayoutMask
    stroke_mask: LayoutMask | None = None
    outline_mask: LayoutMask | None = None
    check_logit: float | None = None
    sub_detections: tuple[LayoutDetection, ...] = ()


@dataclass(slots=True)
class LayoutDetections:
    image_width: int
    image_height: int
    detections: list[LayoutDetection]


@dataclass(frozen=True, slots=True)
class Layout3Thresholds:
    text: float = 0.25
    onomatopoeia: float = 0.40


@dataclass(frozen=True, slots=True)
class ChooseRule:
    share: float
    bar: float
    second_chance: float


@dataclass(frozen=True, slots=True)
class ModelHyperparams:
    vit_scale: float
    proposals: int
    bar: float
    rule: ChooseRule
    low: float


@dataclass(frozen=True, slots=True)
class BucketSelection:
    index: int
    bucket_h: int
    bucket_w: int
    fit_h: int
    fit_w: int


def select_bucket(orig_h: int, orig_w: int) -> BucketSelection:
    """Select the static bucket maximizing `fit_h * fit_w`, tie-breaking by smallest bucket."""
    best_key: tuple[int, int] | None = None
    best_sel: BucketSelection | None = None
    for idx, (bh, bw) in enumerate(BUCKETS_5):
        scale = min(bh / orig_h, bw / orig_w)
        fh = max(1, min(bh, round(orig_h * scale)))
        fw = max(1, min(bw, round(orig_w * scale)))
        key = (fh * fw, -(bh * bw))
        if best_key is None or key > best_key:
            best_key = key
            best_sel = BucketSelection(idx, bh, bw, fh, fw)
    assert best_sel is not None
    return best_sel


def vit_grid_for(h: int, w: int, vit_scale: float) -> tuple[int, int, int, int]:
    vh = round(h * vit_scale / 16.0) * 16
    vw = round(w * vit_scale / 16.0) * 16
    return vh, vw, vh // 16, vw // 16


def build_rope_tables(hv: int, wv: int, precision: Precision) -> tuple[np.ndarray, np.ndarray]:
    """Exact replica of `export.py::build_rope_tables` -> `[hv, wv, 64]` uint16."""
    freqs = ROPE_HEAD_DIM // 4
    exps = (np.arange(freqs, dtype=np.float32) * 4.0) / float(ROPE_HEAD_DIM)
    raw_turns = 1.0 / np.power(np.float32(100.0), exps)
    # Upstream rounds `turns` to BF16 before multiplying.
    turns = decode_half(encode_half(raw_turns, "bf16"), "bf16")

    at_y = 2.0 * ((np.arange(hv, dtype=np.float32) + 0.5) / float(hv)) - 1.0
    at_x = 2.0 * ((np.arange(wv, dtype=np.float32) + 0.5) / float(wv)) - 1.0
    two_pi = np.float32(math.tau)
    ang_y = (two_pi * at_y[:, None]) * turns[None, :]  # (hv, 16)
    ang_x = (two_pi * at_x[:, None]) * turns[None, :]  # (wv, 16)

    cy = np.broadcast_to(np.cos(ang_y)[:, None, :], (hv, wv, freqs))
    sy = np.broadcast_to(np.sin(ang_y)[:, None, :], (hv, wv, freqs))
    cx = np.broadcast_to(np.cos(ang_x)[None, :, :], (hv, wv, freqs))
    sx = np.broadcast_to(np.sin(ang_x)[None, :, :], (hv, wv, freqs))

    cos_f = np.concatenate([cy, cx, cy, cx], axis=-1)
    sin_f = np.concatenate([sy, sx, sy, sx], axis=-1)
    return (
        np.ascontiguousarray(encode_half(cos_f, precision)),
        np.ascontiguousarray(encode_half(sin_f, precision)),
    )


def build_enc_place(h32: int, w32: int) -> np.ndarray:
    """Exact replica of `export.py::build_enc_place` -> `[1, h32, w32, 256]` float32."""
    n = ENC_DIM // 4
    omega = 1.0 / np.power(np.float32(10000.0), np.arange(n, dtype=np.float32) / float(n))
    ys = np.arange(h32, dtype=np.float32)[:, None] * omega[None, :]
    xs = np.arange(w32, dtype=np.float32)[:, None] * omega[None, :]
    sy = np.broadcast_to(np.sin(ys)[:, None, :], (h32, w32, n))
    cy = np.broadcast_to(np.cos(ys)[:, None, :], (h32, w32, n))
    sx = np.broadcast_to(np.sin(xs)[None, :, :], (h32, w32, n))
    cx = np.broadcast_to(np.cos(xs)[None, :, :], (h32, w32, n))
    return np.ascontiguousarray(
        np.concatenate([sy, cy, sx, cx], axis=-1)[None, ...], dtype=np.float32
    )


def build_anchor_levels(h32: int, w32: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def _level(level: int, h: int, w: int) -> np.ndarray:
        wh = np.float32(0.05 * (1 << level))
        cy = (np.arange(h, dtype=np.float32) + 0.5) / float(h)
        cx = (np.arange(w, dtype=np.float32) + 0.5) / float(w)
        grid = np.empty((1, h, w, 5), dtype=np.float32)
        cx_g = np.broadcast_to(cx[None, :], (h, w))
        cy_g = np.broadcast_to(cy[:, None], (h, w))
        good = (
            (cx_g > 0.01)
            & (cx_g < 0.99)
            & (cy_g > 0.01)
            & (cy_g < 0.99)
            & (wh > 0.01)
            & (wh < 0.99)
        )
        for idx, val in enumerate(
            (
                cx_g,
                cy_g,
                np.full((h, w), wh, dtype=np.float32),
                np.full((h, w), wh, dtype=np.float32),
            )
        ):
            clamped = np.clip(val, 1e-6, 1.0 - 1e-6)
            logit = np.log(clamped / (1.0 - clamped))
            grid[0, :, :, idx] = np.where(good, logit, 1e4)
        grid[0, :, :, 4] = np.where(good, 1.0, 0.0)
        return np.ascontiguousarray(grid)

    return (
        _level(0, 4 * h32, 4 * w32),
        _level(1, 2 * h32, 2 * w32),
        _level(2, h32, w32),
    )


@dataclass(slots=True)
class BucketTables:
    vh: int
    vw: int
    hv: int
    wv: int
    h32: int
    w32: int
    rope_cos: np.ndarray
    rope_sin: np.ndarray
    enc_place: np.ndarray
    anc0: np.ndarray
    anc1: np.ndarray
    anc2: np.ndarray

    @classmethod
    def build_all(cls, vit_scale: float, precision: Precision) -> list[BucketTables]:
        out: list[BucketTables] = []
        for bh, bw in BUCKETS_5:
            vh, vw, hv, wv = vit_grid_for(bh, bw, vit_scale)
            h32, w32 = bh // 32, bw // 32
            rope_cos, rope_sin = build_rope_tables(hv, wv, precision)
            enc_place = build_enc_place(h32, w32)
            anc0, anc1, anc2 = build_anchor_levels(h32, w32)
            out.append(
                cls(vh, vw, hv, wv, h32, w32, rope_cos, rope_sin, enc_place, anc0, anc1, anc2)
            )
        return out


@dataclass(slots=True)
class PreprocessedPage:
    orig_w: int
    orig_h: int
    bucket: BucketSelection
    x: np.ndarray  # [1, 3, bh, bw] float32
    y_half: np.ndarray  # [1, 3, bh, bw] uint16
    vit_x_half: np.ndarray  # [1, 3, vh, vw] uint16


def preprocess_layout3(
    image: Image.Image, vit_scale: float, precision: Precision
) -> PreprocessedPage:
    orig_w, orig_h = image.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError("cannot segment an empty image")
    bucket = select_bucket(orig_h, orig_w)
    bh, bw, fh, fw = bucket.bucket_h, bucket.bucket_w, bucket.fit_h, bucket.fit_w

    rgb = image if image.mode == "RGB" else image.convert("RGB")
    fit_rgb = (
        rgb if (orig_w, orig_h) == (fw, fh) else rgb.resize((fw, fh), Image.Resampling.BILINEAR)
    )

    padded = Image.new("RGB", (bw, bh), (255, 255, 255))
    padded.paste(fit_rgb, (0, 0))

    vh, vw, _, _ = vit_grid_for(bh, bw, vit_scale)
    vit_rgb = padded.resize((vw, vh), Image.Resampling.BILINEAR)

    lut_f32 = (np.arange(256, dtype=np.float32)[None, :] / 255.0 - MEAN[:, None]) / STD[:, None]
    lut_half = encode_half(lut_f32, precision)

    pad_arr = np.asarray(padded, dtype=np.uint8)
    x = np.empty((1, 3, bh, bw), dtype=np.float32)
    y_half = np.empty((1, 3, bh, bw), dtype=np.uint16)
    for c in range(3):
        ch = pad_arr[:, :, c]
        x[0, c] = lut_f32[c][ch]
        y_half[0, c] = lut_half[c][ch]

    vit_arr = np.asarray(vit_rgb, dtype=np.uint8)
    vit_x_half = np.empty((1, 3, vh, vw), dtype=np.uint16)
    for c in range(3):
        vit_x_half[0, c] = lut_half[c][vit_arr[:, :, c]]

    return PreprocessedPage(
        orig_w=orig_w,
        orig_h=orig_h,
        bucket=bucket,
        x=np.ascontiguousarray(x),
        y_half=np.ascontiguousarray(y_half),
        vit_x_half=np.ascontiguousarray(vit_x_half),
    )


@dataclass(frozen=True, slots=True)
class Proposal:
    index: int
    bbox: tuple[float, float, float, float]
    is_text: bool
    score: float
    check_logit: float | None = None


@dataclass(slots=True)
class SelectedProposals:
    proposals: list[Proposal]
    n_text: int


def _iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(ua + ub - inter, 1e-9)


def _containment_xyxy(
    inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]
) -> float:
    inter = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0])) * max(
        0.0, min(inner[3], outer[3]) - max(inner[1], outer[1])
    )
    if inter <= 0.0:
        return 0.0
    area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return inter / max(area, 1e-9)


def compute_vertical_windows(orig_h: int, orig_w: int) -> list[tuple[int, int]]:
    """Compute overlapping vertical slice windows `[y0, y1)` for tall strips (`AR > 2.5`).

    Normal pages (`orig_h <= orig_w * 2.5`) return a single `[(0, orig_h)]` window so they
    stay bit-identical to whole-page inference.
    """
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError("cannot slice an empty image")
    if orig_h <= orig_w * VERTICAL_SLICE_MIN_AR:
        return [(0, orig_h)]
    win_h = min(orig_h, max(round(orig_w * VERTICAL_SLICE_WINDOW_AR), VERTICAL_SLICE_MIN_WINDOW_H))
    if win_h >= orig_h:
        return [(0, orig_h)]
    overlap = min(
        win_h // 2,
        max(round(win_h * VERTICAL_SLICE_OVERLAP_FRAC), VERTICAL_SLICE_MIN_OVERLAP_PX),
    )
    stride = max(1, win_h - overlap)
    n_windows = math.ceil((orig_h - win_h) / stride) + 1
    span = orig_h - win_h
    windows: list[tuple[int, int]] = []
    for k in range(n_windows):
        y0 = round(k * span / (n_windows - 1))
        windows.append((y0, y0 + win_h))
    return windows


def _shift_mask(mask: LayoutMask | None, dy: int) -> LayoutMask | None:
    if mask is None or not mask.is_valid:
        return mask
    return LayoutMask(
        x=mask.x,
        y=mask.y + dy,
        width=mask.width,
        height=mask.height,
        pixels=mask.pixels,
    )


def _union_masks(a: LayoutMask | None, b: LayoutMask | None) -> tuple[LayoutMask | None, int]:
    a_valid = a is not None and a.is_valid
    b_valid = b is not None and b.is_valid
    if not a_valid:
        if b_valid:
            assert b is not None
            return b, int(np.count_nonzero(b.pixels))
        return None, 0
    if not b_valid:
        assert a is not None
        return a, int(np.count_nonzero(a.pixels))
    assert a is not None and b is not None
    x0 = min(a.x, b.x)
    y0 = min(a.y, b.y)
    x1 = max(a.x + a.width, b.x + b.width)
    y1 = max(a.y + a.height, b.y + b.height)
    w, h = x1 - x0, y1 - y0
    buf = np.zeros((h, w), dtype=np.uint8)
    buf[a.y - y0 : a.y - y0 + a.height, a.x - x0 : a.x - x0 + a.width] |= a.pixels
    buf[b.y - y0 : b.y - y0 + b.height, b.x - x0 : b.x - x0 + b.width] |= b.pixels
    merged, area = _trim_mask(buf, x0, y0)
    if not merged.is_valid:
        return None, 0
    return merged, area


@dataclass(slots=True)
class _WindowCandidate:
    det: LayoutDetection
    clipped_top: bool
    clipped_bottom: bool
    head_win_idx: int
    tail_win_idx: int
    win_indices: frozenset[int]

    @property
    def is_clipped(self) -> bool:
        return self.clipped_top or self.clipped_bottom


def _is_covered_by_unclipped(
    cand: _WindowCandidate, kept_unclipped: list[_WindowCandidate]
) -> bool:
    cb = cand.det.bbox
    for prev in kept_unclipped:
        pb = prev.det.bbox
        if _iou_xyxy(cb, pb) >= LETTERING_NMS_IOU:
            return True
        if (
            cand.is_clipped
            and not prev.is_clipped
            and cand.det.label == prev.det.label
            and not (cand.win_indices & prev.win_indices)
            and _containment_xyxy(cb, pb) >= VERTICAL_SLICE_CLIPPED_CONT_THR
        ):
            return True
    return False


def merge_vertical_window_detections(
    orig_w: int,
    orig_h: int,
    window_results: list[tuple[int, int, LayoutDetections]],
) -> LayoutDetections:
    """Merge detections from overlapping vertical windows back into page coordinates.

    Unclipped detections take priority over cross-window neighbor detections clipped by an
    interior cut edge. Uncovered opposite-edge clipped halves from adjacent windows (for tall
    lettering spanning one or more overlap bands) are chained by unioning boxes and masks.
    """
    candidates: list[_WindowCandidate] = []
    win_bounds: list[tuple[int, int]] = []
    win_margins: list[float] = []
    for win_idx, (y0, y1, res) in enumerate(window_results):
        win_h = y1 - y0
        margin = max(4.0, 0.005 * float(win_h))
        win_bounds.append((y0, y1))
        win_margins.append(margin)
        for det in res.detections:
            bx0, by0, bx1, by1 = det.bbox
            clipped_top = y0 > 0 and by0 <= margin
            clipped_bottom = y1 < orig_h and by1 >= float(win_h) - margin
            shifted_mask = _shift_mask(det.mask, y0) or LayoutMask()
            shifted = LayoutDetection(
                label=det.label,
                score=det.score,
                bbox=(bx0, by0 + float(y0), bx1, by1 + float(y0)),
                area=det.area,
                mask=shifted_mask,
                stroke_mask=_shift_mask(det.stroke_mask, y0),
                outline_mask=_shift_mask(det.outline_mask, y0),
                check_logit=det.check_logit,
            )
            candidates.append(
                _WindowCandidate(
                    det=shifted,
                    clipped_top=clipped_top,
                    clipped_bottom=clipped_bottom,
                    head_win_idx=win_idx,
                    tail_win_idx=win_idx,
                    win_indices=frozenset({win_idx}),
                )
            )

    # Phase 1: Greedy NMS over unclipped detections first so full detections establish
    # coverage before any clipped halves are considered for stitching.
    unclipped = sorted((c for c in candidates if not c.is_clipped), key=lambda c: -c.det.score)
    kept_unclipped: list[_WindowCandidate] = []
    for cand in unclipped:
        cb = cand.det.bbox
        if any(_iou_xyxy(cb, prev.det.bbox) >= LETTERING_NMS_IOU for prev in kept_unclipped):
            continue
        kept_unclipped.append(cand)

    # Phase 2: Drop clipped detections already covered by a kept unclipped detection.
    clipped = sorted(
        (c for c in candidates if c.is_clipped and not _is_covered_by_unclipped(c, kept_unclipped)),
        key=lambda c: (c.head_win_idx, -c.det.score),
    )

    # Phase 3: Iteratively chain uncovered opposite-edge clipped halves across 2+ adjacent windows,
    # requiring both halves to genuinely cross the opposite window's interior cut edge.
    used_clipped: set[int] = set()
    stitched: list[_WindowCandidate] = []
    for i, ci in enumerate(clipped):
        if i in used_clipped or not ci.clipped_bottom:
            continue
        cur = ci
        chain_indices = [i]
        while cur.clipped_bottom:
            best_j = -1
            best_xiou = 0.0
            bi = cur.det.bbox
            _, y1_cur = win_bounds[cur.tail_win_idx]
            margin_cur = win_margins[cur.tail_win_idx]
            for j, cj in enumerate(clipped):
                if j in used_clipped or j in chain_indices or not cj.clipped_top:
                    continue
                if cj.head_win_idx != cur.tail_win_idx + 1 or cj.det.label != cur.det.label:
                    continue
                bj = cj.det.bbox
                y0_next, _ = win_bounds[cj.head_win_idx]
                margin_next = win_margins[cj.head_win_idx]
                if bi[1] > float(y0_next) + margin_next or bj[3] < float(y1_cur) - margin_cur:
                    continue
                ov_h = float(y1_cur - y0_next)
                y_inter = min(bi[3], bj[3]) - max(bi[1], bj[1])
                if y_inter < 0.5 * max(ov_h, 1.0):
                    continue
                x_inter = max(0.0, min(bi[2], bj[2]) - max(bi[0], bj[0]))
                x_union = max(bi[2], bj[2]) - min(bi[0], bj[0])
                x_iou = x_inter / max(x_union, 1e-9)
                if x_iou >= 0.50 and x_iou > best_xiou:
                    best_xiou = x_iou
                    best_j = j
            if best_j < 0:
                break
            cj = clipped[best_j]
            chain_indices.append(best_j)
            bj = cj.det.bbox
            comb_mask, area = _union_masks(cur.det.mask, cj.det.mask)
            comb_stroke, _ = _union_masks(cur.det.stroke_mask, cj.det.stroke_mask)
            comb_outline, _ = _union_masks(cur.det.outline_mask, cj.det.outline_mask)
            comb_check: float | None
            if cur.det.check_logit is not None and cj.det.check_logit is not None:
                comb_check = max(cur.det.check_logit, cj.det.check_logit)
            else:
                comb_check = (
                    cur.det.check_logit if cur.det.check_logit is not None else cj.det.check_logit
                )
            stitched_det = LayoutDetection(
                label=cur.det.label,
                score=max(cur.det.score, cj.det.score),
                bbox=(min(bi[0], bj[0]), min(bi[1], bj[1]), max(bi[2], bj[2]), max(bi[3], bj[3])),
                area=area,
                mask=comb_mask if comb_mask is not None else LayoutMask(),
                stroke_mask=comb_stroke,
                outline_mask=comb_outline,
                check_logit=comb_check,
            )
            cur = _WindowCandidate(
                det=stitched_det,
                clipped_top=cur.clipped_top,
                clipped_bottom=cj.clipped_bottom,
                head_win_idx=cur.head_win_idx,
                tail_win_idx=cj.tail_win_idx,
                win_indices=cur.win_indices | cj.win_indices,
            )
        if len(chain_indices) > 1:
            used_clipped.update(chain_indices)
            stitched.append(cur)

    # Phase 4: Final NMS across kept unclipped, stitched chains, and remaining clipped detections.
    remaining_clipped = [c for idx, c in enumerate(clipped) if idx not in used_clipped]
    tail_ordered = sorted(
        [*stitched, *remaining_clipped],
        key=lambda c: (c.is_clipped, -c.det.score),
    )

    kept: list[_WindowCandidate] = list(kept_unclipped)
    for cand in tail_ordered:
        if _is_covered_by_unclipped(cand, kept):
            continue
        kept.append(cand)

    texts = [c.det for c in kept if c.det.label == "text"]
    onos = [c.det for c in kept if c.det.label != "text"]
    texts.sort(key=lambda d: (d.bbox[1], d.bbox[0]))
    onos.sort(key=lambda d: (d.bbox[1], d.bbox[0]))
    return LayoutDetections(image_width=orig_w, image_height=orig_h, detections=texts + onos)


def choose_and_filter(
    cfg: ModelHyperparams,
    boxes: np.ndarray,
    score: np.ndarray,
    kind: np.ndarray,
    check_logit: np.ndarray,
    thresholds: Layout3Thresholds,
) -> SelectedProposals:
    """Upstream `apexM7` `choose()`, thresholding, greedy lettering NMS, dialogue-first order."""
    boxes_2d = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    score_1d = np.asarray(score, dtype=np.float32).reshape(-1)
    kind_1d = np.asarray(kind, dtype=np.int64).reshape(-1)
    check_1d = np.asarray(check_logit, dtype=np.float32).reshape(-1)
    n = score_1d.shape[0]
    rule = cfg.rule

    s_clamped = np.clip(score_1d, 1e-5, 1.0 - 1e-5)
    z = np.log(s_clamped / (1.0 - s_clamped)) * (1.0 - rule.share) + rule.share * check_1d

    keep = [
        i
        for i in range(n)
        if (kind_1d[i] == 0 and score_1d[i] >= thresholds.text)
        or (kind_1d[i] == 1 and z[i] >= rule.bar and score_1d[i] >= cfg.bar)
    ]
    second = [
        i
        for i in range(n)
        if kind_1d[i] == 1
        and z[i] >= rule.bar
        and score_1d[i] < cfg.bar
        and score_1d[i] >= rule.second_chance
    ]
    second.sort(key=lambda i: float(z[i]), reverse=True)

    for i in second:
        if not keep:
            keep.append(i)
            continue
        b = boxes_2d[i]
        xs = np.linspace(float(b[0]), float(b[2]), 26, dtype=np.float32)[1:-1]
        ys = np.linspace(float(b[1]), float(b[3]), 26, dtype=np.float32)[1:-1]
        gx, gy = np.meshgrid(xs, ys)
        kb = boxes_2d[keep]
        inside = (
            (gx[..., None] >= kb[:, 0])
            & (gx[..., None] <= kb[:, 2])
            & (gy[..., None] >= kb[:, 1])
            & (gy[..., None] <= kb[:, 3])
        )
        covered = int(np.any(inside, axis=-1).sum())
        if covered / (24.0 * 24.0) < 0.5:
            keep.append(i)

    candidates: list[Proposal] = []
    for idx in keep:
        k = int(kind_1d[idx])
        if k == 0:
            is_text = True
            s = float(score_1d[idx])
        elif k == 1:
            is_text = False
            s = float(1.0 / (1.0 + math.exp(-float(z[idx]))))
            if s < thresholds.onomatopoeia:
                continue
        else:
            continue
        b = boxes_2d[idx]
        candidates.append(
            Proposal(
                index=idx,
                bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                is_text=is_text,
                score=s,
                check_logit=float(check_1d[idx]),
            )
        )

    order = sorted(range(len(candidates)), key=lambda i: candidates[i].score, reverse=True)
    nms_kept: list[int] = []
    for idx in order:
        cand = candidates[idx].bbox
        if any(_iou_xyxy(cand, candidates[k].bbox) >= LETTERING_NMS_IOU for k in nms_kept):
            continue
        nms_kept.append(idx)
    nms_kept.sort()

    texts = [candidates[i] for i in nms_kept if candidates[i].is_text]
    onos = [candidates[i] for i in nms_kept if not candidates[i].is_text]
    return SelectedProposals(proposals=texts + onos, n_text=len(texts))


@dataclass(slots=True)
class BoxCropLogits:
    ix0: int
    iy0: int
    ix1: int
    iy1: int
    strokes: np.ndarray  # (box_h, box_w) float32
    outline: np.ndarray  # (box_h, box_w) float32

    @classmethod
    def new(cls, bbox: tuple[float, float, float, float], fit_w: int, fit_h: int) -> BoxCropLogits:
        ix0 = max(0, min(fit_w, math.floor(bbox[0]) - 3))
        iy0 = max(0, min(fit_h, math.floor(bbox[1]) - 3))
        ix1 = max(0, min(fit_w, math.floor(bbox[2]) + 4))
        iy1 = max(0, min(fit_h, math.floor(bbox[3]) + 4))
        empty = np.empty((0, 0), dtype=np.float32)
        return cls(ix0=ix0, iy0=iy0, ix1=ix1, iy1=iy1, strokes=empty, outline=empty)

    @property
    def is_empty(self) -> bool:
        return self.ix1 <= self.ix0 or self.iy1 <= self.iy0


def _bilinear_taps_align_false(
    in_size: int, out_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    scale = in_size / out_size
    source = np.maximum((np.arange(out_size, dtype=np.float32) + 0.5) * scale - 0.5, 0.0)
    low = np.minimum(source.astype(np.intp), in_size - 1)
    high = np.minimum(low + 1, in_size - 1)
    w_high = np.clip(source - low, 0.0, 1.0).astype(np.float32)
    w_low = 1.0 - w_high
    return low, high, w_low, w_high


def _trim_mask(buf: np.ndarray, ox: int, oy: int) -> tuple[LayoutMask, int]:
    ys, xs = np.nonzero(buf)
    area = int(ys.size)
    if area == 0:
        return LayoutMask(), 0
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cropped = np.ascontiguousarray(buf[y0:y1, x0:x1], dtype=np.uint8)
    return LayoutMask(x=ox + x0, y=oy + y0, width=x1 - x0, height=y1 - y0, pixels=cropped), area


def decode_detections(
    page: PreprocessedPage,
    selected: SelectedProposals,
    box_logits: list[BoxCropLogits],
    more: np.ndarray,
    low: float,
) -> LayoutDetections:
    """Decode per-box combined, `stroke_mask`, and `outline_mask` in original image coordinates."""
    orig_w, orig_h = page.orig_w, page.orig_h
    fit_h, fit_w = page.bucket.fit_h, page.bucket.fit_w
    r_lo, r_hi, r_wlo, r_whi = _bilinear_taps_align_false(fit_h, orig_h)
    c_lo, c_hi, c_wlo, c_whi = _bilinear_taps_align_false(fit_w, orig_w)

    inv_sx = orig_w / fit_w
    inv_sy = orig_h / fit_h
    detections: list[LayoutDetection] = []

    for i, prop in enumerate(selected.proposals):
        slot = 1 if i >= selected.n_text else 0
        more_slot = more[slot]  # (h_pad, w_pad)
        crop = box_logits[i]
        mask, area, stroke_mask, outline_mask = _upsample_box_masks(
            crop, more_slot, low, r_lo, r_hi, r_wlo, r_whi, c_lo, c_hi, c_wlo, c_whi
        )
        b = prop.bbox
        bbox = (
            max(0.0, min(float(orig_w), b[0] * inv_sx)),
            max(0.0, min(float(orig_h), b[1] * inv_sy)),
            max(0.0, min(float(orig_w), b[2] * inv_sx)),
            max(0.0, min(float(orig_h), b[3] * inv_sy)),
        )
        detections.append(
            LayoutDetection(
                label="text" if prop.is_text else "onomatopoeia",
                score=prop.score,
                bbox=bbox,
                area=area,
                mask=mask,
                stroke_mask=stroke_mask,
                outline_mask=outline_mask,
                check_logit=prop.check_logit,
            )
        )
    return LayoutDetections(image_width=orig_w, image_height=orig_h, detections=detections)


def _upsample_box_masks(
    crop: BoxCropLogits,
    more_slot: np.ndarray,
    low: float,
    r_lo: np.ndarray,
    r_hi: np.ndarray,
    r_wlo: np.ndarray,
    r_whi: np.ndarray,
    c_lo: np.ndarray,
    c_hi: np.ndarray,
    c_wlo: np.ndarray,
    c_whi: np.ndarray,
) -> tuple[LayoutMask, int, LayoutMask | None, LayoutMask | None]:
    if crop.is_empty:
        return LayoutMask(), 0, None, None
    r_touch = np.flatnonzero((r_hi >= crop.iy0) & (r_lo < crop.iy1))
    c_touch = np.flatnonzero((c_hi >= crop.ix0) & (c_lo < crop.ix1))
    if r_touch.size == 0 or c_touch.size == 0:
        return LayoutMask(), 0, None, None
    oy0, oy1 = int(r_touch[0]), int(r_touch[-1]) + 1
    ox0, ox1 = int(c_touch[0]), int(c_touch[-1]) + 1

    bh = crop.iy1 - crop.iy0
    bw = crop.ix1 - crop.ix0
    # 1-pixel halo of `low` around crop so out-of-crop bilinear taps read `low`.
    m_patch = more_slot[crop.iy0 : crop.iy1, crop.ix0 : crop.ix1]
    comb_grid = np.full((bh + 2, bw + 2), low, dtype=np.float32)
    st_grid = np.full((bh + 2, bw + 2), low, dtype=np.float32)
    ol_grid = np.full((bh + 2, bw + 2), low, dtype=np.float32)
    comb_grid[1:-1, 1:-1] = np.maximum(np.maximum(crop.strokes, crop.outline), low) + m_patch
    st_grid[1:-1, 1:-1] = np.maximum(crop.strokes, low) + m_patch
    ol_grid[1:-1, 1:-1] = np.maximum(crop.outline, low) + m_patch

    yl0 = np.clip(r_lo[oy0:oy1] - crop.iy0 + 1, 0, bh + 1)
    yl1 = np.clip(r_hi[oy0:oy1] - crop.iy0 + 1, 0, bh + 1)
    xl0 = np.clip(c_lo[ox0:ox1] - crop.ix0 + 1, 0, bw + 1)
    xl1 = np.clip(c_hi[ox0:ox1] - crop.ix0 + 1, 0, bw + 1)

    wy0 = r_wlo[oy0:oy1, None]
    wy1 = r_whi[oy0:oy1, None]
    wx0 = c_wlo[None, ox0:ox1]
    wx1 = c_whi[None, ox0:ox1]

    def _interp(grid: np.ndarray) -> np.ndarray:
        top = grid[np.ix_(yl0, xl0)] * wx0 + grid[np.ix_(yl0, xl1)] * wx1
        bot = grid[np.ix_(yl1, xl0)] * wx0 + grid[np.ix_(yl1, xl1)] * wx1
        return wy0 * top + wy1 * bot

    comb_f = _interp(comb_grid)
    comb_mask_bool = comb_f >= 0.0
    if not np.any(comb_mask_bool):
        return LayoutMask(), 0, None, None

    st_f = _interp(st_grid)
    ol_f = _interp(ol_grid)
    st_bool = comb_mask_bool & (st_f >= 0.0)
    ol_bool = comb_mask_bool & (~st_bool) & (ol_f >= 0.0)

    comb_mask, area = _trim_mask(comb_mask_bool.astype(np.uint8) * 255, ox0, oy0)
    st_mask, st_area = _trim_mask(st_bool.astype(np.uint8) * 255, ox0, oy0)
    ol_mask, ol_area = _trim_mask(ol_bool.astype(np.uint8) * 255, ox0, oy0)
    return (
        comb_mask,
        area,
        st_mask if st_area > 0 else None,
        ol_mask if ol_area > 0 else None,
    )


def _ink_coarse_ranges(
    min_hw: tuple[int, int],
    opt_hw: tuple[int, int],
    max_hw: tuple[int, int],
) -> tuple[ShapeRange, ...]:
    def d4(c: int, div: int, hw: tuple[int, int]) -> tuple[int, int, int, int]:
        return (1, c, hw[0] // div, hw[1] // div)

    def vd(hw: tuple[int, int]) -> tuple[int, int, int, int]:
        _, _, hv, wv = vit_grid_for(hw[0], hw[1], 0.5625)
        return (1, 1024, hv, wv)

    return (
        ShapeRange("y", d4(3, 1, min_hw), d4(3, 1, opt_hw), d4(3, 1, max_hw)),
        ShapeRange("m0", d4(96, 4, min_hw), d4(96, 4, opt_hw), d4(96, 4, max_hw)),
        ShapeRange("m1", d4(192, 8, min_hw), d4(192, 8, opt_hw), d4(192, 8, max_hw)),
        ShapeRange("m2", d4(384, 16, min_hw), d4(384, 16, opt_hw), d4(384, 16, max_hw)),
        ShapeRange("m3", d4(768, 32, min_hw), d4(768, 32, opt_hw), d4(768, 32, max_hw)),
        ShapeRange("v0", vd(min_hw), vd(opt_hw), vd(max_hw)),
        ShapeRange("v1", vd(min_hw), vd(opt_hw), vd(max_hw)),
        ShapeRange("v2", vd(min_hw), vd(opt_hw), vd(max_hw)),
    )


class KoharuLayout3:
    """TensorRT-RTX 4-stage `koharu-layout-3` (`apexM7`) detector."""

    def __init__(
        self, *, accept_dinov3_license: bool = False, device: int = 0, stream: Stream | None = None
    ) -> None:
        require_dinov3_license(accept_dinov3_license)
        gpu = probe_gpu(device)
        cc = (gpu[0] * 10 + gpu[1]) if gpu is not None else 0
        self.precision: Precision = "bf16" if cc >= 80 else "fp16"
        tag = self.precision
        cfg_path = _hf(tag, f"config-{tag}.json").resolve()
        enc_path = _hf(tag, f"koharu-layout-3-encode-detect-{tag}.onnx").resolve()
        inkc_path = _hf(tag, f"koharu-layout-3-ink-coarse-{tag}.onnx").resolve()
        inks_path = _hf(tag, f"koharu-layout-3-ink-strip-{tag}.onnx").resolve()
        det_path = _hf(tag, f"koharu-layout-3-detail-{tag}.onnx").resolve()
        BRIDGE_GATE_FILE.resolve()

        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        c = raw_cfg["config"]
        if int(c["proposals"]) != PROPOSALS:
            raise RuntimeError(
                f"koharu-layout-3 export expects 100 proposals, got {c['proposals']}"
            )
        self.config = ModelHyperparams(
            vit_scale=float(c["vit_scale"]),
            proposals=int(c["proposals"]),
            bar=float(c["bar"]),
            rule=ChooseRule(
                share=float(c["rule"]["share"]),
                bar=float(c["rule"]["bar"]),
                second_chance=float(c["rule"]["second_chance"]),
            ),
            low=float(c["low"]),
        )
        bias = raw_cfg["conv_out1_bias"]
        self.conv_out1_bias = (float(bias[0]), float(bias[1]))
        self._bucket_tables = BucketTables.build_all(self.config.vit_scale, self.precision)

        self._owns_stream = stream is None
        self._stream = stream or Stream(device)
        self._kernels = get_layout3_kernels(device)
        self._encode_detect = TrtSession(
            enc_path,
            tensorrt_cache_dir(f"koharu-layout-3-encode-detect-{tag}"),
            device=device,
            ranges=(
                ShapeRange("x", (1, 3, 864, 768), (1, 3, 1536, 1088), (1, 3, 1536, 1536)),
                ShapeRange("vit_x", (1, 3, 480, 432), (1, 3, 864, 608), (1, 3, 864, 864)),
                ShapeRange("rope_cos", (30, 27, 64), (54, 38, 64), (54, 54, 64)),
                ShapeRange("rope_sin", (30, 27, 64), (54, 38, 64), (54, 54, 64)),
                ShapeRange("enc_place", (1, 27, 24, 256), (1, 48, 34, 256), (1, 48, 48, 256)),
                ShapeRange("anc0", (1, 108, 96, 5), (1, 192, 136, 5), (1, 192, 192, 5)),
                ShapeRange("anc1", (1, 54, 48, 5), (1, 96, 68, 5), (1, 96, 96, 5)),
                ShapeRange("anc2", (1, 27, 24, 5), (1, 48, 34, 5), (1, 48, 48, 5)),
            ),
        )
        self._ink_coarse = TrtSession(
            inkc_path,
            tensorrt_cache_dir(f"koharu-layout-3-ink-coarse-{tag}"),
            device=device,
            profiles=(
                _ink_coarse_ranges((1280, 768), (1536, 1088), (1536, 1280)),
                _ink_coarse_ranges((864, 1280), (1088, 1536), (1280, 1536)),
            ),
        )
        self._ink_strip = TrtSession(
            inks_path,
            tensorrt_cache_dir(f"koharu-layout-3-ink-strip-s8-{tag}"),
            device=device,
            ranges=(
                ShapeRange("y_strip", (1, 3, 64, 768), (1, 3, 208, 1088), (1, 3, 224, 1536)),
                ShapeRange("up_strip", (1, 96, 64, 768), (1, 96, 208, 1088), (1, 96, 224, 1536)),
            ),
        )
        self._detail = TrtSession(
            det_path,
            tensorrt_cache_dir(f"koharu-layout-3-detail-full-{tag}"),
            device=device,
            ranges=(
                ShapeRange(
                    "context_strip", (1, 1792, 54, 48), (1, 1792, 96, 68), (1, 1792, 96, 96)
                ),
                ShapeRange("y_strip", (1, 3, 864, 768), (1, 3, 1536, 1088), (1, 3, 1536, 1536)),
                ShapeRange(
                    "ink_prior_strip", (1, 3, 864, 768), (1, 3, 1536, 1088), (1, 3, 1536, 1536)
                ),
            ),
        )

    @property
    def recommended_thresholds(self) -> Layout3Thresholds:
        return Layout3Thresholds(text=self.config.bar)

    def inference(
        self, image: Image.Image, thresholds: Layout3Thresholds | None = None
    ) -> LayoutDetections:
        th = thresholds or self.recommended_thresholds
        for name, val in (("text", th.text), ("onomatopoeia", th.onomatopoeia)):
            if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                raise ValueError(f"{name} threshold must be between 0 and 1, got {val}")

        orig_w, orig_h = image.size
        windows = compute_vertical_windows(orig_h, orig_w)
        if len(windows) == 1:
            return self._inference_single(image, th)

        rgb = image if image.mode == "RGB" else image.convert("RGB")
        window_results: list[tuple[int, int, LayoutDetections]] = []
        for y0, y1 in windows:
            crop = rgb.crop((0, y0, orig_w, y1))
            window_results.append((y0, y1, self._inference_single(crop, th)))
        return merge_vertical_window_detections(orig_w, orig_h, window_results)

    def _inference_single(self, image: Image.Image, th: Layout3Thresholds) -> LayoutDetections:
        t0 = time.monotonic()
        page = preprocess_layout3(image, self.config.vit_scale, self.precision)
        t_pre = time.monotonic()
        tables = self._bucket_tables[page.bucket.index]
        bh, bw = page.bucket.bucket_h, page.bucket.bucket_w
        h32, w32 = tables.h32, tables.w32

        with contextlib.ExitStack() as stack:

            def alloc(nbytes: int) -> DeviceBuffer:
                buf = DeviceBuffer.new(nbytes, self._stream)
                stack.callback(buf.free)
                return buf

            def upload(arr: np.ndarray) -> DeviceBuffer:
                buf = DeviceBuffer.from_array(arr, self._stream)
                stack.callback(buf.free)
                return buf

            # Stage 1: encode_detect
            s1_inputs = {
                "x": (upload(page.x), (1, 3, bh, bw)),
                "vit_x": (upload(page.vit_x_half), (1, 3, tables.vh, tables.vw)),
                "rope_cos": (upload(tables.rope_cos), (tables.hv, tables.wv, ROPE_HEAD_DIM)),
                "rope_sin": (upload(tables.rope_sin), (tables.hv, tables.wv, ROPE_HEAD_DIM)),
                "enc_place": (upload(tables.enc_place), (1, h32, w32, ENC_DIM)),
                "anc0": (upload(tables.anc0), (1, 4 * h32, 4 * w32, 5)),
                "anc1": (upload(tables.anc1), (1, 2 * h32, 2 * w32, 5)),
                "anc2": (upload(tables.anc2), (1, h32, w32, 5)),
            }
            boxes_buf = alloc(PROPOSALS * 4 * 4)
            score_buf = alloc(PROPOSALS * 4)
            kind_buf = alloc(PROPOSALS * 8)
            check_buf = alloc(PROPOSALS * 4)
            read_buf = alloc(PROPOSALS * 2 * LAST_CHANNELS * 4)
            feats = {
                "m0": (alloc(96 * (8 * h32) * (8 * w32) * 2), (1, 96, 8 * h32, 8 * w32)),
                "m1": (alloc(192 * (4 * h32) * (4 * w32) * 2), (1, 192, 4 * h32, 4 * w32)),
                "m2": (alloc(384 * (2 * h32) * (2 * w32) * 2), (1, 384, 2 * h32, 2 * w32)),
                "m3": (alloc(768 * h32 * w32 * 2), (1, 768, h32, w32)),
                "v0": (alloc(1024 * tables.hv * tables.wv * 2), (1, 1024, tables.hv, tables.wv)),
                "v1": (alloc(1024 * tables.hv * tables.wv * 2), (1, 1024, tables.hv, tables.wv)),
                "v2": (alloc(1024 * tables.hv * tables.wv * 2), (1, 1024, tables.hv, tables.wv)),
            }
            self._encode_detect.run(
                inputs=s1_inputs,
                outputs={
                    "boxes": boxes_buf,
                    "score": score_buf,
                    "kind": kind_buf,
                    "check_logit": check_buf,
                    "read_all": read_buf,
                    **{k: v[0] for k, v in feats.items()},
                },
                stream=self._stream,
            )
            boxes = boxes_buf.download(
                np.empty((PROPOSALS, 4), dtype=np.float32), self._stream, sync=False
            )
            score = score_buf.download(
                np.empty((PROPOSALS,), dtype=np.float32), self._stream, sync=False
            )
            kind = kind_buf.download(
                np.empty((PROPOSALS,), dtype=np.int64), self._stream, sync=False
            )
            check_logit = check_buf.download(
                np.empty((PROPOSALS,), dtype=np.float32), self._stream, sync=False
            )
            read_all = read_buf.download(
                np.empty((PROPOSALS, 2, LAST_CHANNELS), dtype=np.float32),
                self._stream,
                sync=True,
            )
            for buf, _ in s1_inputs.values():
                buf.free()
            for buf in (boxes_buf, score_buf, kind_buf, check_buf, read_buf):
                buf.free()

            selected = choose_and_filter(self.config, boxes, score, kind, check_logit, th)
            if not selected.proposals:
                return LayoutDetections(page.orig_w, page.orig_h, [])

            read_sel = np.ascontiguousarray(
                read_all[[p.index for p in selected.proposals]], dtype=np.float32
            )

            # Stage 2: 2-profile ink_coarse (keep ink_x4 & context resident on GPU)
            y_buf = upload(page.y_half)
            ink_x4_buf = alloc(96 * (bh // 4) * (bw // 4) * 2)
            context_buf = alloc(1792 * (bh // 16) * (bw // 16) * 2)
            self._ink_coarse.run(
                inputs={"y": (y_buf, (1, 3, bh, bw)), **feats},
                outputs={"ink_x4": ink_x4_buf, "context": context_buf},
                stream=self._stream,
                profile=0 if bh >= bw else 1,
            )
            for buf, _ in feats.values():
                buf.free()

            # Stage 3: 8-strip GPU-resident ink_strip + NVRTC upsample/paint/pack
            low = self.config.low
            is_bf16 = 1 if self.precision == "bf16" else 0
            plane = bh * bw
            box_logits = [
                BoxCropLogits.new(p.bbox, page.bucket.fit_w, page.bucket.fit_h)
                for p in selected.proposals
            ]
            box_offsets: list[int] = []
            total_box_elems = 0
            for crop in box_logits:
                box_offsets.append(total_box_elems)
                if not crop.is_empty:
                    total_box_elems += (crop.iy1 - crop.iy0) * (crop.ix1 - crop.ix0)

            strip_h = ((math.ceil(bh / N_INK_STRIPS) + 3) // 4) * 4
            max_sh = min(bh, strip_h + 2 * INK_HALO)

            read_sel_buf = upload(read_sel)
            ink_prior_buf = alloc(3 * plane * 2)
            prior_buf = alloc(2 * plane * 4)
            strokes_gpu = alloc(max(total_box_elems, 1) * 4)
            outline_gpu = alloc(max(total_box_elems, 1) * 4)
            y_s_buf = alloc(3 * max_sh * bw * 2)
            up_s_buf = alloc(96 * max_sh * bw * 2)
            last_buf = alloc(LAST_CHANNELS * max_sh * bw * 2)
            ink_s_buf = alloc(2 * max_sh * bw * 2)

            self._kernels.launch(
                "fill_f32", 2 * plane, self._stream, ("ptr", prior_buf.ptr), 2 * plane, float(low)
            )
            if total_box_elems > 0:
                self._kernels.launch(
                    "fill_f32",
                    total_box_elems,
                    self._stream,
                    ("ptr", strokes_gpu.ptr),
                    total_box_elems,
                    float(low),
                )
                self._kernels.launch(
                    "fill_f32",
                    total_box_elems,
                    self._stream,
                    ("ptr", outline_gpu.ptr),
                    total_box_elems,
                    float(low),
                )

            sy0 = 0
            while sy0 < bh:
                sy1 = min(sy0 + strip_h, bh)
                py0 = max(0, sy0 - INK_HALO)
                py1 = min(bh, sy1 + INK_HALO)
                sh = py1 - py0

                self._kernels.launch(
                    "larger_strip_half",
                    96 * sh * bw,
                    self._stream,
                    ("ptr", ink_x4_buf.ptr),
                    ("ptr", up_s_buf.ptr),
                    96,
                    bh // 4,
                    bw // 4,
                    bh,
                    bw,
                    py0,
                    sh,
                    is_bf16,
                )
                self._kernels.launch(
                    "slice_y_strip_half",
                    3 * sh * bw,
                    self._stream,
                    ("ptr", y_buf.ptr),
                    ("ptr", y_s_buf.ptr),
                    bh,
                    bw,
                    py0,
                    sh,
                )
                self._ink_strip.run(
                    inputs={
                        "y_strip": (y_s_buf, (1, 3, sh, bw)),
                        "up_strip": (up_s_buf, (1, 96, sh, bw)),
                    },
                    outputs={"last_strip": last_buf, "ink_out_strip": ink_s_buf},
                    stream=self._stream,
                )
                valid_rows = sy1 - sy0
                self._kernels.launch(
                    "copy_ink_out_strip",
                    2 * valid_rows * bw,
                    self._stream,
                    ("ptr", ink_s_buf.ptr),
                    ("ptr", ink_prior_buf.ptr),
                    bh,
                    bw,
                    sh,
                    sy0 - py0,
                    sy0,
                    valid_rows,
                )
                for i, crop in enumerate(box_logits):
                    if crop.is_empty:
                        continue
                    y_start = max(sy0, crop.iy0)
                    y_end = min(sy1, crop.iy1)
                    if y_end <= y_start:
                        continue
                    slot = 1 if i >= selected.n_text else 0
                    box_off_bytes = box_offsets[i] * 4
                    rh = y_end - y_start
                    box_w = crop.ix1 - crop.ix0
                    self._kernels.launch(
                        "paint_one_box_strip",
                        rh * box_w,
                        self._stream,
                        ("ptr", last_buf.ptr),
                        ("ptr", read_sel_buf.ptr + i * 2 * LAST_CHANNELS * 4),
                        ("ptr", strokes_gpu.ptr + box_off_bytes),
                        ("ptr", outline_gpu.ptr + box_off_bytes),
                        ("ptr", prior_buf.ptr + slot * plane * 4),
                        sh,
                        bw,
                        py0,
                        y_start,
                        rh,
                        crop.ix0,
                        box_w,
                        crop.iy0,
                        float(self.conv_out1_bias[0]),
                        float(self.conv_out1_bias[1]),
                        float(low),
                        is_bf16,
                    )
                sy0 = sy1

            self._kernels.launch(
                "pack_prior_channel",
                plane,
                self._stream,
                ("ptr", prior_buf.ptr),
                ("ptr", ink_prior_buf.ptr + 2 * plane * 2),
                plane,
                is_bf16,
            )
            # Free strip scratch before Stage 4 (`detail`) runs.
            for sb in (ink_x4_buf, y_s_buf, up_s_buf, last_buf, ink_s_buf, prior_buf):
                sb.free()

            flat_strokes = (
                strokes_gpu.download(
                    np.empty(total_box_elems, dtype=np.float32), self._stream, sync=False
                )
                if total_box_elems > 0
                else np.empty(0, dtype=np.float32)
            )
            flat_outline = (
                outline_gpu.download(
                    np.empty(total_box_elems, dtype=np.float32), self._stream, sync=False
                )
                if total_box_elems > 0
                else np.empty(0, dtype=np.float32)
            )

            # Stage 4: detail
            more_buf = alloc(2 * plane * 4)
            self._detail.run(
                inputs={
                    "context_strip": (context_buf, (1, 1792, bh // 16, bw // 16)),
                    "y_strip": (y_buf, (1, 3, bh, bw)),
                    "ink_prior_strip": (ink_prior_buf, (1, 3, bh, bw)),
                },
                outputs={"more_strip": more_buf},
                stream=self._stream,
            )
            more = more_buf.download(
                np.empty((2, bh, bw), dtype=np.float32), self._stream, sync=True
            )

            for i, crop in enumerate(box_logits):
                if crop.is_empty:
                    continue
                bh_c = crop.iy1 - crop.iy0
                bw_c = crop.ix1 - crop.ix0
                off = box_offsets[i]
                crop.strokes = flat_strokes[off : off + bh_c * bw_c].reshape(bh_c, bw_c)
                crop.outline = flat_outline[off : off + bh_c * bw_c].reshape(bh_c, bw_c)

        result = decode_detections(page, selected, box_logits, more, self.config.low)
        logger.debug(
            "layout3_split pre_ms=%.1f total_ms=%.1f boxes=%d",
            (t_pre - t0) * 1e3,
            (time.monotonic() - t0) * 1e3,
            len(result.detections),
        )
        return result

    def close(self) -> None:
        for sess in (
            self._encode_detect,
            self._ink_coarse,
            self._ink_strip,
            self._detail,
        ):
            sess.close()
        if self._owns_stream:
            self._stream.close()

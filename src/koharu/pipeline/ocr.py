"""OCR crop preparation (neighbor-mask blanking + tilt deskew) and text normalization."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from koharu.models.hayai_ocr import MAX_PATCHES, target_size
from koharu.models.layout3 import LayoutMask
from koharu.pipeline.detection import ProcessedDetectionPage, rectangle_points, text_points

MEGA_OCR_MIN_SCALE = 0.75

_KEPT_SYMBOLS = frozenset("♡♥❤♩♪♫♬")
_MIDDLE_DOTS = frozenset("・･·")


def _is_misread_dot(ch: str) -> bool:
    if ch in _KEPT_SYMBOLS:
        return False
    cp = ord(ch)
    return (
        (0x25A0 <= cp <= 0x27BF)
        or cp in (0x2B1B, 0x2B1C, 0x2B24, 0x2B55)
        or (0x1F300 <= cp <= 0x1FAFF)
        or ch in ("∗", "•", "\ufffd")
    )


def normalize_ocr_text(text: str) -> str:
    """Normalize columns of dots misread as boxes/circles into `…`, preserving lettering symbols."""
    visible = [ch for ch in text if not ch.isspace() and ch != "\ufe0f"]
    if (
        len(visible) >= 2
        and any(_is_misread_dot(ch) for ch in visible)
        and all(_is_misread_dot(ch) or ch in _MIDDLE_DOTS for ch in visible)
    ):
        return "…"
    return text


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


@dataclass(slots=True)
class CropWindow:
    bounds: tuple[int, int, int, int]
    width: float
    height: float
    angle: float
    center: tuple[float, float]

    @classmethod
    def from_points(
        cls, img_w: int, img_h: int, points: Sequence[Sequence[float]]
    ) -> CropWindow | None:
        if len(points) < 3:
            return None
        pts = np.asarray(points, dtype=np.float32)
        left, top = float(pts[:, 0].min()), float(pts[:, 1].min())
        right, bottom = float(pts[:, 0].max()), float(pts[:, 1].max())
        width, height, angle = right - left, bottom - top, 0.0
        if len(points) == 4:
            u = pts[1] - pts[0]
            v = pts[3] - pts[0]
            w, h = float(np.hypot(u[0], u[1])), float(np.hypot(v[0], v[1]))
            if (
                w > 0.0
                and h > 0.0
                and abs(float(u[0] * v[0] + u[1] * v[1])) < 1e-6 * w * h
                and float(np.hypot(*(pts[2] - pts[1] - v))) < 1e-6 * max(w, h)
            ):
                width, height, angle = w, h, math.atan2(float(u[1]), float(u[0]))
        b_left, b_top = max(0, math.floor(left)), max(0, math.floor(top))
        b_right, b_bottom = (
            max(0, min(img_w, math.ceil(right))),
            max(0, min(img_h, math.ceil(bottom))),
        )
        if b_left >= b_right or b_top >= b_bottom:
            return None
        page_quad = np.array([[0, 0], [img_w, 0], [img_w, img_h], [0, img_h]], dtype=np.float32)
        if cv2.intersectConvexConvex(pts, page_quad)[0] <= 0.0:
            return None
        return cls(
            bounds=(b_left, b_top, b_right, b_bottom),
            width=width,
            height=height,
            angle=angle,
            center=((left + right) * 0.5, (top + bottom) * 0.5),
        )

    def crop(
        self,
        source_rgb: np.ndarray,
        own_id: int,
        masks: Sequence[tuple[int, LayoutMask]],
    ) -> Image.Image:
        left, top, right, bottom = self.bounds
        crop = source_rgb[top:bottom, left:right].copy()
        mine = next((m for mid, m in masks if mid == own_id), None)
        others = [
            m
            for mid, m in masks
            if mid != own_id
            and m.is_valid
            and _overlaps(self.bounds, (m.x, m.y, m.x + m.width, m.y + m.height))
        ]
        if not others and self.angle == 0.0:
            return Image.fromarray(crop)

        paper = np.median(crop.reshape(-1, 3), axis=0).astype(np.uint8)

        cw, ch = right - left, bottom - top
        mine_grid = np.zeros((ch, cw), dtype=bool)
        if mine is not None and (ov := mine.overlap(left, top, cw, ch)) is not None:
            dy, dx, sy, sx = ov
            mine_grid[dy, dx] = mine.pixels[sy, sx] != 0

        for other in others:
            if (ov := other.overlap(left, top, cw, ch)) is not None:
                dy, dx, sy, sx = ov
                crop[dy, dx][(other.pixels[sy, sx] != 0) & (~mine_grid[dy, dx])] = paper

        if self.angle == 0.0:
            return Image.fromarray(crop)

        s, c = math.sin(self.angle), math.cos(self.angle)
        cx, cy = self.center[0] - float(left), self.center[1] - float(top)
        hw, hh = self.width * 0.5, self.height * 0.5
        ch_h, ch_w = crop.shape[:2]
        corners = [
            (x * c + y * s, y * c - x * s)
            for x in (-cx, float(ch_w) - cx)
            for y in (-cy, float(ch_h) - cy)
        ]
        x0 = max(min(u for u, _ in corners), -hw)
        y0 = max(min(v for _, v in corners), -hh)
        out_w = max(1, math.ceil(min(max(u for u, _ in corners), hw) - x0))
        out_h = max(1, math.ceil(min(max(v for _, v in corners), hh) - y0))

        ox, oy = 0.5 + x0, 0.5 + y0
        m_inv = np.array(
            [
                [c, -s, cx + ox * c - oy * s - 0.5],
                [s, c, cy + ox * s + oy * c - 0.5],
            ],
            dtype=np.float64,
        )
        upright = cv2.warpAffine(
            crop,
            m_inv,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(int(paper[0]), int(paper[1]), int(paper[2])),
        )
        return Image.fromarray(upright)


def join_sub_ocr_texts(texts: Sequence[str]) -> str:
    """Normalize and join child-crop OCR outputs for an oversized merged text block."""
    parts = [s for t in texts if (s := normalize_ocr_text(t).strip())]
    return "\n".join(parts)


def _needs_sub_crop_ocr(crop_w: int, crop_h: int) -> bool:
    if crop_w <= 0 or crop_h <= 0:
        return False
    th, tw = target_size(crop_h, crop_w, MAX_PATCHES)
    return min(th / float(crop_h), tw / float(crop_w)) < MEGA_OCR_MIN_SCALE


@dataclass(slots=True)
class PreparedOcrTarget:
    layout_pos: int
    region_index: int
    points: list[list[float]]
    direction: str
    crop: Image.Image
    sub_crops: tuple[Image.Image, ...] = ()


def prepare_ocr_targets(
    source_rgb: np.ndarray, page: ProcessedDetectionPage
) -> list[PreparedOcrTarget]:
    """Produce the crops sent to Hayai OCR for a processed detection page."""
    img_h, img_w = source_rgb.shape[:2]
    masks = [
        (item.index, det.mask)
        for item in page.layout
        if (det := page.detections[item.index]).label == "text" and det.mask.is_valid
    ]

    targets: list[PreparedOcrTarget] = []
    for pos, (item, inf) in enumerate(zip(page.layout, page.inferred, strict=True)):
        det = page.detections[item.index]
        if det.label != "text":
            continue
        pts = text_points(det, inf.angle_degrees if inf is not None else None)
        win = CropWindow.from_points(img_w, img_h, pts)
        if win is None:
            continue
        direction = (
            inf.writing_mode
            if inf is not None
            else ("vertical" if win.height >= win.width * 1.15 else "horizontal")
        )
        full_crop = win.crop(source_rgb, item.index, masks)
        sub_crops: tuple[Image.Image, ...] = ()
        if len(det.sub_detections) >= 2 and _needs_sub_crop_ocr(full_crop.width, full_crop.height):
            other_masks = [(mid, m) for mid, m in masks if mid != item.index]
            child_masks = [
                *other_masks,
                *[
                    (-(k + 1), sd.mask)
                    for k, sd in enumerate(det.sub_detections)
                    if sd.mask.is_valid
                ],
            ]
            built: list[Image.Image] = []
            for k, sd in enumerate(det.sub_detections):
                sub_win = CropWindow.from_points(img_w, img_h, rectangle_points(sd.bbox))
                if sub_win is not None:
                    built.append(sub_win.crop(source_rgb, -(k + 1), child_masks))
            if len(built) >= 2:
                sub_crops = tuple(built)
        targets.append(
            PreparedOcrTarget(
                layout_pos=pos,
                region_index=item.index,
                points=pts,
                direction=direction,
                crop=full_crop,
                sub_crops=sub_crops,
            )
        )
    return targets

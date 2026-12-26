"""Tiled inpainting with flat-balloon paper fill and 6px halo-ring compositing."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

TILE_SIZE = 512
LAMA_TILE_CONTEXT = 128
HALO_RING_RADIUS = 6
PAPER_RING = 4
PAPER_MIN_PIXELS = 16
PLAIN_CONTRAST = 16
FLAT_FILL_EDGE_MARGIN = 3


def _l1_kernel(radius: int) -> np.ndarray:
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return ((np.abs(xx) + np.abs(yy)) <= radius).astype(np.uint8)


_HALO_L1_KERNEL = _l1_kernel(HALO_RING_RADIUS)
_LINF_1_KERNEL = np.ones((3, 3), dtype=np.uint8)


@dataclass(slots=True)
class FlatFillRegion:
    bounds: tuple[int, int, int, int]
    polygon: list[tuple[float, float]]

    @classmethod
    def from_points(
        cls, points: Sequence[Sequence[float]], width: int, height: int
    ) -> FlatFillRegion | None:
        if len(points) < 3:
            return None
        poly = [(float(p[0]), float(p[1])) for p in points]
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x0 = max(0, min(width, math.floor(min(xs))))
        y0 = max(0, min(height, math.floor(min(ys))))
        x1 = max(0, min(width, math.ceil(max(xs))))
        y1 = max(0, min(height, math.ceil(max(ys))))
        if x1 <= x0 or y1 <= y0:
            return None
        return cls(bounds=(x0, y0, x1, y1), polygon=poly)


@dataclass(slots=True)
class InpaintTile:
    components: list[int]
    core: tuple[int, int, int, int]
    crop: tuple[int, int, int, int]


class _BalloonCoverage:
    """Rasterized balloon mask and 3px interior-margin mask for paper sampling."""

    def __init__(self, region: FlatFillRegion) -> None:
        left, top, right, bottom = region.bounds
        self.bounds = region.bounds
        bw, bh = right - left, bottom - top
        pixels = np.zeros((bh, bw), dtype=np.uint8)
        pts = np.rint(np.asarray(region.polygon, dtype=np.float32) - (left, top)).astype(np.int32)
        cv2.fillPoly(pixels, [pts], 255)
        self.holds = pixels != 0

        e = FLAT_FILL_EDGE_MARGIN
        reads = np.zeros_like(self.holds)
        if bh > 2 * e and bw > 2 * e:
            reads[e:-e, e:-e] = (
                self.holds[e:-e, e:-e]
                & self.holds[e:-e, : -2 * e]
                & self.holds[e:-e, 2 * e :]
                & self.holds[: -2 * e, e:-e]
                & self.holds[2 * e :, e:-e]
            )
        if left < e:
            reads[:, : max(0, e - left)] = False
        if top < e:
            reads[: max(0, e - top), :] = False
        self.reads = reads

    def query(self, mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        left, top, right, bottom = self.bounds
        inside = (xs >= left) & (xs < right) & (ys >= top) & (ys < bottom)
        out = np.zeros(xs.shape, dtype=bool)
        if np.any(inside):
            out[inside] = mask[ys[inside] - top, xs[inside] - left]
        return out


def _mask_components(
    mask_u8: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, tuple[int, int, int, int]]]]:
    binary = (mask_u8 >= 127).astype(np.uint8) * 255
    if binary.shape == (1, 1):
        if binary[0, 0]:
            return np.array([[1]], dtype=np.int32), [(1, (0, 0, 1, 1))]
        return np.array([[0]], dtype=np.int32), []
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8, ltype=cv2.CV_32S
    )
    components = [
        (
            lbl,
            (
                int(stats[lbl, cv2.CC_STAT_LEFT]),
                int(stats[lbl, cv2.CC_STAT_TOP]),
                int(stats[lbl, cv2.CC_STAT_LEFT] + stats[lbl, cv2.CC_STAT_WIDTH]),
                int(stats[lbl, cv2.CC_STAT_TOP] + stats[lbl, cv2.CC_STAT_HEIGHT]),
            ),
        )
        for lbl in range(1, n_labels)
        if stats[lbl, cv2.CC_STAT_AREA] > 0
    ]
    return labels, components


def _expand(
    b: tuple[int, int, int, int], ctx: int, width: int, height: int
) -> tuple[int, int, int, int]:
    return (max(0, b[0] - ctx), max(0, b[1] - ctx), min(width, b[2] + ctx), min(height, b[3] + ctx))


def fixed_size_crop(
    crop: tuple[int, int, int, int], size: tuple[int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    def axis(start: int, end: int, length: int, target: int) -> tuple[int, int]:
        if length <= target:
            return 0, length
        s = min(max(0, (start + end) // 2 - target // 2), length - target)
        return s, s + target

    left, right = axis(crop[0], crop[2], width, size[0])
    top, bottom = axis(crop[1], crop[3], height, size[1])
    return (left, top, right, bottom)


def fill_uniform_regions(
    output_rgb: np.ndarray,
    pending_mask: np.ndarray,
    text_mask: np.ndarray,
    regions: Sequence[FlatFillRegion],
) -> None:
    """Fill uniform balloon lettering locally before building model tiles."""
    if not regions or not np.any(text_mask >= 127):
        return
    h, w = output_rgb.shape[:2]
    labels, components = _mask_components(text_mask)
    balloons = [_BalloonCoverage(r) for r in regions]

    for lbl, bounds in components:
        left, top, right, bottom = bounds
        cands = [
            b
            for b in balloons
            if left < b.bounds[2]
            and b.bounds[0] < right
            and top < b.bounds[3]
            and b.bounds[1] < bottom
        ]
        if not cands:
            continue
        ly, lx = np.nonzero(labels[top:bottom, left:right] == lbl)
        xs, ys = lx + left, ly + top
        if not np.any(pending_mask[ys, xs] >= 127):
            continue
        best_inside, best_balloon = max(
            ((int(np.count_nonzero(b.query(b.holds, xs, ys))), b) for b in cands),
            key=lambda pair: pair[0],
        )
        if best_inside < xs.size - xs.size // 10:
            continue
        _fill_paper_component(
            output_rgb, pending_mask, text_mask, best_balloon, bounds, xs, ys, w, h
        )


def _fill_paper_component(
    output_rgb: np.ndarray,
    pending_mask: np.ndarray,
    covered_mask: np.ndarray,
    balloon: _BalloonCoverage,
    bounds: tuple[int, int, int, int],
    xs: np.ndarray,
    ys: np.ndarray,
    img_w: int,
    img_h: int,
) -> None:
    left, top, right, bottom = _expand(bounds, PAPER_RING, img_w, img_h)
    win_h, win_w = bottom - top, right - left
    seed = np.ones((win_h, win_w), dtype=np.uint8)
    seed[ys - top, xs - left] = 0
    dist = np.rint(cv2.distanceTransform(seed, cv2.DIST_C, 3)).astype(np.int32)

    cov_win = covered_mask[top:bottom, left:right]
    ry, rx = np.nonzero((dist >= 1) & (dist <= PAPER_RING) & (cov_win < 127))
    ring_x, ring_y = rx + left, ry + top

    reads = balloon.query(balloon.reads, ring_x, ring_y)
    samp_x, samp_y = ring_x[reads], ring_y[reads]
    if samp_x.size < PAPER_MIN_PIXELS:
        return

    samp_rgb = output_rgb[samp_y, samp_x]
    paper = np.median(samp_rgb, axis=0).astype(np.uint8)
    paper_i16 = paper.astype(np.int16)

    ring_contrast = np.max(np.abs(output_rgb[ring_y, ring_x].astype(np.int16) - paper_i16), axis=1)
    held_pts = balloon.query(balloon.holds, xs, ys)

    protected: np.ndarray | None = None
    if not (bool(np.all(ring_contrast <= PLAIN_CONTRAST)) and bool(np.all(held_pts))):
        if np.any(np.abs(samp_rgb.astype(np.int64) - paper_i16).sum(axis=0) >= 10 * samp_x.size):
            return
        off_paper = np.max(
            np.abs(output_rgb[top:bottom, left:right].astype(np.int16) - paper_i16), axis=2
        )
        ink_bin = np.where(
            dist == 0,
            off_paper > (PLAIN_CONTRAST // 2),
            (dist == 1) & (cov_win < 127) & (off_paper > PLAIN_CONTRAST),
        ).astype(np.uint8)
        _, ink_labels = cv2.connectedComponents(ink_bin, connectivity=8, ltype=cv2.CV_32S)
        contact_ids = np.unique(ink_labels[ry, rx])
        contact_ids = contact_ids[contact_ids != 0]
        if contact_ids.size > 1:
            return
        crossing = int(contact_ids[0]) if contact_ids.size == 1 else None
        pt_lbls = ink_labels[ys - top, xs - left]
        if crossing is not None and not np.any(pt_lbls == crossing):
            return
        keep_pts = (~held_pts) | ((pt_lbls == crossing) if crossing is not None else False)
        keep = np.zeros((win_h, win_w), dtype=np.uint8)
        keep[ys[keep_pts] - top, xs[keep_pts] - left] = 255
        protected = cv2.dilate(keep, _LINF_1_KERNEL)

    fillable = pending_mask[ys, xs] >= 127
    if protected is not None:
        fillable &= protected[ys - top, xs - left] == 0
    fx, fy = xs[fillable], ys[fillable]
    output_rgb[fy, fx] = paper
    pending_mask[fy, fx] = 0


def inpaint_tiles(
    mask_u8: np.ndarray, context: int = LAMA_TILE_CONTEXT
) -> tuple[np.ndarray, list[InpaintTile]]:
    h, w = mask_u8.shape[:2]
    labels, components = _mask_components(mask_u8)
    bounded: list[InpaintTile] = []
    split: list[InpaintTile] = []

    for lbl, bounds in components:
        left, top, right, bottom = bounds
        if right - left <= TILE_SIZE and bottom - top <= TILE_SIZE:
            best: tuple[int, int, tuple[int, int, int, int]] | None = None
            for idx, tile in enumerate(bounded):
                ub = (
                    min(tile.core[0], left),
                    min(tile.core[1], top),
                    max(tile.core[2], right),
                    max(tile.core[3], bottom),
                )
                if ub[2] - ub[0] <= TILE_SIZE and ub[3] - ub[1] <= TILE_SIZE:
                    growth = (ub[2] - ub[0]) * (ub[3] - ub[1]) - (
                        (tile.core[2] - tile.core[0]) * (tile.core[3] - tile.core[1])
                    )
                    cand = (growth, idx, ub)
                    if best is None or cand[:2] < best[:2]:
                        best = cand
            if best is not None:
                t = bounded[best[1]]
                t.components.append(lbl)
                t.core = best[2]
                t.crop = _expand(best[2], context, w, h)
            else:
                bounded.append(InpaintTile([lbl], bounds, _expand(bounds, context, w, h)))
            continue

        for core_top in range(top, bottom, TILE_SIZE):
            core_bottom = min(core_top + TILE_SIZE, bottom)
            for core_left in range(left, right, TILE_SIZE):
                core_right = min(core_left + TILE_SIZE, right)
                sy, sx = np.nonzero(labels[core_top:core_bottom, core_left:core_right] == lbl)
                if sy.size > 0:
                    owned = (
                        core_left + int(sx.min()),
                        core_top + int(sy.min()),
                        core_left + int(sx.max()) + 1,
                        core_top + int(sy.max()) + 1,
                    )
                    split.append(
                        InpaintTile(
                            [lbl],
                            (core_left, core_top, core_right, core_bottom),
                            _expand(owned, context, w, h),
                        )
                    )

    bounded.extend(split)
    bounded.sort(key=lambda t: (t.core[1], t.core[0], t.core[3], t.core[2]))
    return labels, bounded


def composite_generated(
    output_rgb: np.ndarray,
    pending_mask: np.ndarray,
    labels: np.ndarray,
    tile: InpaintTile,
    generated_rgb: np.ndarray,
) -> None:
    left, top, right, bottom = tile.crop
    c_left, c_top, c_right, c_bottom = tile.core
    ext_l, ext_t = max(left, c_left - HALO_RING_RADIUS), max(top, c_top - HALO_RING_RADIUS)
    ext_r, ext_b = min(right, c_right + HALO_RING_RADIUS), min(bottom, c_bottom + HALO_RING_RADIUS)

    owned = np.zeros((ext_b - ext_t, ext_r - ext_l), dtype=np.uint8)
    owned_core = np.isin(labels[c_top:c_bottom, c_left:c_right], tile.components)
    owned[c_top - ext_t : c_bottom - ext_t, c_left - ext_l : c_right - ext_l] = (
        owned_core.astype(np.uint8) * 255
    )

    gen_core = generated_rgb[c_top - top : c_bottom - top, c_left - left : c_right - left]
    output_rgb[c_top:c_bottom, c_left:c_right][owned_core] = gen_core[owned_core]
    pending_mask[c_top:c_bottom, c_left:c_right][owned_core] = 0

    halo_ring = cv2.dilate(owned, _HALO_L1_KERNEL)
    halo_apply = (halo_ring != 0) & (owned == 0) & (pending_mask[ext_t:ext_b, ext_l:ext_r] < 127)
    if np.any(halo_apply):
        gen_ext = generated_rgb[ext_t - top : ext_b - top, ext_l - left : ext_r - left]
        output_rgb[ext_t:ext_b, ext_l:ext_r][halo_apply] = gen_ext[halo_apply]


def inpaint_remaining(
    output_rgb: np.ndarray,
    pending_mask: np.ndarray,
    context: int,
    crop_size_fn: Callable[[int, int], tuple[int, int] | None],
    inference_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    """Inpaint all pixels still marked in `pending_mask` in place on `output_rgb`."""
    h, w = output_rgb.shape[:2]
    labels, tiles = inpaint_tiles(pending_mask, context)
    for tile in tiles:
        left, top, right, bottom = tile.crop
        sz = crop_size_fn(right - left, bottom - top)
        if sz is not None:
            tile.crop = fixed_size_crop(tile.crop, sz, w, h)
        left, top, right, bottom = tile.crop
        cw, ch = right - left, bottom - top
        crop_img = np.ascontiguousarray(output_rgb[top:bottom, left:right])
        crop_mask = (pending_mask[top:bottom, left:right] >= 127).astype(np.uint8) * 255
        gen = inference_fn(crop_img, crop_mask)
        if gen.shape[:2] != (ch, cw):
            gen = np.asarray(Image.fromarray(gen).resize((cw, ch), Image.Resampling.LANCZOS))
        composite_generated(output_rgb, pending_mask, labels, tile, gen)
    return output_rgb


def inpaint_tiled(
    image_rgb: np.ndarray,
    mask_u8: np.ndarray,
    flat_fill_regions: Sequence[FlatFillRegion],
    context: int,
    crop_size_fn: Callable[[int, int], tuple[int, int] | None],
    inference_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    if mask_u8.shape != (h, w):
        raise ValueError(f"image and mask dimensions differ: {(w, h)} vs {mask_u8.shape}")

    output = image_rgb.copy()
    pending = mask_u8.copy()
    fill_uniform_regions(output, pending, mask_u8, flat_fill_regions)
    if not np.any(pending >= 127):
        return output
    return inpaint_remaining(output, pending, context, crop_size_fn, inference_fn)

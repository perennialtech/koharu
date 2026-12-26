"""LaMa-Halo dynamic-shape TensorRT-RTX inpainting model."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from koharu.runtime.hf import HuggingFaceFile, tensorrt_cache_dir
from koharu.runtime.trt import ShapeRange, Stream, TrtSession

MODEL_FILE = HuggingFaceFile(
    repository="perennialtech/lama-halo",
    revision="1f49b078a2619229ce7f1d398c24689e58e778be",
    filename="onnx/lama-halo-dynamic.onnx",
)

HALO_RING_RADIUS = 6
SIGNED_DIST_MAX = 64.0
SHAPES: tuple[tuple[int, int], ...] = ((512, 512), (512, 768), (768, 512), (768, 768))


def crop_size(width: int, height: int) -> tuple[int, int] | None:
    """Return the smallest engine `(width, height)` holding a `width x height` crop."""
    fits = [(ew, eh) for ew, eh in SHAPES if width <= ew and height <= eh]
    return min(fits, key=lambda pair: pair[0] * pair[1]) if fits else None


def symmetric_indices(length: int, output_length: int) -> np.ndarray:
    """Compute symmetric mirror indices matching `lama/processor.rs::symmetric_index`."""
    idx = np.arange(output_length, dtype=np.int64) % (length * 2)
    return np.where(idx < length, idx, length * 2 - idx - 1)


def signed_distance(mask: np.ndarray) -> np.ndarray:
    """Exact normalized 2D Euclidean signed distance in `[-1, 1]`."""
    fg = mask > 0.5
    if not np.any(fg):
        return np.full(mask.shape, -1.0, dtype=np.float32)
    if np.all(fg):
        return np.full(mask.shape, 1.0, dtype=np.float32)
    d_in = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d_out = cv2.distanceTransform((~fg).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.clip((d_in - d_out) / SIGNED_DIST_MAX, -1.0, 1.0).astype(np.float32)


def _l1_kernel(radius: int) -> np.ndarray:
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return ((np.abs(xx) + np.abs(yy)) <= radius).astype(np.uint8)


_HALO_KERNEL = _l1_kernel(HALO_RING_RADIUS)


class LaMaHalo:
    """Dynamic-shape TensorRT-RTX LaMa-Halo inpainter."""

    def __init__(self, device: int = 0, stream: Stream | None = None) -> None:
        self._owns_stream = stream is None
        self._stream = stream or Stream(device)
        self._session = TrtSession(
            MODEL_FILE.resolve(),
            tensorrt_cache_dir("lama-halo"),
            device=device,
            ranges=(
                ShapeRange("image", (1, 3, 512, 512), (1, 3, 768, 768), (1, 3, 768, 768)),
                ShapeRange("mask", (1, 1, 512, 512), (1, 1, 768, 768), (1, 1, 768, 768)),
                ShapeRange("signed_dist", (1, 1, 512, 512), (1, 1, 768, 768), (1, 1, 768, 768)),
            ),
        )

    def inference(self, image_rgb: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        """Inpaint one RGB uint8 crop `(H, W, 3)` with uint8 mask `(H, W)`."""
        height, width = image_rgb.shape[:2]
        if mask_u8.shape != (height, width):
            raise ValueError(
                f"image and mask dimensions differ: image={(width, height)}, mask={mask_u8.shape}"
            )
        size = crop_size(width, height)
        if size is None:
            return self._forward_resized(image_rgb, mask_u8)
        ew, eh = size

        ys = symmetric_indices(height, eh)
        xs = symmetric_indices(width, ew)
        padded_img = image_rgb[np.ix_(ys, xs)]
        planes = np.transpose(padded_img.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, ...]
        padded_mask = (mask_u8[np.ix_(ys, xs)] > 0).astype(np.float32)
        out_planes = self._session.run_numpy(
            inputs={
                "image": planes,
                "mask": padded_mask[None, None, ...],
                "signed_dist": signed_distance(padded_mask)[None, None, ...],
            },
            outputs={"output": ((1, 3, eh, ew), np.float32)},
            stream=self._stream,
        )["output"]

        cropped = out_planes[0, :, :height, :width]
        return np.rint(np.clip(np.transpose(cropped, (1, 2, 0)), 0.0, 1.0) * 255.0).astype(np.uint8)

    def _forward_resized(self, image_rgb: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        height, width = image_rgb.shape[:2]
        largest = SHAPES[-1][0]
        ratio = largest / max(width, height)
        rw, rh = int(width * ratio + 0.5), int(height * ratio + 0.5)
        small_img = np.asarray(
            Image.fromarray(image_rgb).resize((rw, rh), Image.Resampling.BICUBIC)
        )
        small_mask = np.asarray(Image.fromarray(mask_u8).resize((rw, rh), Image.Resampling.BICUBIC))
        small_out = self.inference(small_img, small_mask)
        out = np.asarray(
            Image.fromarray(small_out).resize((width, height), Image.Resampling.BICUBIC)
        ).copy()
        binary = (mask_u8 >= 127).astype(np.uint8) * 255
        keep_ring = cv2.dilate(binary, _HALO_KERNEL)
        outside = keep_ring == 0
        out[outside] = image_rgb[outside]
        return out

    def close(self) -> None:
        self._session.close()
        if self._owns_stream:
            self._stream.close()

"""Manga panel detection with `forkger/manga-panel-rfdetr` (Apache-2.0, 576x576)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from koharu.runtime.hf import HuggingFaceFile, tensorrt_cache_dir
from koharu.runtime.trt import Stream, TrtSession

MODEL_FILE = HuggingFaceFile(
    repository="forkger/manga-panel-rfdetr",
    revision="4affe8220ac7869e8b0ae9469364147ab9e7d7a5",
    filename="manga-panel-rfdetr-med-576.onnx",
)

NUM_LABELS = 5
PANEL_CLASS_INDEX = 1
NUM_QUERIES = 300
SIZE = 576
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
RECOMMENDED_PANEL_THRESHOLD = 0.45


@dataclass(slots=True)
class MangaPanelDetection:
    score: float
    bbox: tuple[float, float, float, float]


def preprocess_panel(image: Image.Image) -> np.ndarray:
    """Resize to 576x576 bilinear and ImageNet-normalize to `[1, 3, 576, 576]` float32."""
    if image.width <= 0 or image.height <= 0:
        raise ValueError("cannot detect panels in an empty image")
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    resized = rgb.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) * (1.0 / 255.0)
    chw = np.transpose(arr, (2, 0, 1))
    norm = (chw - MEAN) / STD
    return np.ascontiguousarray(norm[None, ...], dtype=np.float32)


def decode_panels(
    dets: np.ndarray,
    labels: np.ndarray,
    image_width: int,
    image_height: int,
    threshold: float,
) -> list[MangaPanelDetection]:
    """Decode panel boxes (class 1) above `threshold`, sorted by score descending."""
    dets = dets.reshape(NUM_QUERIES, 4)
    labels = labels.reshape(NUM_QUERIES, NUM_LABELS)
    logits = np.clip(labels[:, PANEL_CLASS_INDEX], -40.0, 40.0)
    scores = 1.0 / (1.0 + np.exp(-logits))
    keep = np.flatnonzero(scores >= threshold)
    if keep.size == 0:
        return []
    w = float(image_width)
    h = float(image_height)
    out: list[MangaPanelDetection] = []
    for idx in keep:
        cx, cy, bw, bh = dets[idx]
        cx_px, cy_px, bw_px, bh_px = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        x0 = max(0.0, min(w, cx_px - bw_px * 0.5))
        y0 = max(0.0, min(h, cy_px - bh_px * 0.5))
        x1 = max(0.0, min(w, cx_px + bw_px * 0.5))
        y1 = max(0.0, min(h, cy_px + bh_px * 0.5))
        if x1 > x0 and y1 > y0:
            out.append(MangaPanelDetection(score=float(scores[idx]), bbox=(x0, y0, x1, y1)))
    out.sort(key=lambda d: d.score, reverse=True)
    return out


class MangaPanelDetector:
    """TensorRT-RTX panel detector."""

    def __init__(self, device: int = 0, stream: Stream | None = None) -> None:
        self._owns_stream = stream is None
        self._stream = stream or Stream(device)
        self._session = TrtSession(
            MODEL_FILE.resolve(), tensorrt_cache_dir("manga-panel-detector"), device=device
        )

    def inference(
        self, image: Image.Image, threshold: float = RECOMMENDED_PANEL_THRESHOLD
    ) -> list[MangaPanelDetection]:
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("panel detector threshold must be between 0 and 1")
        out = self._session.run_numpy(
            inputs={"input": preprocess_panel(image)},
            outputs={
                "dets": ((NUM_QUERIES, 4), np.float32),
                "labels": ((NUM_QUERIES, NUM_LABELS), np.float32),
            },
            stream=self._stream,
        )
        return decode_panels(out["dets"], out["labels"], image.width, image.height, threshold)

    def close(self) -> None:
        self._session.close()
        if self._owns_stream:
            self._stream.close()

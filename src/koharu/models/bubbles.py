"""Comic speech-bubble detection with ogkalu's RT-DETRv2 FP16 ONNX checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from PIL import Image

from koharu.runtime.hf import HuggingFaceFile, tensorrt_cache_dir
from koharu.runtime.trt import Stream, TrtSession

MODEL_FILE = HuggingFaceFile(
    repository="perennialtech/comic-text-and-bubble-detector-onnx",
    revision="5e60da09a209a0955cdc3df8eef9910ab692e1a5",
    filename="comic-text-and-bubble-detector-fp16.onnx",
)

NUM_LABELS = 3
NUM_QUERIES = 300
SIZE = 640
RECOMMENDED_BUBBLE_THRESHOLD = 0.5


class ComicTextBubbleLabel(StrEnum):
    BUBBLE = "bubble"
    TEXT_BUBBLE = "text_bubble"
    TEXT_FREE = "text_free"


_INDEX_TO_LABEL = (
    ComicTextBubbleLabel.BUBBLE,
    ComicTextBubbleLabel.TEXT_BUBBLE,
    ComicTextBubbleLabel.TEXT_FREE,
)


@dataclass(slots=True)
class ComicTextBubbleDetection:
    label: ComicTextBubbleLabel
    score: float
    bbox: tuple[float, float, float, float]


def preprocess_bubbles(image: Image.Image) -> np.ndarray:
    """Resize to 640x640 bilinear and scale to `[0, 1]` planar RGB float32."""
    if image.width <= 0 or image.height <= 0:
        raise ValueError("cannot detect bubbles in an empty image")
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    resized = rgb.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) * (1.0 / 255.0)
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def postprocess_bubbles(
    logits: np.ndarray,
    pred_boxes: np.ndarray,
    image_width: int,
    image_height: int,
    threshold: float,
) -> list[ComicTextBubbleDetection]:
    """Focal-loss top-300 decoding matching RTDetrImageProcessor."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("bubble detector threshold must be between 0 and 1")
    flat_logits = logits.reshape(NUM_QUERIES * NUM_LABELS)
    boxes = pred_boxes.reshape(NUM_QUERIES, 4)
    scores = 1.0 / (1.0 + np.exp(-np.clip(flat_logits, -88.0, 88.0)))
    order = np.argsort(-scores, kind="stable")[:NUM_QUERIES]
    w, h = float(image_width), float(image_height)
    out: list[ComicTextBubbleDetection] = []
    for flat_idx in order:
        score = float(scores[flat_idx])
        if score <= threshold:
            break
        q = int(flat_idx) // NUM_LABELS
        cls = int(flat_idx) % NUM_LABELS
        cx, cy, bw, bh = boxes[q]
        hw, hh = float(bw) * 0.5, float(bh) * 0.5
        out.append(
            ComicTextBubbleDetection(
                label=_INDEX_TO_LABEL[cls],
                score=score,
                bbox=(
                    (float(cx) - hw) * w,
                    (float(cy) - hh) * h,
                    (float(cx) + hw) * w,
                    (float(cy) + hh) * h,
                ),
            )
        )
    return out


class ComicTextBubbleDetector:
    """TensorRT-RTX comic bubble detector."""

    def __init__(self, device: int = 0, stream: Stream | None = None) -> None:
        self._owns_stream = stream is None
        self._stream = stream or Stream(device)
        self._session = TrtSession(
            MODEL_FILE.resolve(),
            tensorrt_cache_dir("comic-text-and-bubble-detector"),
            device=device,
        )

    def inference(
        self, image: Image.Image, threshold: float = RECOMMENDED_BUBBLE_THRESHOLD
    ) -> list[ComicTextBubbleDetection]:
        out = self._session.run_numpy(
            inputs={"pixel_values": preprocess_bubbles(image)},
            outputs={
                "logits": ((NUM_QUERIES, NUM_LABELS), np.float32),
                "pred_boxes": ((NUM_QUERIES, 4), np.float32),
            },
            stream=self._stream,
        )
        return postprocess_bubbles(
            out["logits"], out["pred_boxes"], image.width, image.height, threshold
        )

    def close(self) -> None:
        self._session.close()
        if self._owns_stream:
            self._stream.close()

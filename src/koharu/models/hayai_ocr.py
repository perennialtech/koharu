"""Hayai OCR v2.8 Hypernova CJK on TensorRT-RTX (BF16 static-KV ScatterElements).

Torch-free TensorRT-RTX runner with dynamic `<bos>` / `<furigana>` prompting,
per-token log-probability scoring, and three inference modes:
  - ``"fast"`` (default): 2-pass confidence-gated cascade (1-pass ``auto`` ->
    single targeted retry at ``512``/``768``/``1024`` when ``min_logp <= -0.35``
    or ``len >= 36`` and higher resolution adds patches).
  - ``"max"``: multi-pass Bayesian MBR (``auto_bayes`` + selective ``768``/``1024``
    Pass-3 on dense/long crops).
  - ``"single"``: single-pass ``auto`` (``128..512``).
"""

from __future__ import annotations

import contextlib
import json
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from koharu.runtime.hf import HuggingFaceFile, tensorrt_cache_dir
from koharu.runtime.trt import DeviceBuffer, ShapeRange, Stream, TrtSession

REPO = "perennialtech/hayai-ocr-v2.8-hypernova-cjk"
REV = "c1ae9749d91074430fcc1a2072db99259fe0d92b"

CONFIG_FILE = HuggingFaceFile(REPO, REV, "config.json")
TOKENIZER_FILE = HuggingFaceFile(REPO, REV, "tokenizer.json")
VISION_FILE = HuggingFaceFile(REPO, REV, "onnx/hayai-ocr-vision-bf16.onnx")
DECODER_FILE = HuggingFaceFile(REPO, REV, "onnx/hayai-ocr-decoder-static-bf16.onnx")
TABLES_FILE = HuggingFaceFile(REPO, REV, "onnx/hayai-ocr-tables.safetensors")

SIGLIP_HIDDEN = 768
PATCH_SIZE = 16
POS_GRID = 16
D_MODEL = 512
N_LAYERS = 12
KV_HEADS = 2
HEAD_DIM = 64
ROPE_HALF = HEAD_DIM // 2
ROPE_AXIS_FREQS = ROPE_HALF // 2
ROPE_THETA = 10_000.0
DOWNSCALE = 2
FLOW_HEADS = 8
TEXT_ROPE_OFFSET = 64.0
# Keep ceil(patch_side / DOWNSCALE) <= TEXT_ROPE_OFFSET (vision RoPE coords 0..63 < 64.0).
MAX_PATCH_SIDE = int(TEXT_ROPE_OFFSET) * DOWNSCALE

AUTO_PATCH_TIERS = (128, 192, 256, 384, 512)
MIN_PATCHES = 64
MAX_SCALE = 2.5
MAX_BATCH = 12
MAX_NEW_TOKENS = 256
MAX_PATCHES = 1024
MAX_MERGED = 512
MAX_PREFILL_Q = MAX_MERGED + 1
MIN_CAP = 64
MAX_CAP = 768


@dataclass(slots=True)
class HostImageInput:
    pixel_values: np.ndarray  # (patches, 768) float32
    spatial_shape: tuple[int, int]  # (patch_h, patch_w)


def select_cap(m_vision: int) -> int:
    if m_vision <= 64:
        return 320
    if m_vision <= 256:
        return 512
    return MAX_CAP


def target_size(
    height: int, width: int, patch_budget: int, *, max_scale: float = MAX_SCALE
) -> tuple[int, int]:
    """Upstream `_naflex_target_size` binary search, clamped below `TEXT_ROPE_OFFSET`."""
    eps = 1e-5

    def scaled(scale: float, size: int) -> int:
        return max(PATCH_SIZE, math.ceil(size * scale / PATCH_SIZE) * PATCH_SIZE)

    def search(low: float, high: float, limit: int) -> float:
        while high - low >= eps:
            mid = 0.5 * (low + high)
            ph = scaled(mid, height) // PATCH_SIZE
            pw = scaled(mid, width) // PATCH_SIZE
            if ph <= MAX_PATCH_SIDE and pw <= MAX_PATCH_SIDE and ph * pw <= limit:
                low = mid
            else:
                high = mid
        return low

    scale = search(eps, max_scale, patch_budget)
    if (scaled(scale, height) // PATCH_SIZE) * (scaled(scale, width) // PATCH_SIZE) < MIN_PATCHES:
        scale = search(scale, 100.0, min(MIN_PATCHES, patch_budget))
    return scaled(scale, height), scaled(scale, width)


def budget(height: int, width: int, *, max_scale: float = MAX_SCALE) -> int:
    """Upstream v2.8 `auto` patch tier (`128..512`) tuned for `max_scale = 2.5`."""
    crop_h = float(max(height, 1))
    crop_w = float(max(width, 1))

    def tier(lim: int) -> tuple[int, float]:
        th, tw = target_size(height, width, lim, max_scale=max_scale)
        patches = (th // PATCH_SIZE) * (tw // PATCH_SIZE)
        scale = min(th / crop_h, tw / crop_w)
        return patches, scale

    n128, _ = tier(128)
    n192, s192 = tier(192)
    n256, s256 = tier(256)
    n384, s384 = tier(384)
    n512, _ = tier(512)

    if n128 == n512:
        return 128
    if n192 == n512:
        return 192
    if s384 < 0.72:
        return 512

    aspect = max(crop_h, crop_w) / min(crop_h, crop_w)
    is_square_ish = aspect <= 1.35
    is_horizontal = crop_w > crop_h * 1.15
    if (is_square_ish or is_horizontal) and s256 < 0.98 and n384 > n256:
        return 384
    if s192 >= 1.85 or n256 == n192:
        return 192
    return 256


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        append = curr.append
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            d = prev[j] + 1
            ins = curr[j - 1] + 1
            sub = prev[j - 1] + cost
            append(d if d < ins and d < sub else (ins if ins < sub else sub))
        prev = curr
    return prev[-1]


def _ned_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    m = max(len(a), len(b))
    return 1.0 - (_levenshtein(a, b) / m) if m else 1.0


def bayes_mbr_select(
    candidates: Sequence[tuple[str, int, dict[str, float]]],
    *,
    a_min: float = 1.0,
    a_mean: float = 2.0,
    a_sum: float = 0.5,
) -> tuple[str, int]:
    """Bayesian confidence-weighted Minimum Bayes Risk (MBR) selector across multi-tier outputs."""
    if not candidates:
        return "", 192
    if len(candidates) == 1:
        return candidates[0][0], candidates[0][1]
    preds = [c[0] for c in candidates]
    if len(set(preds)) == 1:
        best = max(candidates, key=lambda c: (c[2].get("mean_logp", 0.0), c[1]))
        return best[0], best[1]

    weights: list[float] = []
    logits_list: list[float] = []
    for _, _, sc in candidates:
        lg = (
            a_min * float(sc.get("min_logp", 0.0))
            + a_mean * float(sc.get("mean_logp", 0.0))
            + a_sum * float(sc.get("sum_logp", 0.0))
        )
        logits_list.append(lg)
        weights.append(math.exp(max(-40.0, min(0.0, lg))))

    best_idx = 0
    best_score = -1e18
    for i, (pi, ti, _) in enumerate(candidates):
        sc_sum = 0.0
        for j, (pj, _, _) in enumerate(candidates):
            sc_sum += weights[j] * _ned_sim(pi, pj)
        total = sc_sum + 1e-6 * logits_list[i] + 1e-9 * ti
        if total > best_score:
            best_score = total
            best_idx = i
    return candidates[best_idx][0], candidates[best_idx][1]


def preprocess_hayai_crop(
    image: Image.Image,
    patch_budget: int | None = None,
    *,
    max_scale: float = MAX_SCALE,
) -> HostImageInput:
    """Resize with Pillow bilinear to the NaFlex budget and patchify to `[-1, 1]`."""
    if image.width <= 0 or image.height <= 0:
        raise ValueError("cannot recognize an empty image")
    lim = (
        budget(image.height, image.width, max_scale=max_scale)
        if patch_budget is None
        else int(patch_budget)
    )
    th, tw = target_size(image.height, image.width, lim, max_scale=max_scale)
    ph, pw = th // PATCH_SIZE, tw // PATCH_SIZE
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if rgb.size != (tw, th):
        rgb = rgb.resize((tw, th), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) * (2.0 / 255.0) - 1.0  # (th, tw, 3)
    patches = arr.reshape(ph, PATCH_SIZE, pw, PATCH_SIZE, 3).transpose(0, 2, 1, 3, 4)
    flat = np.ascontiguousarray(patches.reshape(ph * pw, PATCH_SIZE * PATCH_SIZE * 3))
    return HostImageInput(pixel_values=flat, spatial_shape=(ph, pw))


def detect_repetition_loop(tokens: Sequence[int]) -> int | None:
    """Detect degenerate repetition tail and return truncated length to keep."""
    max_period = 24
    length = len(tokens)
    for period in range(1, max_period + 1):
        if period == 1:
            min_repeats, keep_copies = 16, 3
        elif period <= 3:
            min_repeats, keep_copies = 11, 1
        elif period <= 5:
            min_repeats, keep_copies = 8, 1
        else:
            min_repeats, keep_copies = 7, 1
        if length < period * min_repeats:
            continue
        unit = tokens[length - period :]
        repeats = 1
        pos = length - period
        while pos >= period and tokens[pos - period : pos] == unit:
            repeats += 1
            pos -= period
        if repeats >= min_repeats:
            return length - (repeats - keep_copies) * period
    return None


class HayaiTokenizer:
    """Pure-Python ByteLevel BPE decoder supporting v2.7 & v2.8 `<ruby>`/`<furigana>` tokens."""

    def __init__(self, data: dict) -> None:
        if data["model"]["type"] != "BPE" or data["decoder"]["type"] != "ByteLevel":
            raise ValueError("expected Hayai's byte-level BPE vocabulary")
        vocab: dict[str, int] = dict(data["model"]["vocab"])
        special: dict[str, int] = {}
        literal_added: dict[str, int] = {}
        for added in data["added_tokens"]:
            content = added["content"]
            tid = int(added["id"])
            if content in vocab and vocab[content] != tid:
                raise ValueError(f"conflicting ID for {content}")
            vocab[content] = tid
            if added.get("special"):
                if content in special:
                    raise ValueError(f"duplicate added token {content}")
                special[content] = tid
            else:
                if content in literal_added:
                    raise ValueError(f"duplicate added token {content}")
                literal_added[content] = tid

        escaped = 256
        alphabet: dict[str, int] = {}
        for byte in range(256):
            if (33 <= byte <= 126) or (161 <= byte <= 172) or (174 <= byte <= 255):
                ch = chr(byte)
            else:
                ch = chr(escaped)
                escaped += 1
            alphabet[ch] = byte

        pieces: list[bytes | None] = [None] * len(vocab)
        for token, tid in vocab.items():
            if tid < 0 or tid >= len(pieces) or pieces[tid] is not None:
                raise ValueError(f"invalid or duplicate Hayai token ID {tid}")
            if token in special:
                pieces[tid] = b""
            elif token in literal_added:
                pieces[tid] = token.encode("utf-8")
            else:
                pieces[tid] = bytes(alphabet[ch] for ch in token)

        self._pieces: list[bytes] = [p for p in pieces if p is not None]
        self.bos_token_id = special["<bos>"]
        self.eos_token_id = special["<eos>"]
        self.pad_token_id = special["<pad>"]
        self.furigana_token_id: int | None = special.get("<furigana>")

    @classmethod
    def from_file(cls, path: Path) -> HayaiTokenizer:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def __len__(self) -> int:
        return len(self._pieces)

    def decode(self, token_ids: Sequence[int]) -> str:
        buf = bytearray()
        n = len(self._pieces)
        for tid in token_ids:
            if tid < 0 or tid >= n:
                raise ValueError(f"invalid Hayai token ID {tid}")
            buf.extend(self._pieces[tid])
        return buf.decode("utf-8", errors="replace")


def gather_blocks(
    spatial_shapes: Sequence[tuple[int, int]],
    merged: Sequence[tuple[int, int]],
    patches: int,
    length: int,
) -> np.ndarray:
    r = DOWNSCALE
    out = np.empty((len(spatial_shapes), length, r * r), dtype=np.int64)
    tokens = np.arange(length, dtype=np.int64)
    for row, ((h, w), (_, mw)) in enumerate(zip(spatial_shapes, merged, strict=True)):
        stride = max(mw, 1)
        ty = tokens // stride
        tx = tokens % stride
        idx = 0
        for dy in range(r):
            sy = np.clip(ty * r + dy, 0, h - 1)
            for dx in range(r):
                sx = np.clip(tx * r + dx, 0, w - 1)
                out[row, :, idx] = row * patches + sy * w + sx
                idx += 1
    return np.ascontiguousarray(out)


def mix_indices(merged: Sequence[tuple[int, int]], length: int) -> np.ndarray:
    out = np.empty((len(merged), length, 9), dtype=np.int64)
    tokens = np.arange(length, dtype=np.int64)
    for row, (h, w) in enumerate(merged):
        last_y = max(h - 1, 0)
        last_x = max(w - 1, 0)
        stride = max(w, 1)
        ty = tokens // stride
        tx = tokens % stride
        ys = (np.maximum(ty - 1, 0), np.minimum(ty, last_y), np.minimum(ty + 1, last_y))
        xs = (np.maximum(tx - 1, 0), np.minimum(tx, last_x), np.minimum(tx + 1, last_x))
        idx = 0
        for sy in ys:
            for sx in xs:
                out[row, :, idx] = row * length + sy * w + sx
                idx += 1
    return np.ascontiguousarray(out)


def expand_dual_causal_mask(merged: Sequence[tuple[int, int]], length: int) -> np.ndarray:
    half = FLOW_HEADS // 2
    out = np.full((len(merged), FLOW_HEADS, length, length), -np.inf, dtype=np.float32)
    q = np.arange(length, dtype=np.int64)[:, None]
    k = np.arange(length, dtype=np.int64)[None, :]
    for row, (h, w) in enumerate(merged):
        h_c = max(h, 1)
        w_c = max(w, 1)
        valid = h_c * w_c
        horiz = ((q >= k) & (k < valid)) | ((q >= valid) & (k == 0))
        rank_q = (w_c - 1 - q % w_c) * h_c + q // w_c
        rank_k = (w_c - 1 - k % w_c) * h_c + k // w_c
        vert = ((rank_q >= rank_k) & (k < valid)) | ((q >= valid) & (k == 0))
        out[row, :half] = np.where(horiz, 0.0, -np.inf)
        out[row, half:] = np.where(vert, 0.0, -np.inf)
    return np.ascontiguousarray(out)


def aa_bilinear_weights(in_size: int, out_size: int) -> np.ndarray:
    """Dense `[out_size, in_size]` antialiased bilinear matrix matching PyTorch."""
    scale = in_size / out_size
    support = max(scale, 1.0)
    invscale = (1.0 / scale) if scale >= 1.0 else 1.0
    mat = np.zeros((out_size, in_size), dtype=np.float32)
    for i in range(out_size):
        center = scale * (i + 0.5)
        xmin = max(0, math.floor(center - support + 0.5))
        xmax = max(0, min(in_size, math.floor(center + support + 0.5)))
        taps = []
        for x in range(xmin, xmax):
            w = max(0.0, 1.0 - abs((x + 0.5 - center) * invscale))
            if w > 0.0:
                taps.append((x, w))
        inv = 1.0 / max(sum(w for _, w in taps), 1e-12)
        for x, w in taps:
            mat[i, x] = w * inv
    return mat


def interpolate_pos_embeddings(table: np.ndarray, height: int, width: int) -> np.ndarray:
    """Interpolate `[16, 16, 768]` position embeddings to `[height * width, 768]`."""
    if height == POS_GRID and width == POS_GRID:
        return table.reshape(POS_GRID * POS_GRID, SIGLIP_HIDDEN)
    wx = aa_bilinear_weights(POS_GRID, width)  # (width, 16)
    wy = aa_bilinear_weights(POS_GRID, height)  # (height, 16)
    grid = table.reshape(POS_GRID, POS_GRID, SIGLIP_HIDDEN)
    horiz = np.einsum("ox,yxc->yoc", wx, grid)
    out = np.einsum("oy,yxc->oxc", wy, horiz)
    return np.ascontiguousarray(out.reshape(height * width, SIGLIP_HIDDEN), dtype=np.float32)


def build_prefill_mask(merged: Sequence[tuple[int, int]], m_vision: int, cap: int) -> np.ndarray:
    q = m_vision + 1
    mask = np.full((len(merged), 1, q, cap), -np.inf, dtype=np.float32)
    for row, (h, w) in enumerate(merged):
        valid = h * w
        mask[row, 0, :, :valid] = 0.0
        mask[row, 0, m_vision, m_vision] = 0.0
    return np.ascontiguousarray(mask)


def _load_tables(path: Path, vocab_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Read `position_embedding` (F32) and `token_embeddings` (BF16 as uint16) without torch."""
    raw = path.read_bytes()
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_off = 8 + header_len

    pos_meta = header["position_embedding"]
    if pos_meta["dtype"] != "F32" or pos_meta["shape"] != [POS_GRID * POS_GRID, SIGLIP_HIDDEN]:
        raise RuntimeError(f"unexpected position_embedding tensor: {pos_meta}")
    p0, p1 = pos_meta["data_offsets"]
    pos = np.frombuffer(raw, dtype="<f4", count=(p1 - p0) // 4, offset=data_off + p0).copy()
    pos = pos.reshape(POS_GRID, POS_GRID, SIGLIP_HIDDEN)

    tok_meta = header["token_embeddings"]
    if tok_meta["dtype"] != "BF16" or tok_meta["shape"] != [vocab_size, D_MODEL]:
        raise RuntimeError(f"unexpected token_embeddings tensor: {tok_meta}")
    t0, t1 = tok_meta["data_offsets"]
    tok = np.frombuffer(raw, dtype="<u2", count=(t1 - t0) // 2, offset=data_off + t0).copy()
    tok = tok.reshape(vocab_size, D_MODEL)
    return pos, tok


class HayaiOcr:
    """TensorRT-RTX static-KV Hayai OCR v2.8 Hypernova CJK engine."""

    def __init__(
        self,
        device: int = 0,
        stream: Stream | None = None,
        *,
        model_dir: Path | None = None,
    ) -> None:
        if model_dir is not None:
            base = Path(model_dir)
            cfg_path = base / "config.json"
            tok_path = base / "tokenizer.json"
            vision_path = base / "onnx" / "hayai-ocr-vision-bf16.onnx"
            decoder_path = base / "onnx" / "hayai-ocr-decoder-static-bf16.onnx"
            tables_path = base / "onnx" / "hayai-ocr-tables.safetensors"
        else:
            cfg_path = CONFIG_FILE.resolve()
            tok_path = TOKENIZER_FILE.resolve()
            vision_path = VISION_FILE.resolve()
            decoder_path = DECODER_FILE.resolve()
            tables_path = TABLES_FILE.resolve()

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        vocab_size = int(cfg["vocab_size"])
        self.tokenizer = HayaiTokenizer.from_file(tok_path)
        if len(self.tokenizer) != vocab_size:
            raise RuntimeError(
                f"Hayai OCR vocabulary has {len(self.tokenizer)} entries, expected {vocab_size}"
            )
        if (
            int(cfg["d_model"]) != D_MODEL
            or int(cfg["n_layers"]) != N_LAYERS
            or int(cfg["d_vision"]) != SIGLIP_HIDDEN
        ):
            raise RuntimeError("Hayai OCR config dimensions do not match TRT export")

        self._vocab_size = vocab_size
        self._pos_emb, self._tok_emb = _load_tables(tables_path, vocab_size)

        ln_theta = math.log(ROPE_THETA)
        self._inv_freq = np.array(
            [math.exp(-((k * 2) / ROPE_HALF) * ln_theta) for k in range(ROPE_AXIS_FREQS)],
            dtype=np.float32,
        )
        steps = np.arange(MAX_NEW_TOKENS + 1, dtype=np.float32) + np.float32(TEXT_ROPE_OFFSET)
        angles = steps[:, None] * self._inv_freq[None, :]
        self._text_cos = np.ascontiguousarray(
            np.concatenate([np.cos(angles), np.cos(angles)], axis=-1), dtype=np.float32
        )
        self._text_sin = np.ascontiguousarray(
            np.concatenate([np.sin(angles), np.sin(angles)], axis=-1), dtype=np.float32
        )

        b_opt = min(4, MAX_BATCH)
        b_max = MAX_BATCH
        self._owns_stream = stream is None
        self._stream = stream or Stream(device)
        self._vision = TrtSession(
            vision_path,
            tensorrt_cache_dir("hayai-ocr-v28-vision"),
            device=device,
            ranges=(
                ShapeRange(
                    "pixel_values",
                    (1, 1, SIGLIP_HIDDEN),
                    (b_opt, 256, SIGLIP_HIDDEN),
                    (b_max, MAX_PATCHES, SIGLIP_HIDDEN),
                ),
                ShapeRange(
                    "pos_embeds",
                    (1, 1, SIGLIP_HIDDEN),
                    (b_opt, 256, SIGLIP_HIDDEN),
                    (b_max, MAX_PATCHES, SIGLIP_HIDDEN),
                ),
                ShapeRange(
                    "vision_attn_mask", (1, 1, 1, 1), (b_opt, 1, 1, 256), (b_max, 1, 1, MAX_PATCHES)
                ),
                ShapeRange("gather_blocks", (1, 1, 4), (b_opt, 64, 4), (b_max, MAX_MERGED, 4)),
                ShapeRange("mix_indices", (1, 1, 9), (b_opt, 64, 9), (b_max, MAX_MERGED, 9)),
                ShapeRange(
                    "dual_causal_mask",
                    (1, FLOW_HEADS, 1, 1),
                    (b_opt, FLOW_HEADS, 64, 64),
                    (b_max, FLOW_HEADS, MAX_MERGED, MAX_MERGED),
                ),
                ShapeRange("bos_embed", (1, 1, D_MODEL), (b_opt, 1, D_MODEL), (b_max, 1, D_MODEL)),
            ),
        )

        def _decoder_ranges(q_opt: int, q_max: int) -> tuple[ShapeRange, ...]:
            return (
                ShapeRange(
                    "hidden_in", (1, 1, D_MODEL), (b_opt, q_opt, D_MODEL), (b_max, q_max, D_MODEL)
                ),
                ShapeRange(
                    "depth_residuals",
                    (N_LAYERS, 1, 1, D_MODEL),
                    (N_LAYERS, b_opt, q_opt, D_MODEL),
                    (N_LAYERS, b_max, q_max, D_MODEL),
                ),
                ShapeRange(
                    "cos", (1, 1, ROPE_HALF), (b_opt, q_opt, ROPE_HALF), (b_max, q_max, ROPE_HALF)
                ),
                ShapeRange(
                    "sin", (1, 1, ROPE_HALF), (b_opt, q_opt, ROPE_HALF), (b_max, q_max, ROPE_HALF)
                ),
                ShapeRange(
                    "attn_mask",
                    (1, 1, 1, MIN_CAP),
                    (b_opt, 1, q_opt, 320),
                    (b_max, 1, q_max, MAX_CAP),
                ),
                ShapeRange(
                    "past_k",
                    (N_LAYERS, 1, KV_HEADS, MIN_CAP, HEAD_DIM),
                    (N_LAYERS, b_opt, KV_HEADS, 320, HEAD_DIM),
                    (N_LAYERS, b_max, KV_HEADS, MAX_CAP, HEAD_DIM),
                ),
                ShapeRange(
                    "past_v",
                    (N_LAYERS, 1, KV_HEADS, MIN_CAP, HEAD_DIM),
                    (N_LAYERS, b_opt, KV_HEADS, 320, HEAD_DIM),
                    (N_LAYERS, b_max, KV_HEADS, MAX_CAP, HEAD_DIM),
                ),
                ShapeRange("write_pos", (1, 1), (b_opt, q_opt), (b_max, q_max)),
            )

        self._decoder = TrtSession(
            decoder_path,
            tensorrt_cache_dir("hayai-ocr-v28-decoder-static"),
            device=device,
            profiles=(_decoder_ranges(65, MAX_PREFILL_Q), _decoder_ranges(1, 1)),
        )

    def _run_subset(
        self,
        images: Sequence[Image.Image],
        indices: Sequence[int],
        tier_for_idx: dict[int, int],
        *,
        bos_id: int,
    ) -> dict[int, tuple[str, int, dict[str, float]]]:
        if not indices:
            return {}
        preprocessed = [
            preprocess_hayai_crop(images[i], patch_budget=tier_for_idx[i]) for i in indices
        ]
        order = sorted(
            range(len(indices)),
            key=lambda pos: preprocessed[pos].spatial_shape[0] * preprocessed[pos].spatial_shape[1],
        )
        out: dict[int, tuple[str, int, dict[str, float]]] = {}
        for start in range(0, len(order), MAX_BATCH):
            chunk = order[start : start + MAX_BATCH]
            batch = [preprocessed[pos] for pos in chunk]
            token_ids, scores = self._generate_batch(batch, bos_id=bos_id)
            for pos, ids, sc in zip(chunk, token_ids, scores, strict=True):
                orig_idx = indices[pos]
                out[orig_idx] = (self.tokenizer.decode(ids), tier_for_idx[orig_idx], sc)
        return out

    def inference(
        self,
        images: Sequence[Image.Image],
        *,
        furigana: bool = False,
        mode: str = "fast",
    ) -> list[str]:
        if not images:
            return []
        if mode not in ("fast", "max", "single"):
            raise ValueError(
                f"unsupported Hayai OCR mode {mode!r}; expected 'fast', 'max', or 'single'"
            )
        if furigana:
            if self.tokenizer.furigana_token_id is None:
                raise ValueError("loaded Hayai tokenizer does not define a <furigana> token")
            bos_id = self.tokenizer.furigana_token_id
        else:
            bos_id = self.tokenizer.bos_token_id

        n = len(images)
        all_idxs = list(range(n))

        if mode == "single":
            tiers = {i: budget(images[i].height, images[i].width) for i in all_idxs}
            p1 = self._run_subset(images, all_idxs, tiers, bos_id=bos_id)
            return [p1[i][0] for i in all_idxs]

        if mode == "fast":
            # Fast 2-pass cascade (2pass_med_lp35_conf): 1-pass auto -> single targeted retry
            # only when min_logp <= -0.35 or len >= 36 and higher tier yields strictly more patches.
            p1_tiers = {i: budget(images[i].height, images[i].width) for i in all_idxs}
            p1 = self._run_subset(images, all_idxs, p1_tiers, bos_id=bos_id)

            retry_idxs: list[int] = []
            retry_tiers: dict[int, int] = {}
            for i in all_idxs:
                pr1, t1, sc1 = p1[i]
                is_long = len(pr1) >= 36
                if not (is_long or sc1["min_logp"] <= -0.35):
                    continue
                h, w = images[i].height, images[i].width
                th1, tw1 = target_size(h, w, t1)
                n1 = (th1 // PATCH_SIZE) * (tw1 // PATCH_SIZE)
                if is_long or t1 >= 384:
                    th7, tw7 = target_size(h, w, 768)
                    s768 = min(th7 / max(1, h), tw7 / max(1, w))
                    t2 = 1024 if (s768 < 0.72 or len(pr1) >= 60 or t1 >= 512) else 768
                else:
                    t2 = 512
                th2, tw2 = target_size(h, w, t2)
                if (th2 // PATCH_SIZE) * (tw2 // PATCH_SIZE) <= n1:
                    continue
                retry_idxs.append(i)
                retry_tiers[i] = t2

            p2 = self._run_subset(images, retry_idxs, retry_tiers, bos_id=bos_id)
            texts = [""] * n
            for i in all_idxs:
                pr1, _, sc1 = p1[i]
                if i not in p2:
                    texts[i] = pr1
                    continue
                pr2, _, sc2 = p2[i]
                if sc2["min_logp"] >= sc1["min_logp"] - 0.05 or len(pr2) >= len(pr1) + 5:
                    texts[i] = pr2
                else:
                    texts[i] = pr1
            return texts

        # mode == "max": auto_bayes + selective Pass-3 (768, 1024) + Bayesian MBR selection.
        candidates: list[list[tuple[str, int, dict[str, float]]]] = [[] for _ in range(n)]

        def _append_tier(idxs: Sequence[int], tier: int) -> None:
            res = self._run_subset(images, idxs, {i: tier for i in idxs}, bos_id=bos_id)
            for i, cand in res.items():
                candidates[i].append(cand)

        _append_tier(all_idxs, 192)
        esc_idxs = [
            i
            for i in all_idxs
            if candidates[i][0][2]["min_logp"] <= -0.25 or len(candidates[i][0][0]) >= 36
        ]
        if esc_idxs:
            for tier in (256, 512):
                _append_tier(esc_idxs, tier)
            tb_idxs = [i for i in esc_idxs if len({c[0] for c in candidates[i]}) > 1]
            if tb_idxs:
                for tier in (128, 384):
                    _append_tier(tb_idxs, tier)

        p3_idxs: list[int] = []
        for i in all_idxs:
            best_txt, _ = bayes_mbr_select(candidates[i])
            p512_cands = [c for c in candidates[i] if c[1] == 512]
            ref_c = p512_cands[0] if p512_cands else candidates[i][0]
            ref_min_lp = ref_c[2]["min_logp"]
            h, w = images[i].height, images[i].width
            th5, tw5 = target_size(h, w, 512)
            n5 = (th5 // PATCH_SIZE) * (tw5 // PATCH_SIZE)
            s512 = min(th5 / max(1, h), tw5 / max(1, w))
            is_long = len(best_txt) >= 50 or len(ref_c[0]) >= 50
            is_dense_lowconf = (ref_min_lp <= -0.35) and (
                s512 < 0.90 or (h * w >= 55_000 and len(best_txt) >= 24)
            )
            if not (is_long or is_dense_lowconf):
                continue
            th10, tw10 = target_size(h, w, 1024)
            if (th10 // PATCH_SIZE) * (tw10 // PATCH_SIZE) > n5:
                p3_idxs.append(i)

        if p3_idxs:
            for tier in (768, 1024):
                _append_tier(p3_idxs, tier)

        return [bayes_mbr_select(candidates[i])[0] for i in all_idxs]

    def _build_prefill_rope(
        self, merged: Sequence[tuple[int, int]], m_vision: int
    ) -> tuple[np.ndarray, np.ndarray]:
        q = m_vision + 1
        cos = np.ones((len(merged), q, ROPE_HALF), dtype=np.float32)
        sin = np.zeros((len(merged), q, ROPE_HALF), dtype=np.float32)
        for row, (h, w) in enumerate(merged):
            yy, xx = np.mgrid[0:h, 0:w]
            ay = yy.reshape(-1, 1).astype(np.float32) * self._inv_freq[None, :]
            ax = xx.reshape(-1, 1).astype(np.float32) * self._inv_freq[None, :]
            n_vis = h * w
            cos[row, :n_vis, :ROPE_AXIS_FREQS] = np.cos(ay)
            sin[row, :n_vis, :ROPE_AXIS_FREQS] = np.sin(ay)
            cos[row, :n_vis, ROPE_AXIS_FREQS:] = np.cos(ax)
            sin[row, :n_vis, ROPE_AXIS_FREQS:] = np.sin(ax)
            cos[row, m_vision] = self._text_cos[0]
            sin[row, m_vision] = self._text_sin[0]
        return np.ascontiguousarray(cos), np.ascontiguousarray(sin)

    def _generate_batch(
        self, inputs: Sequence[HostImageInput], *, bos_id: int
    ) -> tuple[list[list[int]], list[dict[str, float]]]:
        rows = len(inputs)
        spatial_shapes = [inp.spatial_shape for inp in inputs]
        patches = max(h * w for h, w in spatial_shapes)
        merged = [
            ((h + DOWNSCALE - 1) // DOWNSCALE, (w + DOWNSCALE - 1) // DOWNSCALE)
            for h, w in spatial_shapes
        ]
        m_vision = max(1, max(h * w for h, w in merged))
        cap = select_cap(m_vision)

        pv_host = np.zeros((rows, patches, SIGLIP_HIDDEN), dtype=np.float32)
        pe_host = np.zeros((rows, patches, SIGLIP_HIDDEN), dtype=np.float32)
        vm_host = np.zeros((rows, 1, 1, patches), dtype=np.float32)
        for row, (inp, (h, w)) in enumerate(zip(inputs, spatial_shapes, strict=True)):
            vp = h * w
            pv_host[row, :vp] = inp.pixel_values
            pe_host[row, :vp] = interpolate_pos_embeddings(self._pos_emb, h, w)
            if vp < patches:
                vm_host[row, 0, 0, vp:] = -np.inf

        gb_host = gather_blocks(spatial_shapes, merged, patches, m_vision)
        mi_host = mix_indices(merged, m_vision)
        dc_host = expand_dual_causal_mask(merged, m_vision)
        bos_host = np.ascontiguousarray(
            np.broadcast_to(self._tok_emb[bos_id][None, None, :], (rows, 1, D_MODEL))
        )

        q_prefill = m_vision + 1
        kv_bytes = N_LAYERS * rows * KV_HEADS * cap * HEAD_DIM * 2
        with contextlib.ExitStack() as stack:

            def alloc(nbytes: int, *, zero: bool = False) -> DeviceBuffer:
                buf = (
                    DeviceBuffer.zeroed(nbytes, self._stream)
                    if zero
                    else DeviceBuffer.new(nbytes, self._stream)
                )
                stack.callback(buf.free)
                return buf

            def upload(arr: np.ndarray) -> DeviceBuffer:
                buf = DeviceBuffer.from_array(arr, self._stream)
                stack.callback(buf.free)
                return buf

            prefill_hidden = alloc(rows * q_prefill * D_MODEL * 2)
            depth_residuals = alloc(N_LAYERS * rows * q_prefill * D_MODEL * 2)
            k_a = alloc(kv_bytes, zero=True)
            v_a = alloc(kv_bytes, zero=True)
            k_b = alloc(kv_bytes)
            v_b = alloc(kv_bytes)
            next_id_buf = alloc(rows * 8)
            next_logp_buf = alloc(rows * 4)

            # 1. Vision + Projector + DepthFusion
            vis_inputs = {
                "pixel_values": (upload(pv_host), (rows, patches, SIGLIP_HIDDEN)),
                "pos_embeds": (upload(pe_host), (rows, patches, SIGLIP_HIDDEN)),
                "vision_attn_mask": (upload(vm_host), (rows, 1, 1, patches)),
                "gather_blocks": (upload(gb_host), (rows, m_vision, 4)),
                "mix_indices": (upload(mi_host), (rows, m_vision, 9)),
                "dual_causal_mask": (upload(dc_host), (rows, FLOW_HEADS, m_vision, m_vision)),
                "bos_embed": (upload(bos_host), (rows, 1, D_MODEL)),
            }
            self._vision.run(
                inputs=vis_inputs,
                outputs={"prefill_hidden": prefill_hidden, "depth_residuals": depth_residuals},
                stream=self._stream,
            )
            for buf, _ in vis_inputs.values():
                buf.free()

            # 2. Prefill
            prefill_cos, prefill_sin = self._build_prefill_rope(merged, m_vision)
            prefill_mask = build_prefill_mask(merged, m_vision, cap)
            prefill_wp = np.ascontiguousarray(
                np.broadcast_to(np.arange(q_prefill, dtype=np.int64)[None, :], (rows, q_prefill))
            )
            cos_buf = upload(prefill_cos)
            sin_buf = upload(prefill_sin)
            mask_buf = upload(prefill_mask)
            wp_buf = upload(prefill_wp)
            kv_shape = (N_LAYERS, rows, KV_HEADS, cap, HEAD_DIM)
            self._decoder.run(
                inputs={
                    "hidden_in": (prefill_hidden, (rows, q_prefill, D_MODEL)),
                    "depth_residuals": (depth_residuals, (N_LAYERS, rows, q_prefill, D_MODEL)),
                    "cos": (cos_buf, (rows, q_prefill, ROPE_HALF)),
                    "sin": (sin_buf, (rows, q_prefill, ROPE_HALF)),
                    "attn_mask": (mask_buf, (rows, 1, q_prefill, cap)),
                    "past_k": (k_a, kv_shape),
                    "past_v": (v_a, kv_shape),
                    "write_pos": (wp_buf, (rows, q_prefill)),
                },
                outputs={
                    "next_token_id": next_id_buf,
                    "next_token_logp": next_logp_buf,
                    "present_k": k_b,
                    "present_v": v_b,
                },
                stream=self._stream,
                profile=0,
            )
            prefill_hidden.free()
            depth_residuals.free()

            next_ids = next_id_buf.download(np.empty((rows,), dtype=np.int64), self._stream)
            next_lps = next_logp_buf.download(np.empty((rows,), dtype=np.float32), self._stream)
            eos, pad = self.tokenizer.eos_token_id, self.tokenizer.pad_token_id
            sum_logp = [float(lp) for lp in next_lps]
            min_logp = [min(0.0, float(lp)) for lp in next_lps]
            tok_cnt = [1] * rows
            finished = [int(t) in (eos, pad) for t in next_ids]
            tokens: list[list[int]] = [
                [] if done else [int(t)] for t, done in zip(next_ids, finished, strict=True)
            ]

            if not all(finished):
                # 3. Autoregressive step loop (async H2D + run, D2H sync per token)
                step_hidden = alloc(rows * D_MODEL * 2)
                zero_depth = alloc(N_LAYERS * rows * D_MODEL * 2, zero=True)
                step_embed = np.empty((rows, 1, D_MODEL), dtype=np.uint16)
                step_cos = np.empty((rows, 1, ROPE_HALF), dtype=np.float32)
                step_sin = np.empty((rows, 1, ROPE_HALF), dtype=np.float32)
                step_wp = np.empty((rows, 1), dtype=np.int64)
                step_mask = np.full((rows, 1, 1, cap), -np.inf, dtype=np.float32)
                for row, (h, w) in enumerate(merged):
                    step_mask[row, 0, 0, : h * w] = 0.0
                    step_mask[row, 0, 0, m_vision] = 0.0

                use_b_as_past = True
                for step in range(1, MAX_NEW_TOKENS):
                    if all(finished):
                        break
                    for row, tok in enumerate(next_ids):
                        tid = int(tok)
                        if not (0 <= tid < self._vocab_size):
                            tid = bos_id
                        step_embed[row, 0] = self._tok_emb[tid]
                    step_hidden.upload(step_embed, self._stream)

                    step_cos[:, 0, :] = self._text_cos[step]
                    step_sin[:, 0, :] = self._text_sin[step]
                    cos_buf.upload(step_cos, self._stream)
                    sin_buf.upload(step_sin, self._stream)

                    slot = m_vision + step
                    step_mask[:, 0, 0, slot] = 0.0
                    mask_buf.upload(step_mask, self._stream)
                    step_wp.fill(slot)
                    wp_buf.upload(step_wp, self._stream)

                    pk, pv, nk, nv = (k_b, v_b, k_a, v_a) if use_b_as_past else (k_a, v_a, k_b, v_b)
                    self._decoder.run(
                        inputs={
                            "hidden_in": (step_hidden, (rows, 1, D_MODEL)),
                            "depth_residuals": (zero_depth, (N_LAYERS, rows, 1, D_MODEL)),
                            "cos": (cos_buf, (rows, 1, ROPE_HALF)),
                            "sin": (sin_buf, (rows, 1, ROPE_HALF)),
                            "attn_mask": (mask_buf, (rows, 1, 1, cap)),
                            "past_k": (pk, kv_shape),
                            "past_v": (pv, kv_shape),
                            "write_pos": (wp_buf, (rows, 1)),
                        },
                        outputs={
                            "next_token_id": next_id_buf,
                            "next_token_logp": next_logp_buf,
                            "present_k": nk,
                            "present_v": nv,
                        },
                        stream=self._stream,
                        profile=1,
                    )
                    use_b_as_past = not use_b_as_past
                    next_id_buf.download(next_ids, self._stream)
                    next_logp_buf.download(next_lps, self._stream)

                    for row, (tok, lp_v) in enumerate(zip(next_ids, next_lps, strict=True)):
                        if finished[row]:
                            continue
                        lp = float(lp_v)
                        sum_logp[row] += lp
                        if lp < min_logp[row]:
                            min_logp[row] = lp
                        tok_cnt[row] += 1
                        t = int(tok)
                        if t in (eos, pad):
                            finished[row] = True
                        else:
                            tokens[row].append(t)
                            keep = detect_repetition_loop(tokens[row])
                            if keep is not None:
                                del tokens[row][keep:]
                                finished[row] = True

            scores = [
                {
                    "sum_logp": sum_logp[r],
                    "mean_logp": sum_logp[r] / max(1, tok_cnt[r]),
                    "min_logp": min_logp[r],
                    "tok_cnt": float(tok_cnt[r]),
                }
                for r in range(rows)
            ]
            return tokens, scores

    def close(self) -> None:
        self._vision.close()
        self._decoder.close()
        if self._owns_stream:
            self._stream.close()

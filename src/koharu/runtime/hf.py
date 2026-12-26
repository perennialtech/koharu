"""Pinned Hugging Face artifact downloads, cache paths, and DINOv3 license gate."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download, try_to_load_from_cache

DINOV3_LICENSE_URL = (
    "https://huggingface.co/perennialtech/koharu-layout-3-onnx/"
    "blob/bf784f89ca38e0bb7e4307698d297e3c650a161a/licenses/DINOv3.md"
)


def cache_root() -> Path:
    """Return Koharu's package cache root (`$XDG_CACHE_HOME/koharu/packages`)."""
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "koharu" / "packages"


def tensorrt_cache_dir(name: str) -> Path:
    """Return the per-model TensorRT-RTX engine/JIT cache directory."""
    return cache_root() / "tensorrt-engines" / name


def require_dinov3_license(accepted: bool) -> None:
    """Fail closed before downloading or loading `koharu-layout-3` weights."""
    if accepted:
        return
    raise RuntimeError(
        "koharu-layout-3 weights are derived from Meta DINOv3 and distributed under the "
        f"DINOv3 License ({DINOV3_LICENSE_URL}). Review the license and explicitly opt in "
        "before downloading weights by passing --accept-dinov3-license or setting "
        "KOHARU_ACCEPT_DINOV3_LICENSE=1."
    )


@dataclass(frozen=True, slots=True)
class HuggingFaceFile:
    """An immutable file snapshot hosted by Hugging Face."""

    repository: str
    revision: str
    filename: str
    repo_type: str = "model"

    def resolve(self) -> Path:
        """Return the local path to this pinned snapshot, downloading on cache miss."""
        hf_cache = cache_root() / "hf-hub"
        cached = try_to_load_from_cache(
            repo_id=self.repository,
            filename=self.filename,
            revision=self.revision,
            repo_type=self.repo_type,
            cache_dir=str(hf_cache),
        )
        if isinstance(cached, str) and Path(cached).is_file():
            return Path(cached)
        hf_cache.mkdir(parents=True, exist_ok=True)
        return Path(
            hf_hub_download(
                repo_id=self.repository,
                filename=self.filename,
                revision=self.revision,
                repo_type=self.repo_type,
                cache_dir=str(hf_cache),
            )
        )

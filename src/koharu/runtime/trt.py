"""Torch-free TensorRT-RTX 1.8 + CUDA runtime engine, scratch, and cache management.

Never imports `torch`: keeping PyTorch out of the server avoids ~850-900 MiB
of CUDA context and allocator VRAM on 10 GB GPUs co-tenanted with local LLMs.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import math
import os
import struct
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Retain up to 32 MiB in CUDA's default stream-ordered memory pool across
# synchronizations; `release_scratch` and last-session teardown trim to 0.
MEM_POOL_RELEASE_THRESHOLD = 32 * 1024 * 1024

_INIT_LOCK = threading.Lock()
_CUDART: Any = None
_TRT: Any = None
_TRT_LOGGER: Any = None
_TRT_RUNTIME: Any = None


def _cudart() -> Any:
    global _CUDART
    if _CUDART is None:
        from cuda.bindings import runtime as cudart  # type: ignore[import-not-found]

        _CUDART = cudart
    return _CUDART


def _trt() -> Any:
    global _TRT
    if _TRT is None:
        import tensorrt_rtx as trt  # type: ignore[import-not-found]

        _TRT = trt
    return _TRT


def _shared_trt_logger_and_runtime() -> tuple[Any, Any]:
    global _TRT_LOGGER, _TRT_RUNTIME
    with _INIT_LOCK:
        if _TRT_LOGGER is None:
            trt = _trt()
            _TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
            _TRT_RUNTIME = trt.Runtime(_TRT_LOGGER)
        return _TRT_LOGGER, _TRT_RUNTIME


def _check_cuda(result: Any, call: str) -> Any:
    cudart = _cudart()
    status, rest = (result[0], result[1:]) if isinstance(result, tuple) else (result, ())
    if status != cudart.cudaError_t.cudaSuccess:
        err_str = cudart.cudaGetErrorString(status)
        if isinstance(err_str, tuple):
            err_str = err_str[1]
        if isinstance(err_str, bytes):
            err_str = err_str.decode("utf-8", errors="replace")
        if status == cudart.cudaError_t.cudaErrorMemoryAllocation:
            raise RuntimeError(f"{call} failed: CUDA_ERROR_OUT_OF_MEMORY ({err_str})")
        raise RuntimeError(f"{call} failed: {err_str} ({status})")
    return rest[0] if len(rest) == 1 else (rest if rest else None)


def set_device(device: int) -> None:
    _check_cuda(_cudart().cudaSetDevice(device), "cudaSetDevice")


def probe_gpu(device: int = 0) -> tuple[int, int, int] | None:
    """Return `(cc_major, cc_minor, driver_version)` or `None` if no CUDA GPU is usable."""
    try:
        cudart = _cudart()
        count = _check_cuda(cudart.cudaGetDeviceCount(), "cudaGetDeviceCount")
        if count <= device:
            return None
        major = _check_cuda(
            cudart.cudaDeviceGetAttribute(
                cudart.cudaDeviceAttr.cudaDevAttrComputeCapabilityMajor, device
            ),
            "cudaDeviceGetAttribute(major)",
        )
        minor = _check_cuda(
            cudart.cudaDeviceGetAttribute(
                cudart.cudaDeviceAttr.cudaDevAttrComputeCapabilityMinor, device
            ),
            "cudaDeviceGetAttribute(minor)",
        )
        driver = _check_cuda(cudart.cudaDriverGetVersion(), "cudaDriverGetVersion")
        return int(major), int(minor), int(driver)
    except Exception:
        return None


def cuda_memory(device: int = 0) -> tuple[int, int]:
    """Return `(free_bytes, total_bytes)` on `device`."""
    set_device(device)
    free_b, total_b = _check_cuda(_cudart().cudaMemGetInfo(), "cudaMemGetInfo")
    return int(free_b), int(total_b)


def trim_mem_pool(device: int = 0) -> None:
    """Synchronize `device` and trim CUDA's default stream-ordered memory pool to 0."""
    try:
        cudart = _cudart()
        if cudart.cudaSetDevice(device)[0] != cudart.cudaError_t.cudaSuccess:
            return
        cudart.cudaDeviceSynchronize()
        err, pool = cudart.cudaDeviceGetDefaultMemPool(device)
        if err == cudart.cudaError_t.cudaSuccess and pool:
            cudart.cudaMemPoolTrimTo(pool, 0)
    except Exception:
        pass


class Stream:
    """Non-blocking CUDA stream bound to one device."""

    def __init__(self, device: int = 0) -> None:
        self.device = device
        self._closed = False
        cudart = _cudart()
        set_device(device)
        self.handle = _check_cuda(
            cudart.cudaStreamCreateWithFlags(cudart.cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags",
        )
        self.ptr = int(self.handle)
        err, pool = cudart.cudaDeviceGetDefaultMemPool(device)
        if err == cudart.cudaError_t.cudaSuccess and pool:
            with contextlib.suppress(Exception):
                cudart.cudaMemPoolSetAttribute(
                    pool,
                    cudart.cudaMemPoolAttr.cudaMemPoolAttrReleaseThreshold,
                    np.uint64(MEM_POOL_RELEASE_THRESHOLD),
                )

    def synchronize(self) -> None:
        _check_cuda(_cudart().cudaStreamSynchronize(self.handle), "cudaStreamSynchronize")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            with contextlib.suppress(Exception):
                _cudart().cudaStreamDestroy(self.handle)

    def __del__(self) -> None:
        self.close()


class DeviceBuffer:
    """Device allocation backed by `cudaMallocAsync` (stream) or `cudaMalloc` (sync)."""

    def __init__(self, ptr: int, nbytes: int, stream: Stream | None) -> None:
        self.ptr = ptr
        self.nbytes = nbytes
        self._stream = stream
        self._freed = False

    @classmethod
    def new_sync(cls, device: int, nbytes: int) -> DeviceBuffer:
        set_device(device)
        ptr = _check_cuda(_cudart().cudaMalloc(max(nbytes, 1)), "cudaMalloc")
        return cls(int(ptr), nbytes, None)

    @classmethod
    def new(cls, nbytes: int, stream: Stream) -> DeviceBuffer:
        set_device(stream.device)
        ptr = _check_cuda(
            _cudart().cudaMallocAsync(max(nbytes, 1), stream.handle),
            "cudaMallocAsync",
        )
        return cls(int(ptr), nbytes, stream)

    @classmethod
    def zeroed(cls, nbytes: int, stream: Stream) -> DeviceBuffer:
        buf = cls.new(nbytes, stream)
        if nbytes > 0:
            _check_cuda(
                _cudart().cudaMemsetAsync(buf.ptr, 0, nbytes, stream.handle),
                "cudaMemsetAsync",
            )
        return buf

    @classmethod
    def from_array(cls, array: np.ndarray, stream: Stream, *, sync: bool = False) -> DeviceBuffer:
        arr = np.ascontiguousarray(array)
        buf = cls.new(arr.nbytes, stream)
        buf.upload(arr, stream, sync=sync)
        return buf

    def upload(self, array: np.ndarray, stream: Stream, *, sync: bool = False) -> None:
        arr = np.ascontiguousarray(array)
        if arr.nbytes > self.nbytes:
            raise ValueError(f"upload of {arr.nbytes} bytes into a {self.nbytes} byte buffer")
        if arr.nbytes == 0:
            return
        cudart = _cudart()
        _check_cuda(
            cudart.cudaMemcpyAsync(
                self.ptr,
                arr.ctypes.data,
                arr.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                stream.handle,
            ),
            "cudaMemcpyAsync(H2D)",
        )
        if sync:
            stream.synchronize()

    def download(self, out: np.ndarray, stream: Stream, *, sync: bool = True) -> np.ndarray:
        if not out.flags["C_CONTIGUOUS"]:
            raise ValueError("download target array must be C-contiguous")
        if out.nbytes > self.nbytes:
            raise ValueError(f"download of {out.nbytes} bytes from a {self.nbytes} byte buffer")
        if out.nbytes == 0:
            return out
        cudart = _cudart()
        _check_cuda(
            cudart.cudaMemcpyAsync(
                out.ctypes.data,
                self.ptr,
                out.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                stream.handle,
            ),
            "cudaMemcpyAsync(D2H)",
        )
        if sync:
            stream.synchronize()
        return out

    def free(self) -> None:
        if self._freed:
            return
        self._freed = True
        try:
            cudart = _cudart()
            if self._stream is not None and not self._stream._closed:
                cudart.cudaFreeAsync(self.ptr, self._stream.handle)
            else:
                cudart.cudaFree(self.ptr)
        except Exception:
            pass

    def __del__(self) -> None:
        self.free()


@dataclass
class _SharedScratch:
    lock: threading.Lock
    buffer: DeviceBuffer | None = None
    generation: int = 0
    sessions: int = 0


_SCRATCH = _SharedScratch(lock=threading.Lock())


def release_scratch(device: int = 0) -> None:
    """Free the shared TensorRT activation scratch buffer and trim CUDA's mempool."""
    with _SCRATCH.lock:
        if _SCRATCH.buffer is not None:
            _SCRATCH.buffer.free()
            _SCRATCH.buffer = None
            _SCRATCH.generation += 1
    trim_mem_pool(device)


@dataclass(frozen=True, slots=True)
class ShapeRange:
    """Min/opt/max optimization profile bounds for one dynamic input tensor."""

    name: str
    min: tuple[int, ...]
    opt: tuple[int, ...]
    max: tuple[int, ...]


def _model_key(onnx_path: Path, profiles: Sequence[Sequence[ShapeRange]]) -> str:
    """Fast cache key from resolved ONNX/external-data path + stat metadata + profile bounds."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"{onnx_path} does not exist")
    h = hashlib.blake2b(digest_size=16)
    for path in (onnx_path, Path(f"{onnx_path}.data")):
        if path.is_file():
            resolved = path.resolve()
            st = resolved.stat()
            h.update(f"{resolved}:{st.st_size}:{st.st_mtime_ns}\0".encode())
    h.update(struct.pack("<Q", len(profiles)))
    for prof_idx, ranges in enumerate(profiles):
        h.update(struct.pack("<QQ", prof_idx, len(ranges)))
        for r in ranges:
            h.update(r.name.encode("utf-8"))
            for dims in (r.min, r.opt, r.max):
                h.update(struct.pack(f"<Q{len(dims)}q", len(dims), *dims))
    return h.hexdigest()[:16]


def _write_atomic(path: Path, data: bytes | memoryview) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".trt-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _trt_dtype_nbytes(dtype: Any) -> int:
    trt = _trt()
    return {
        trt.DataType.FLOAT: 4,
        trt.DataType.HALF: 2,
        trt.DataType.BF16: 2,
        trt.DataType.INT8: 1,
        trt.DataType.UINT8: 1,
        trt.DataType.INT32: 4,
        trt.DataType.INT64: 8,
        trt.DataType.BOOL: 1,
    }.get(dtype, 4)


def is_out_of_memory(exc: BaseException) -> bool:
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        msg = str(cur).lower()
        if any(
            marker in msg
            for marker in (
                "out of memory",
                "cuda_error_out_of_memory",
                "outofmemory",
                "not enough memory",
                "failed to allocate memory for requested buffer",
            )
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


class TrtSession:
    """One TensorRT-RTX engine with shared `USER_MANAGED` scratch and `.jit` cache."""

    def __init__(
        self,
        onnx_path: Path,
        cache_dir: Path,
        device: int = 0,
        ranges: Sequence[ShapeRange] = (),
        profiles: Sequence[Sequence[ShapeRange]] = (),
    ) -> None:
        if ranges and profiles:
            raise ValueError("specify either ranges or profiles, not both")
        effective_profiles: tuple[tuple[ShapeRange, ...], ...] = (
            tuple(tuple(p) for p in profiles) if profiles else ((tuple(ranges),) if ranges else ())
        )
        trt = _trt()
        set_device(device)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self._closed = False
        self._logger, self._runtime = _shared_trt_logger_and_runtime()

        key = f"{onnx_path.stem}-{_model_key(onnx_path, effective_profiles)}-rtx{trt.__version__}"
        self._engine = self._load_or_build_engine(
            onnx_path, effective_profiles, cache_dir / f"{key}.engine"
        )

        gpu_info = probe_gpu(device)
        if gpu_info is None:
            raise RuntimeError(f"CUDA device {device} is not available")
        major, minor, driver = gpu_info
        self._cache_path = cache_dir / f"{key}-sm{major}{minor}-driver{driver}.jit"
        cached_bytes = self._cache_path.read_bytes() if self._cache_path.is_file() else b""

        t0 = time.monotonic()
        rc = self._engine.create_runtime_config()
        rc.set_execution_context_allocation_strategy(
            trt.ExecutionContextAllocationStrategy.USER_MANAGED
        )
        self._runtime_cache = rc.create_runtime_cache()
        if cached_bytes:
            self._runtime_cache.deserialize(cached_bytes)
        rc.set_runtime_cache(self._runtime_cache)
        self._context = self._engine.create_execution_context(rc)
        if self._context is None:
            raise RuntimeError(f"failed to create TensorRT-RTX execution context for {onnx_path}")

        static_mem = int(self._engine.device_memory_size_v2)
        self._num_profiles = max(1, int(self._engine.num_optimization_profiles))
        logger.info(
            "created TensorRT-RTX execution context model=%s profiles=%d elapsed_ms=%d cached=%s "
            "max_device_memory_bytes=%d",
            onnx_path.name,
            self._num_profiles,
            int((time.monotonic() - t0) * 1000),
            bool(cached_bytes),
            static_mem,
        )
        self._save_runtime_cache()

        self._tensor_names: list[str] = []
        self._input_names: list[str] = []
        self._tensor_itemsize: dict[str, int] = {}
        is_dynamic = False
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            shape = tuple(int(d) for d in self._engine.get_tensor_shape(name))
            self._tensor_names.append(name)
            self._tensor_itemsize[name] = _trt_dtype_nbytes(self._engine.get_tensor_dtype(name))
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self._input_names.append(name)
                if any(d < 0 for d in shape):
                    is_dynamic = True

        self._is_dynamic = is_dynamic
        self._needed_bytes = 0 if is_dynamic else static_mem
        self._active_profile = 0
        self._seen_shapes: set[tuple[int, tuple[tuple[int, ...], ...]]] | None = (
            set() if is_dynamic else None
        )
        self._last_shapes: tuple[tuple[int, ...], ...] | None = None
        self._resolved_req_bytes: dict[str, int] = {}
        self._bound_memory: tuple[int, int, int] | None = None

        with _SCRATCH.lock:
            _SCRATCH.sessions += 1

    def _load_or_build_engine(
        self,
        onnx_path: Path,
        profiles: Sequence[Sequence[ShapeRange]],
        engine_path: Path,
    ) -> Any:
        if engine_path.is_file():
            try:
                engine = self._runtime.deserialize_cuda_engine(engine_path.read_bytes())
                if engine is not None:
                    return engine
            except Exception as exc:
                if is_out_of_memory(exc):
                    raise
                logger.warning("rebuilding unreadable cached TensorRT-RTX engine: %s", exc)

        trt = _trt()
        t0 = time.monotonic()
        builder = trt.Builder(self._logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, self._logger)
        if not parser.parse_from_file(str(onnx_path)):
            errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT-RTX ONNX parse failed for {onnx_path}: {errs}")
        config = builder.create_builder_config()
        for prof_ranges in profiles:
            profile = builder.create_optimization_profile()
            for r in prof_ranges:
                profile.set_shape(r.name, r.min, r.opt, r.max)
            config.add_optimization_profile(profile)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f"TensorRT-RTX failed to build engine for {onnx_path}")
        plan_bytes = bytes(plan)
        logger.info(
            "built TensorRT-RTX engine model=%s profiles=%d elapsed_ms=%d bytes=%d",
            onnx_path.name,
            max(1, len(profiles)),
            int((time.monotonic() - t0) * 1000),
            len(plan_bytes),
        )
        _write_atomic(engine_path, plan_bytes)
        engine = self._runtime.deserialize_cuda_engine(plan_bytes)
        if engine is None:
            raise RuntimeError(f"TensorRT-RTX failed to deserialize engine for {onnx_path}")
        return engine

    def run(
        self,
        inputs: Mapping[str, tuple[DeviceBuffer, Sequence[int]]],
        outputs: Mapping[str, DeviceBuffer],
        stream: Stream,
        *,
        profile: int = 0,
        sync: bool = False,
    ) -> None:
        set_device(self.device)
        with _SCRATCH.lock:
            if self._context is None:
                raise RuntimeError("TensorRT-RTX session is closed")
            if not (0 <= profile < self._num_profiles):
                raise ValueError(
                    f"invalid optimization profile {profile} (engine has {self._num_profiles})"
                )

            profile_changed = profile != self._active_profile
            if profile_changed:
                if not self._context.set_optimization_profile_async(profile, stream.ptr):
                    raise RuntimeError(
                        f"TensorRT-RTX failed to select optimization profile {profile}"
                    )
                self._active_profile = profile
                self._last_shapes = None

            input_shapes = tuple(
                tuple(int(d) for d in inputs[name][1]) for name in self._input_names
            )
            shapes_changed = self._last_shapes != input_shapes
            if shapes_changed:
                prev_shapes = self._last_shapes
                self._last_shapes = None
                for idx, name in enumerate(self._input_names):
                    shape = input_shapes[idx]
                    if (prev_shapes is None or prev_shapes[idx] != shape) and (
                        not self._context.set_input_shape(name, shape)
                    ):
                        raise RuntimeError(f"TensorRT-RTX rejected shape {shape} for input {name}")
                req_bytes: dict[str, int] = {}
                for name in self._tensor_names:
                    resolved = tuple(int(d) for d in self._context.get_tensor_shape(name))
                    if any(d < 0 for d in resolved):
                        raise RuntimeError(f"tensor {name} has unresolved shape {resolved}")
                    req_bytes[name] = math.prod(resolved) * self._tensor_itemsize[name]
                self._resolved_req_bytes = req_bytes
                if self._is_dynamic:
                    # Size activation scratch for the actual bound shapes rather than the
                    # static worst-case profile corners (e.g. impossible 1536x1536 buckets).
                    needed = int(self._context.update_device_memory_size_for_shapes())
                    if needed < 0:
                        raise RuntimeError(
                            "TensorRT-RTX update_device_memory_size_for_shapes failed"
                        )
                    self._needed_bytes = needed
                self._last_shapes = input_shapes

            needed = max(self._needed_bytes, 0)
            if needed == 0:
                mem_key = (_SCRATCH.generation, 0, 0)
            else:
                if _SCRATCH.buffer is None or _SCRATCH.buffer.nbytes < needed:
                    if _SCRATCH.buffer is not None:
                        stream.synchronize()
                        _SCRATCH.buffer.free()
                        _SCRATCH.buffer = None
                    _SCRATCH.generation += 1
                    _SCRATCH.buffer = DeviceBuffer.new_sync(self.device, needed)
                mem_key = (_SCRATCH.generation, _SCRATCH.buffer.ptr, _SCRATCH.buffer.nbytes)

            if self._bound_memory != mem_key or profile_changed or shapes_changed:
                _, ptr, size = mem_key
                self._context.set_device_memory(ptr, size)
                self._bound_memory = mem_key

            for name in self._tensor_names:
                buf = inputs[name][0] if name in inputs else outputs[name]
                needed_bytes = self._resolved_req_bytes[name]
                if buf.nbytes < needed_bytes:
                    raise RuntimeError(
                        f"tensor {name} needs {needed_bytes} bytes, buffer has {buf.nbytes}"
                    )
                self._context.set_tensor_address(name, buf.ptr)

            if not self._context.execute_async_v3(stream.ptr):
                raise RuntimeError("TensorRT-RTX execute_async_v3 failed")
            shape_key = (profile, input_shapes)
            new_shape = self._seen_shapes is not None and shape_key not in self._seen_shapes
            if sync or new_shape:
                stream.synchronize()
            if new_shape and self._seen_shapes is not None:
                self._seen_shapes.add(shape_key)
                self._save_runtime_cache()

    def run_numpy(
        self,
        inputs: Mapping[str, np.ndarray],
        outputs: Mapping[str, tuple[tuple[int, ...], Any]],
        stream: Stream,
        *,
        profile: int = 0,
    ) -> dict[str, np.ndarray]:
        """Upload host NumPy inputs, execute on `stream`, download outputs, and free buffers."""
        with contextlib.ExitStack() as stack:
            in_bufs: dict[str, tuple[DeviceBuffer, tuple[int, ...]]] = {}
            for name, arr in inputs.items():
                contig = np.ascontiguousarray(arr)
                buf = DeviceBuffer.from_array(contig, stream)
                stack.callback(buf.free)
                in_bufs[name] = (buf, contig.shape)

            out_bufs: dict[str, DeviceBuffer] = {}
            out_arrays: dict[str, np.ndarray] = {}
            for name, (shape, dtype) in outputs.items():
                arr = np.empty(shape, dtype=dtype)
                buf = DeviceBuffer.new(arr.nbytes, stream)
                stack.callback(buf.free)
                out_bufs[name] = buf
                out_arrays[name] = arr

            self.run(inputs=in_bufs, outputs=out_bufs, stream=stream, profile=profile)
            names = list(out_arrays)
            for idx, name in enumerate(names):
                out_bufs[name].download(out_arrays[name], stream, sync=(idx == len(names) - 1))
            return out_arrays

    def _save_runtime_cache(self) -> None:
        if self._runtime_cache is None or not self._runtime_cache.has_unserialized_changes():
            return
        try:
            blob = self._runtime_cache.serialize()
            if blob is not None:
                _write_atomic(self._cache_path, bytes(blob))
        except Exception as exc:
            logger.warning("failed to save TensorRT-RTX runtime cache: %s", exc)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._seen_shapes is not None:
            self._save_runtime_cache()
        self._context = None
        self._runtime_cache = None
        self._bound_memory = None
        self._engine = None
        self._runtime = None

        with _SCRATCH.lock:
            _SCRATCH.sessions = max(0, _SCRATCH.sessions - 1)
            empty = _SCRATCH.sessions == 0
            if empty and _SCRATCH.buffer is not None:
                _SCRATCH.buffer.free()
                _SCRATCH.buffer = None
                _SCRATCH.generation += 1
        if empty:
            trim_mem_pool(self.device)

    def __del__(self) -> None:
        self.close()

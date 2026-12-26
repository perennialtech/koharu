"""Lightweight NVRTC CUDA kernels for Torch-free GPU-resident `koharu-layout-3` strip ops.

Eliminates ~1.7 s/page of host-side BF16/FP16 conversion and >1 GB/page of PCIe
D2H/H2D traffic for strip upsampling, box projection, and `ink_prior` packing.
"""

from __future__ import annotations

import ctypes
import threading
from typing import Any

from koharu.runtime.trt import Stream, probe_gpu, set_device

_CUDA_SOURCE = r"""
typedef unsigned short u16;
typedef unsigned int u32;

__device__ __forceinline__ float decode_half_u16(u16 bits, int is_bf16) {
    if (is_bf16) {
        return __uint_as_float(((u32)bits) << 16);
    }
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

__device__ __forceinline__ u16 encode_half_f32(float x, int is_bf16) {
    if (is_bf16) {
        u32 u = __float_as_uint(x);
        u32 rounding = 0x7FFFu + ((u >> 16) & 1u);
        return (u16)((u + rounding) >> 16);
    }
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

extern "C" __global__ void larger_strip_half(
    const u16* __restrict__ ink_x4,
    u16* __restrict__ out_strip,
    int channels,
    int in_h,
    int in_w,
    int full_h,
    int full_w,
    int py0,
    int sh,
    int is_bf16
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = channels * sh * full_w;
    if (idx >= total) return;

    int x = idx % full_w;
    int rem = idx / full_w;
    int dy = rem % sh;
    int c = rem / sh;

    float y_scale = (float)(in_h - 1) / (float)(full_h - 1);
    float x_scale = (float)(in_w - 1) / (float)(full_w - 1);

    float u = (float)(py0 + dy) * y_scale;
    int u0 = (int)floorf(u);
    int u1 = u0 + 1 < in_h ? u0 + 1 : in_h - 1;
    float wy1 = u - (float)u0;
    float wy0 = 1.0f - wy1;

    float v = (float)x * x_scale;
    int v0 = (int)floorf(v);
    int v1 = v0 + 1 < in_w ? v0 + 1 : in_w - 1;
    float wx1 = v - (float)v0;
    float wx0 = 1.0f - wx1;

    int base = c * in_h * in_w;
    float p00 = decode_half_u16(ink_x4[base + u0 * in_w + v0], is_bf16);
    float p01 = decode_half_u16(ink_x4[base + u0 * in_w + v1], is_bf16);
    float p10 = decode_half_u16(ink_x4[base + u1 * in_w + v0], is_bf16);
    float p11 = decode_half_u16(ink_x4[base + u1 * in_w + v1], is_bf16);

    float val = (p00 * wx0 + p01 * wx1) * wy0 + (p10 * wx0 + p11 * wx1) * wy1;
    out_strip[idx] = encode_half_f32(val, is_bf16);
}

extern "C" __global__ void slice_y_strip_half(
    const u16* __restrict__ y_full,
    u16* __restrict__ y_strip,
    int full_h,
    int full_w,
    int py0,
    int sh
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = 3 * sh * full_w;
    if (idx >= total) return;

    int x = idx % full_w;
    int rem = idx / full_w;
    int dy = rem % sh;
    int c = rem / sh;

    y_strip[idx] = y_full[(c * full_h + (py0 + dy)) * full_w + x];
}

extern "C" __global__ void copy_ink_out_strip(
    const u16* __restrict__ ink_out_strip,
    u16* __restrict__ ink_prior,
    int full_h,
    int full_w,
    int sh,
    int oy0,
    int sy0,
    int valid_rows
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = 2 * valid_rows * full_w;
    if (idx >= total) return;

    int x = idx % full_w;
    int rem = idx / full_w;
    int dy = rem % valid_rows;
    int c = rem / valid_rows;

    u16 val = ink_out_strip[(c * sh + (oy0 + dy)) * full_w + x];
    ink_prior[(c * full_h + (sy0 + dy)) * full_w + x] = val;
}

extern "C" __global__ void paint_one_box_strip(
    const u16* __restrict__ last_strip,
    const float* __restrict__ read_row,
    float* __restrict__ out_strokes,
    float* __restrict__ out_outline,
    float* __restrict__ prior_slot,
    int sh,
    int full_w,
    int py0,
    int y_start,
    int rh,
    int ix0,
    int bw,
    int box_iy0,
    float bias0,
    float bias1,
    float low,
    int is_bf16
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rh * bw;
    if (idx >= total) return;

    int dx = idx % bw;
    int dy = idx / bw;
    int page_y = y_start + dy;
    int page_x = ix0 + dx;
    int strip_y = page_y - py0;
    int spatial = strip_y * full_w + page_x;
    int plane = sh * full_w;

    float acc0 = bias0;
    float acc1 = bias1;
    const float* r0 = read_row;
    const float* r1 = read_row + 192;
    for (int c = 0; c < 192; ++c) {
        float v = decode_half_u16(last_strip[c * plane + spatial], is_bf16);
        acc0 = fmaf(r0[c], v, acc0);
        acc1 = fmaf(r1[c], v, acc1);
    }

    int box_idx = (page_y - box_iy0) * bw + dx;
    out_strokes[box_idx] = acc0;
    out_outline[box_idx] = acc1;

    float z = fmaxf(fmaxf(acc0, acc1), low);
    int p_idx = page_y * full_w + page_x;
    float prev = prior_slot[p_idx];
    if (z > prev) {
        prior_slot[p_idx] = z;
    }
}

extern "C" __global__ void pack_prior_channel(
    const float* __restrict__ prior,
    u16* __restrict__ ink_prior_ch2,
    int plane,
    int is_bf16
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    float z = fmaxf(prior[idx], prior[plane + idx]);
    ink_prior_ch2[idx] = encode_half_f32(z, is_bf16);
}

extern "C" __global__ void fill_f32(float* __restrict__ buf, int count, float value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) buf[idx] = value;
}
"""

_KERNEL_NAMES = (
    "larger_strip_half",
    "slice_y_strip_half",
    "copy_ink_out_strip",
    "paint_one_box_strip",
    "pack_prior_channel",
    "fill_f32",
)


def _check(res: Any, ok: Any, call: str) -> Any:
    status, rest = (res[0], res[1:]) if isinstance(res, tuple) else (res, ())
    if status != ok:
        raise RuntimeError(f"{call} failed: {status}")
    return rest[0] if len(rest) == 1 else (rest if rest else None)


class Layout3CudaKernels:
    """Compiled NVRTC module for `koharu-layout-3` strip ops, cached per CUDA device."""

    def __init__(self, device: int = 0) -> None:
        from cuda.bindings import driver, nvrtc  # type: ignore[import-not-found]

        self._driver = driver
        set_device(device)
        info = probe_gpu(device)
        if info is None:
            raise RuntimeError(f"CUDA device {device} is not available")
        major, minor, _ = info
        arch = f"--gpu-architecture=compute_{major}{minor}".encode()
        ok_nvrtc = nvrtc.nvrtcResult.NVRTC_SUCCESS
        ok_drv = driver.CUresult.CUDA_SUCCESS

        prog = _check(
            nvrtc.nvrtcCreateProgram(_CUDA_SOURCE.encode("utf-8"), b"layout3.cu", 0, [], []),
            ok_nvrtc,
            "nvrtcCreateProgram",
        )
        try:
            (status,) = nvrtc.nvrtcCompileProgram(prog, 1, [arch])
            if status != ok_nvrtc:
                log_size = _check(
                    nvrtc.nvrtcGetProgramLogSize(prog), ok_nvrtc, "nvrtcGetProgramLogSize"
                )
                log_buf = b"\0" * int(log_size)
                nvrtc.nvrtcGetProgramLog(prog, log_buf)
                raise RuntimeError(
                    f"NVRTC compile failed ({status}): {log_buf.decode('utf-8', errors='replace')}"
                )
            ptx_size = _check(nvrtc.nvrtcGetPTXSize(prog), ok_nvrtc, "nvrtcGetPTXSize")
            ptx = bytearray(int(ptx_size))
            _check(nvrtc.nvrtcGetPTX(prog, ptx), ok_nvrtc, "nvrtcGetPTX")
        finally:
            nvrtc.nvrtcDestroyProgram(prog)

        self._module = _check(driver.cuModuleLoadData(bytes(ptx)), ok_drv, "cuModuleLoadData")
        self._fns = {
            name: _check(
                driver.cuModuleGetFunction(self._module, name.encode("ascii")),
                ok_drv,
                f"cuModuleGetFunction({name})",
            )
            for name in _KERNEL_NAMES
        }

    def launch(self, name: str, total: int, stream: Stream, *args: Any) -> None:
        """Launch a compiled kernel over `total` threads; pass pointers as `("ptr", addr)`."""
        if total <= 0:
            return
        block = 256
        grid = (total + block - 1) // block
        c_args = [
            ctypes.c_uint64(a[1])
            if isinstance(a, tuple)
            else (ctypes.c_float(a) if isinstance(a, float) else ctypes.c_int32(int(a)))
            for a in args
        ]
        ptr_arr = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(x) for x in c_args))
        _check(
            self._driver.cuLaunchKernel(
                self._fns[name],
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                stream.ptr,
                ctypes.addressof(ptr_arr),
                0,
            ),
            self._driver.CUresult.CUDA_SUCCESS,
            f"cuLaunchKernel({name})",
        )


_KERNEL_LOCK = threading.Lock()
_KERNELS_BY_DEVICE: dict[int, Layout3CudaKernels] = {}


def get_layout3_kernels(device: int = 0) -> Layout3CudaKernels:
    with _KERNEL_LOCK:
        k = _KERNELS_BY_DEVICE.get(device)
        if k is None:
            k = Layout3CudaKernels(device)
            _KERNELS_BY_DEVICE[device] = k
        return k

//! The CUDA memory and streams a [`crate::Session`] runs on.

use std::{
    ffi::{CStr, c_int, c_void},
    ptr,
    sync::Arc,
};

use anyhow::{Result, bail, ensure};
use koharu_tensorrt_sys as sys;

// Retain up to 256 MiB in CUDA's default stream-ordered memory pool across
// synchronizations so transient per-call buffers reuse VRAM without driver
// page-table churn; `release_scratch` and last-session teardown trim to 0.
const MEM_POOL_RELEASE_THRESHOLD: u64 = 256 * 1024 * 1024;

fn check(cudart: &sys::Cudart, status: sys::cudaError_t, call: &str) -> Result<()> {
    if status == sys::cudaSuccess {
        return Ok(());
    }
    // SAFETY: cudaGetErrorString returns a static NUL-terminated string.
    let reason = unsafe { CStr::from_ptr((cudart.get_error_string)(status)) }.to_string_lossy();
    bail!("{call} failed: {reason}")
}

pub(crate) fn set_device(device: u32) -> Result<()> {
    let cudart = crate::cudart()?;
    // SAFETY: plain CUDA runtime call.
    check(
        cudart,
        unsafe { (cudart.set_device)(c_int::try_from(device)?) },
        "cudaSetDevice",
    )
}

pub(crate) fn compute_capability(device: u32) -> Result<(i32, i32)> {
    let cudart = crate::cudart()?;
    let device = c_int::try_from(device)?;
    let (mut major, mut minor) = (0, 0);
    // SAFETY: the out-pointers are valid for the calls.
    unsafe {
        check(
            cudart,
            (cudart.device_get_attribute)(
                &mut major,
                sys::cudaDevAttrComputeCapabilityMajor,
                device,
            ),
            "cudaDeviceGetAttribute",
        )?;
        check(
            cudart,
            (cudart.device_get_attribute)(
                &mut minor,
                sys::cudaDevAttrComputeCapabilityMinor,
                device,
            ),
            "cudaDeviceGetAttribute",
        )?;
    }
    Ok((major, minor))
}

pub(crate) fn driver_version() -> Result<i32> {
    let cudart = crate::cudart()?;
    let mut version = 0;
    // SAFETY: the out-pointer is valid for the call.
    check(
        cudart,
        unsafe { (cudart.driver_get_version)(&mut version) },
        "cudaDriverGetVersion",
    )?;
    Ok(version)
}

/// Synchronizes `device` and returns unused memory held by CUDA's default
/// stream-ordered memory pool back to the driver.
pub(crate) fn trim_mem_pool(device: u32) {
    let Some(cudart) = sys::cudart() else {
        return;
    };
    let Ok(device) = c_int::try_from(device) else {
        return;
    };
    // SAFETY: plain CUDA runtime calls; teardown and scratch release are
    // best-effort and infallible.
    unsafe {
        if (cudart.set_device)(device) != sys::cudaSuccess {
            return;
        }
        let _ = (cudart.device_synchronize)();
        let mut pool = ptr::null_mut();
        if (cudart.device_get_default_mem_pool)(&mut pool, device) == sys::cudaSuccess
            && !pool.is_null()
        {
            let _ = (cudart.mem_pool_trim_to)(pool, 0);
        }
    }
}

#[derive(Debug)]
struct StreamInner {
    raw: sys::cudaStream_t,
    device: u32,
}

// SAFETY: a CUDA stream handle may be used from any thread.
unsafe impl Send for StreamInner {}
unsafe impl Sync for StreamInner {}

impl Drop for StreamInner {
    fn drop(&mut self) {
        if let Some(cudart) = sys::cudart() {
            // SAFETY: the stream is live and dropped once after every
            // stream-allocated `DeviceBuffer` referencing it has enqueued
            // `cudaFreeAsync`.
            unsafe { (cudart.stream_destroy)(self.raw) };
        }
    }
}

/// A non-blocking CUDA stream on the device current when it was created.
#[derive(Debug)]
pub struct Stream {
    inner: Arc<StreamInner>,
}

impl Stream {
    pub fn new(device: u32) -> Result<Self> {
        set_device(device)?;
        let cudart = crate::cudart()?;
        let device_i32 = c_int::try_from(device)?;
        let mut raw = ptr::null_mut();
        // SAFETY: the out-pointer is valid for the call.
        check(
            cudart,
            unsafe { (cudart.stream_create_with_flags)(&mut raw, sys::cudaStreamNonBlocking) },
            "cudaStreamCreateWithFlags",
        )?;
        let mut pool = ptr::null_mut();
        let threshold = MEM_POOL_RELEASE_THRESHOLD;
        // SAFETY: configures CUDA's default stream-ordered pool on `device`.
        unsafe {
            if (cudart.device_get_default_mem_pool)(&mut pool, device_i32) == sys::cudaSuccess
                && !pool.is_null()
            {
                let _ = (cudart.mem_pool_set_attribute)(
                    pool,
                    sys::cudaMemPoolAttrReleaseThreshold,
                    (&threshold as *const u64).cast(),
                );
            }
        }
        Ok(Self {
            inner: Arc::new(StreamInner { raw, device }),
        })
    }

    /// Waits for all work enqueued on the stream.
    pub fn synchronize(&self) -> Result<()> {
        let cudart = crate::cudart()?;
        // SAFETY: the stream is live.
        check(
            cudart,
            unsafe { (cudart.stream_synchronize)(self.inner.raw) },
            "cudaStreamSynchronize",
        )
    }

    pub(crate) fn raw(&self) -> sys::cudaStream_t {
        self.inner.raw
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A primitive type every bit pattern of which is a valid value, so device
/// bytes can be copied into it.
pub trait Element: Copy + sealed::Sealed {}

macro_rules! elements {
    ($($type:ty),*) => {
        $(
            impl sealed::Sealed for $type {}
            impl Element for $type {}
        )*
    };
}

elements!(f32, f64, i8, i16, i32, i64, u8, u16, u32, u64);

/// Device memory owned by Rust.
///
/// Buffers allocated on a [`Stream`] use CUDA's stream-ordered memory pool
/// (`cudaMallocAsync`/`cudaFreeAsync`) and must be used on that same stream.
/// Host transfers wait for the stream before returning, so a host slice is
/// never read or written after its borrow ends.
#[derive(Debug)]
pub struct DeviceBuffer {
    raw: *mut c_void,
    len: usize,
    stream: Option<Arc<StreamInner>>,
}

// SAFETY: device memory may be used from any thread.
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    /// Allocates `len` bytes synchronously on `device` (`cudaMalloc`), not
    /// tied to any single stream. Used internally for cross-stream scratch.
    pub(crate) fn new_sync(device: u32, len: usize) -> Result<Self> {
        set_device(device)?;
        let cudart = crate::cudart()?;
        let mut raw = ptr::null_mut();
        // SAFETY: the out-pointer is valid for the call.
        check(
            cudart,
            unsafe { (cudart.malloc)(&mut raw, len.max(1)) },
            "cudaMalloc",
        )?;
        Ok(Self {
            raw,
            len,
            stream: None,
        })
    }

    /// Allocates `len` uninitialized bytes on `stream` from CUDA's
    /// stream-ordered memory pool.
    pub fn new(len: usize, stream: &Stream) -> Result<Self> {
        set_device(stream.inner.device)?;
        let cudart = crate::cudart()?;
        let mut raw = ptr::null_mut();
        // SAFETY: the out-pointer and stream are live for the call.
        check(
            cudart,
            unsafe { (cudart.malloc_async)(&mut raw, len.max(1), stream.raw()) },
            "cudaMallocAsync",
        )?;
        Ok(Self {
            raw,
            len,
            stream: Some(Arc::clone(&stream.inner)),
        })
    }

    /// Allocates `len` zero-filled bytes on `stream` via `cudaMemsetAsync`
    /// without synchronizing the host.
    pub fn zeroed(len: usize, stream: &Stream) -> Result<Self> {
        let buffer = Self::new(len, stream)?;
        if len > 0 {
            let cudart = crate::cudart()?;
            // SAFETY: `buffer.raw` holds at least `len` bytes allocated on `stream`.
            check(
                cudart,
                unsafe { (cudart.memset_async)(buffer.raw, 0, len, stream.raw()) },
                "cudaMemsetAsync",
            )?;
        }
        Ok(buffer)
    }

    /// Allocates a buffer on `stream` and uploads `data` to it.
    pub fn from_slice<T: Element>(data: &[T], stream: &Stream) -> Result<Self> {
        let mut buffer = Self::new(std::mem::size_of_val(data), stream)?;
        buffer.upload(data, stream)?;
        Ok(buffer)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn same_stream(&self, stream: &Stream) -> bool {
        self.stream
            .as_ref()
            .is_none_or(|owner| Arc::ptr_eq(owner, &stream.inner))
    }

    /// Copies `data` to the start of the buffer, waiting for the stream.
    pub fn upload<T: Element>(&mut self, data: &[T], stream: &Stream) -> Result<()> {
        ensure!(
            self.same_stream(stream),
            "buffer was allocated on a different CUDA stream"
        );
        let bytes = std::mem::size_of_val(data);
        ensure!(
            bytes <= self.len,
            "upload of {bytes} bytes into a {} byte buffer",
            self.len
        );
        let cudart = crate::cudart()?;
        // SAFETY: the destination holds `bytes` bytes and the source is a live
        // slice; the stream is synchronized before the borrow of `data` ends.
        check(
            cudart,
            unsafe {
                (cudart.memcpy_async)(
                    self.raw,
                    data.as_ptr().cast(),
                    bytes,
                    sys::cudaMemcpyHostToDevice,
                    stream.raw(),
                )
            },
            "cudaMemcpyAsync",
        )?;
        // A copy from pageable memory may still be reading `data` when
        // cudaMemcpyAsync returns.
        stream.synchronize()
    }

    /// Copies the start of the buffer into `data`, waiting for the stream.
    pub fn download<T: Element>(&self, data: &mut [T], stream: &Stream) -> Result<()> {
        ensure!(
            self.same_stream(stream),
            "buffer was allocated on a different CUDA stream"
        );
        let bytes = std::mem::size_of_val(data);
        ensure!(
            bytes <= self.len,
            "download of {bytes} bytes from a {} byte buffer",
            self.len
        );
        let cudart = crate::cudart()?;
        // SAFETY: the source holds `bytes` bytes, `data` is a live slice of a
        // type valid for any bytes, and the stream is synchronized before its
        // borrow ends.
        check(
            cudart,
            unsafe {
                (cudart.memcpy_async)(
                    data.as_mut_ptr().cast(),
                    self.raw,
                    bytes,
                    sys::cudaMemcpyDeviceToHost,
                    stream.raw(),
                )
            },
            "cudaMemcpyAsync",
        )?;
        stream.synchronize()
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if let Some(cudart) = sys::cudart() {
            if let Some(stream) = &self.stream {
                // SAFETY: `self.raw` was allocated on `stream.raw` via
                // `cudaMallocAsync`, and `Arc<StreamInner>` keeps the stream
                // alive until after `cudaFreeAsync` returns.
                unsafe { (cudart.free_async)(self.raw, stream.raw) };
            } else {
                // SAFETY: the synchronous allocation is live and freed once.
                unsafe { (cudart.free)(self.raw) };
            }
        }
    }
}

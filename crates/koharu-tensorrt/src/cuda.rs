//! The CUDA memory and streams a [`crate::Session`] runs on.

use std::{
    ffi::{CStr, c_int, c_void},
    ptr, slice,
};

use anyhow::{Context as _, Result, bail, ensure};
use koharu_tensorrt_sys as sys;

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

/// A non-blocking CUDA stream on the device current when it was created.
#[derive(Debug)]
pub struct Stream {
    raw: sys::cudaStream_t,
}

// SAFETY: a CUDA stream handle may be used from any thread.
unsafe impl Send for Stream {}

impl Stream {
    pub fn new(device: u32) -> Result<Self> {
        set_device(device)?;
        let cudart = crate::cudart()?;
        let mut raw = ptr::null_mut();
        // SAFETY: the out-pointer is valid for the call.
        check(
            cudart,
            unsafe { (cudart.stream_create_with_flags)(&mut raw, sys::cudaStreamNonBlocking) },
            "cudaStreamCreateWithFlags",
        )?;
        Ok(Self { raw })
    }

    /// Waits for all work enqueued on the stream.
    pub fn synchronize(&self) -> Result<()> {
        let cudart = crate::cudart()?;
        // SAFETY: the stream is live.
        check(
            cudart,
            unsafe { (cudart.stream_synchronize)(self.raw) },
            "cudaStreamSynchronize",
        )
    }

    pub(crate) fn raw(&self) -> sys::cudaStream_t {
        self.raw
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Some(cudart) = sys::cudart() {
            // SAFETY: the stream is live and dropped once. Pending work still
            // completes after destruction.
            unsafe { (cudart.stream_destroy)(self.raw) };
        }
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
/// Host transfers are ordered on a [`Stream`] and wait for it before
/// returning, so a host slice is never read or written after its borrow
/// ends. Dropping the buffer frees it with `cudaFree`, which waits for work
/// still using it.
#[derive(Debug)]
pub struct DeviceBuffer {
    raw: *mut c_void,
    len: usize,
}

// SAFETY: device memory may be used from any thread.
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    /// Allocates `len` bytes on `device`, uninitialized.
    pub fn new(device: u32, len: usize) -> Result<Self> {
        set_device(device)?;
        let cudart = crate::cudart()?;
        let mut raw = ptr::null_mut();
        // SAFETY: the out-pointer is valid for the call.
        check(
            cudart,
            unsafe { (cudart.malloc)(&mut raw, len.max(1)) },
            "cudaMalloc",
        )?;
        Ok(Self { raw, len })
    }

    /// Allocates a buffer on `device` and uploads `data` to it on `stream`.
    pub fn from_slice<T: Element>(device: u32, data: &[T], stream: &Stream) -> Result<Self> {
        let mut buffer = Self::new(device, std::mem::size_of_val(data))?;
        buffer.upload(data, stream)?;
        Ok(buffer)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copies `data` to the start of the buffer, waiting for the stream.
    pub fn upload<T: Element>(&mut self, data: &[T], stream: &Stream) -> Result<()> {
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

    /// Enqueues a device-side zero-fill of the first `bytes` bytes on `stream`
    /// without synchronizing. Subsequent work on `stream` observes the zeros.
    pub fn zero_async(&mut self, bytes: usize, stream: &Stream) -> Result<()> {
        let bytes = checked_memset_bytes(bytes, self.len)?;
        if bytes == 0 {
            return Ok(());
        }
        let cudart = crate::cudart()?;
        // SAFETY: the destination holds at least `bytes` bytes and `stream` is live.
        check(
            cudart,
            unsafe { (cudart.memset_async)(self.raw, 0, bytes, stream.raw()) },
            "cudaMemsetAsync",
        )
    }

    /// Enqueues an asynchronous host-to-device copy of the first `count`
    /// elements from page-locked `data` on `stream` without synchronizing.
    ///
    /// The caller must synchronize `stream` before mutating or dropping `data`.
    pub fn upload_pinned_async<T: Element>(
        &mut self,
        data: &PinnedBuffer<T>,
        count: usize,
        stream: &Stream,
    ) -> Result<()> {
        let bytes = checked_transfer_bytes::<T>(count, data.len(), self.len)?;
        if bytes == 0 {
            return Ok(());
        }
        let cudart = crate::cudart()?;
        // SAFETY: `data` is page-locked memory with at least `count` elements
        // and `self` holds at least `bytes` bytes.
        check(
            cudart,
            unsafe {
                (cudart.memcpy_async)(
                    self.raw,
                    data.as_slice().as_ptr().cast(),
                    bytes,
                    sys::cudaMemcpyHostToDevice,
                    stream.raw(),
                )
            },
            "cudaMemcpyAsync",
        )
    }

    /// Enqueues an asynchronous device-to-host copy of the first `count`
    /// elements into page-locked `data` on `stream` without synchronizing.
    ///
    /// The caller must synchronize `stream` before reading or dropping `data`
    /// (or use [`crate::Session::run_and_download`], which synchronizes once
    /// after enqueueing both inference and the copy).
    pub fn download_pinned_async<T: Element>(
        &self,
        data: &mut PinnedBuffer<T>,
        count: usize,
        stream: &Stream,
    ) -> Result<()> {
        let bytes = checked_transfer_bytes::<T>(count, data.len(), self.len)?;
        if bytes == 0 {
            return Ok(());
        }
        let cudart = crate::cudart()?;
        // SAFETY: `self` holds at least `bytes` bytes and `data` is
        // page-locked memory with at least `count` elements of a type valid for
        // any bit pattern.
        check(
            cudart,
            unsafe {
                (cudart.memcpy_async)(
                    data.as_mut_slice().as_mut_ptr().cast(),
                    self.raw,
                    bytes,
                    sys::cudaMemcpyDeviceToHost,
                    stream.raw(),
                )
            },
            "cudaMemcpyAsync",
        )
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if let Some(cudart) = sys::cudart() {
            // SAFETY: the allocation is live and freed once.
            unsafe { (cudart.free)(self.raw) };
        }
    }
}

/// Page-locked (pinned) host memory allocated with `cudaMallocHost` for
/// asynchronous DMA transfers on a [`Stream`].
#[derive(Debug)]
pub struct PinnedBuffer<T: Element> {
    raw: *mut T,
    len: usize,
}

// SAFETY: page-locked host allocations may be used from any thread; Rust's
// borrowing rules mediate access to the underlying slice.
unsafe impl<T: Element> Send for PinnedBuffer<T> {}
unsafe impl<T: Element> Sync for PinnedBuffer<T> {}

impl<T: Element> PinnedBuffer<T> {
    /// Allocates `len` zero-initialized elements of page-locked host memory on
    /// `device`.
    pub fn new(device: u32, len: usize) -> Result<Self> {
        set_device(device)?;
        let cudart = crate::cudart()?;
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .context("pinned buffer size overflow")?;
        let mut raw = ptr::null_mut();
        // SAFETY: the out-pointer is valid for the call.
        check(
            cudart,
            unsafe { (cudart.malloc_host)(&mut raw, bytes.max(1)) },
            "cudaMallocHost",
        )?;
        // SAFETY: `cudaMallocHost` returns page-locked memory aligned for any
        // `Element` with at least `bytes.max(1)` bytes; zeroing ensures
        // `as_slice` never reads uninitialized memory.
        unsafe { ptr::write_bytes(raw.cast::<u8>(), 0, bytes) };
        Ok(Self {
            raw: raw.cast(),
            len,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `raw` is non-null, aligned, and initialized for `len` elements.
        unsafe { slice::from_raw_parts(self.raw, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `raw` is non-null, aligned, and uniquely borrowed for `len` elements.
        unsafe { slice::from_raw_parts_mut(self.raw, self.len) }
    }
}

impl<T: Element> Drop for PinnedBuffer<T> {
    fn drop(&mut self) {
        if let Some(cudart) = sys::cudart() {
            // SAFETY: the allocation is live and freed once.
            unsafe { (cudart.free_host)(self.raw.cast()) };
        }
    }
}

pub(crate) fn checked_transfer_bytes<T: Element>(
    count: usize,
    host_len: usize,
    device_len: usize,
) -> Result<usize> {
    ensure!(
        count <= host_len,
        "transfer of {count} elements exceeds pinned buffer length {host_len}"
    );
    let bytes = count
        .checked_mul(std::mem::size_of::<T>())
        .context("transfer size overflow")?;
    ensure!(
        bytes <= device_len,
        "transfer of {bytes} bytes exceeds device buffer length {device_len}"
    );
    Ok(bytes)
}

fn checked_memset_bytes(bytes: usize, device_len: usize) -> Result<usize> {
    ensure!(
        bytes <= device_len,
        "zero_async of {bytes} bytes exceeds device buffer length {device_len}"
    );
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_transfer_bytes_enforces_host_device_and_overflow_bounds() {
        assert_eq!(checked_transfer_bytes::<u16>(0, 0, 0).unwrap(), 0);
        assert_eq!(checked_transfer_bytes::<i64>(4, 4, 32).unwrap(), 32);
        assert_eq!(checked_transfer_bytes::<f32>(3, 8, 16).unwrap(), 12);

        assert!(checked_transfer_bytes::<i64>(5, 4, 64).is_err());
        assert!(checked_transfer_bytes::<i64>(4, 4, 31).is_err());
        assert!(checked_transfer_bytes::<i64>(usize::MAX, usize::MAX, usize::MAX).is_err());
    }

    #[test]
    fn checked_memset_bytes_rejects_oversized_zero_fill() {
        assert_eq!(checked_memset_bytes(0, 0).unwrap(), 0);
        assert_eq!(checked_memset_bytes(64, 64).unwrap(), 64);
        assert!(checked_memset_bytes(65, 64).is_err());
    }

    #[test]
    fn pinned_and_device_buffers_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DeviceBuffer>();
        assert_send_sync::<PinnedBuffer<f32>>();
        assert_send_sync::<PinnedBuffer<u16>>();
        assert_send_sync::<PinnedBuffer<i64>>();
    }
}

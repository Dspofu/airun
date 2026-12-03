//! Owned device and pinned-host memory.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{CudaError, Result};
use crate::ffi;
use crate::stream::Stream;

/// Pinned RAM this process holds now ([`DeviceBuffer::in_ram`] and
/// [`PinnedBuffer`]). The driver caps it well below the installed RAM on
/// Windows, so it is worth showing next to the RAM figures.
static PINNED: AtomicU64 = AtomicU64::new(0);

/// Bytes of pinned RAM allocated through this crate and not yet freed.
pub fn pinned_bytes() -> u64 {
    PINNED.load(Ordering::Relaxed)
}

/// Zeroed pinned blocks allocated ahead ([`prepin`]) for
/// [`DeviceBuffer::in_ram`] to take: (bytes, host address).
static PREPINNED: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
static PREPIN_JOB: std::sync::Mutex<Option<std::thread::JoinHandle<()>>> = std::sync::Mutex::new(None);

/// Starts pinning and zeroing `count` blocks of `bytes` on another thread,
/// for the KV caches a load is about to put in RAM: pinning and clearing
/// 7 GB took 1.5 s after the weights had uploaded, and the upload, bound by
/// the PCIe link, leaves the CPU idle meanwhile. A block that cannot be
/// pinned ends the run; in_ram then allocates the rest itself.
pub fn prepin(bytes: usize, count: usize) {
    release_prepinned();
    let job = std::thread::spawn(move || {
        for _ in 0..count {
            let mut host: *mut c_void = std::ptr::null_mut();
            // SAFETY: `host` is a valid out-parameter.
            if unsafe { ffi::airun_host_alloc(bytes as u64, &mut host) } != ffi::AIRUN_OK {
                break;
            }
            // SAFETY: a fresh allocation of exactly `bytes` that nothing else sees yet.
            unsafe { std::ptr::write_bytes(host as *mut u8, 0, bytes) };
            PREPINNED.lock().unwrap_or_else(|e| e.into_inner()).push((bytes, host as usize));
        }
    });
    *PREPIN_JOB.lock().unwrap_or_else(|e| e.into_inner()) = Some(job);
}

/// A [`prepin`] block of exactly `bytes`, once the pinning has finished.
fn take_prepinned(bytes: usize) -> Option<*mut c_void> {
    if let Some(job) = PREPIN_JOB.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = job.join();
    }
    let mut pool = PREPINNED.lock().unwrap_or_else(|e| e.into_inner());
    let i = pool.iter().position(|b| b.0 == bytes)?;
    Some(pool.swap_remove(i).1 as *mut c_void)
}

/// Frees the [`prepin`] blocks nothing took.
pub fn release_prepinned() {
    if let Some(job) = PREPIN_JOB.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = job.join();
    }
    for (_, host) in PREPINNED.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
        // SAFETY: allocated by prepin and owned by the pool alone.
        unsafe { ffi::airun_host_free(host as *mut c_void) };
    }
}

/// A typed allocation in one GPU's memory.
///
/// Freed on drop, on the device it was allocated on. `DeviceBuffer` is `Send`
/// but not `Sync`: a buffer can be handed to another thread, but concurrent use
/// would need external synchronization against the stream it is queued on.
pub struct DeviceBuffer<T> {
    ptr: *mut c_void,
    len: usize,
    device: i32,
    /// The pinned host allocation behind `ptr` when the buffer lives in RAM
    /// (see [`DeviceBuffer::in_ram`]); null for VRAM.
    host: *mut c_void,
    /// A range of another buffer's allocation ([`DeviceBuffer::view`]):
    /// nothing to free.
    borrowed: bool,
    _marker: PhantomData<T>,
}

// SAFETY: the pointer is an opaque device address with no thread affinity; the
// owning device is recorded so drop targets the right context.
unsafe impl<T: Send> Send for DeviceBuffer<T> {}

impl<T: Copy> DeviceBuffer<T> {
    /// Allocates `len` elements of uninitialized device memory.
    ///
    /// On allocation failure the free/total figures are re-queried so the error
    /// can say how far short the request fell.
    pub fn new(device: i32, len: usize) -> Result<Self> {
        let bytes = std::mem::size_of::<T>()
            .checked_mul(len)
            .ok_or_else(|| CudaError::Runtime {
                code: -1,
                name: "AIRUN_SIZE_OVERFLOW".into(),
                message: format!("allocation of {len} elements overflows a usize"),
            })?;

        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-parameter; `bytes` is the exact size wanted.
        let status = unsafe { ffi::airun_malloc(device, bytes as u64, &mut ptr) };
        if status != ffi::AIRUN_OK {
            let err = CudaError::from_status(status);
            if err.is_out_of_memory() {
                let (free, total) = crate::device::mem_info(device).unwrap_or((0, 0));
                return Err(CudaError::OutOfMemory {
                    device,
                    requested: bytes as u64,
                    free,
                    total,
                });
            }
            return Err(err);
        }

        Ok(Self {
            ptr,
            len,
            device,
            host: std::ptr::null_mut(),
            borrowed: false,
            _marker: PhantomData,
        })
    }

    /// `len` zeroed elements of pinned RAM that kernels on `device` read and
    /// write through PCIe (mapped memory), used like any device buffer. For
    /// data a pass touches only a part of, such as a KV cache whose filled
    /// cells are copied into VRAM before they are read.
    pub fn in_ram(device: i32, len: usize) -> Result<Self> {
        let bytes = std::mem::size_of::<T>() * len;
        let mut host: *mut c_void = std::ptr::null_mut();
        let ahead = take_prepinned(bytes);
        // SAFETY: `host` is a valid out-parameter.
        let status = match ahead {
            Some(h) => {
                host = h;
                ffi::AIRUN_OK
            }
            None => unsafe { ffi::airun_host_alloc(bytes as u64, &mut host) },
        };
        if status != ffi::AIRUN_OK {
            return Err(CudaError::Runtime {
                code: status as i32,
                name: "AIRUN_HOST_ALLOC".into(),
                message: format!(
                    "could not pin {} of RAM for a KV cache; close other programs, lower -c or --parallel, or use \
                     --alloc gpu",
                    crate::human_bytes(bytes as u64)
                ),
            });
        }
        if ahead.is_none() {
            // SAFETY: a fresh allocation of exactly `bytes`, not yet seen by any stream.
            unsafe { std::ptr::write_bytes(host as *mut u8, 0, bytes) };
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `host` is a live airun_host_alloc allocation; `ptr` a valid out-parameter.
        let status = unsafe { ffi::airun_host_device_ptr(device, host, &mut ptr) };
        if status != ffi::AIRUN_OK {
            // SAFETY: allocated above, freed once.
            unsafe { ffi::airun_host_free(host) };
            return Err(CudaError::from_status(status));
        }
        PINNED.fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(Self { ptr, len, device, host, borrowed: false, _marker: PhantomData })
    }

    /// Whether the buffer lives in RAM (see [`DeviceBuffer::in_ram`]).
    pub fn is_in_ram(&self) -> bool {
        !self.host.is_null()
    }

    /// Allocates and zeroes `len` elements.
    pub fn zeroed(device: i32, len: usize, stream: &Stream) -> Result<Self> {
        let buf = Self::new(device, len)?;
        buf.fill_zero(stream)?;
        Ok(buf)
    }

    /// Allocates and fills from a host slice.
    /// `len` elements at `offset` of `arena`, as a buffer that frees nothing.
    /// cudaMalloc rounds every large allocation up to 2 MiB (measured: 0.4
    /// MiB lost per 45.7 MB matrix, 1 MiB per 3 MB one), so a model's
    /// hundreds of tensors carved out of a few allocations leave that VRAM
    /// to weights.
    ///
    /// # Safety
    /// `arena` must outlive the view and every kernel that reads through it.
    pub unsafe fn view(arena: &DeviceBuffer<u8>, offset: usize, len: usize) -> Result<Self> {
        let bytes = len * std::mem::size_of::<T>();
        if offset > arena.len || bytes > arena.len - offset || !arena.host.is_null() {
            return Err(CudaError::Runtime { code: -1, name: "AIRUN_VIEW_TOO_LARGE".into(),
                message: "a tensor view exceeds its arena; this is a bug".into() });
        }
        Ok(Self { ptr: arena.offset_ptr(offset), len, device: arena.device, host: std::ptr::null_mut(),
            borrowed: true, _marker: PhantomData })
    }

    pub fn from_slice(device: i32, data: &[T], stream: &Stream) -> Result<Self> {
        let mut buf = Self::new(device, data.len())?;
        buf.copy_from_host(data, stream)?;
        stream.synchronize()?;
        Ok(buf)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn bytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr
    }

    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Device pointer at an element offset, for kernels that consume a sub-range.
    ///
    /// # Panics
    /// If `offset` is past the end of the buffer.
    pub fn offset_ptr(&self, offset: usize) -> *mut c_void {
        assert!(
            offset <= self.len,
            "offset {offset} is past the end of a {}-element buffer",
            self.len
        );
        // SAFETY: bounds-checked above; the result stays within the allocation
        // (one-past-the-end is allowed and only ever passed as a length-0 range).
        unsafe { (self.ptr as *mut u8).add(offset * std::mem::size_of::<T>()) as *mut c_void }
    }

    /// Queues a host-to-device copy. The source must stay alive until the stream
    /// is synchronized.
    pub fn copy_from_host(&mut self, data: &[T], stream: &Stream) -> Result<()> {
        if data.len() > self.len {
            return Err(CudaError::Runtime {
                code: -1,
                name: "AIRUN_COPY_TOO_LARGE".into(),
                message: format!(
                    "cannot copy {} elements into a {}-element buffer",
                    data.len(),
                    self.len
                ),
            });
        }
        if data.is_empty() {
            return Ok(());
        }
        // SAFETY: source and destination are both valid for the byte count, which
        // is bounded by the destination length checked above.
        ffi::check(unsafe {
            ffi::airun_memcpy_h2d(
                self.ptr,
                data.as_ptr() as *const c_void,
                (data.len() * std::mem::size_of::<T>()) as u64,
                stream.raw(),
            )
        })
    }

    /// Queues a bounded upload into a subrange. Keep the source alive and
    /// unchanged until stream completion, as with `copy_from_host`.
    pub fn copy_from_host_at(&self, offset: usize, data: &[T], stream: &Stream) -> Result<()> {
        if offset > self.len || data.len() > self.len - offset {
            return Err(CudaError::Runtime { code: -1, name: "AIRUN_COPY_TOO_LARGE".into(),
                message: "upload exceeds buffer bounds; reduce the upload or enlarge the buffer".into() });
        }
        if data.is_empty() { return Ok(()); }
        // SAFETY: destination range is checked above; caller retains the source
        // through stream completion, matching the other asynchronous copies.
        ffi::check(unsafe { ffi::airun_memcpy_h2d(self.offset_ptr(offset),
            data.as_ptr().cast(), std::mem::size_of_val(data) as u64, stream.raw()) })
    }

    /// Copies the whole buffer back to the host, synchronizing before returning.
    pub fn to_vec(&self, stream: &Stream) -> Result<Vec<T>>
    where
        T: Default,
    {
        let mut out = vec![T::default(); self.len];
        self.copy_to_host(&mut out, stream)?;
        stream.synchronize()?;
        Ok(out)
    }

    /// Queues a device-to-host copy into `dst`.
    pub fn copy_to_host(&self, dst: &mut [T], stream: &Stream) -> Result<()> {
        let n = dst.len().min(self.len);
        if n == 0 {
            return Ok(());
        }
        // SAFETY: the byte count is clamped to the smaller of the two buffers.
        ffi::check(unsafe {
            ffi::airun_memcpy_d2h(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                (n * std::mem::size_of::<T>()) as u64,
                stream.raw(),
            )
        })
    }

    /// Queues a device-to-host copy of `dst.len()` elements starting at `offset`.
    pub fn copy_to_host_at(&self, offset: usize, dst: &mut [T], stream: &Stream) -> Result<()> {
        if offset > self.len || dst.len() > self.len - offset {
            return Err(CudaError::Runtime { code: -1, name: "AIRUN_COPY_TOO_LARGE".into(),
                message: "download exceeds buffer bounds; reduce the download or enlarge the buffer".into() });
        }
        if dst.is_empty() { return Ok(()); }
        // SAFETY: the source range is checked above.
        ffi::check(unsafe { ffi::airun_memcpy_d2h(dst.as_mut_ptr().cast(), self.offset_ptr(offset),
            std::mem::size_of_val(dst) as u64, stream.raw()) })
    }

    /// Copies from another buffer, which may live on a different device.
    pub fn copy_from_device(&mut self, src: &DeviceBuffer<T>, stream: &Stream) -> Result<()> {
        let n = src.len.min(self.len);
        if n == 0 {
            return Ok(());
        }
        let bytes = (n * std::mem::size_of::<T>()) as u64;
        // SAFETY: byte count clamped to the smaller allocation. The peer variant
        // handles the no-P2P case internally by staging through host memory.
        ffi::check(unsafe {
            if src.device == self.device || src.is_in_ram() || self.is_in_ram() {
                ffi::airun_memcpy_d2d(self.ptr, src.ptr, bytes, stream.raw())
            } else {
                ffi::airun_memcpy_peer(
                    self.ptr,
                    self.device,
                    src.ptr,
                    src.device,
                    bytes,
                    stream.raw(),
                )
            }
        })
    }

    pub fn fill_zero(&self, stream: &Stream) -> Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        // SAFETY: writes exactly the allocation's byte length.
        ffi::check(unsafe { ffi::airun_memset(self.ptr, 0, self.bytes() as u64, stream.raw()) })
    }
}

impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.ptr.is_null() || self.borrowed {
            return;
        }
        // SAFETY: the pointer came from airun_malloc on this device (or the
        // host allocation from airun_host_alloc) and is freed exactly once. A
        // failure here is unrecoverable and not worth panicking in a
        // destructor over -- process teardown reclaims it regardless.
        unsafe {
            if self.host.is_null() {
                ffi::airun_free(self.device, self.ptr);
            } else {
                ffi::airun_host_free(self.host);
                PINNED.fetch_sub((self.len * std::mem::size_of::<T>()) as u64, Ordering::Relaxed);
            }
        }
    }
}

impl<T> std::fmt::Debug for DeviceBuffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceBuffer")
            .field("device", &self.device)
            .field("len", &self.len)
            .field("bytes", &(self.len * std::mem::size_of::<T>()))
            .finish()
    }
}

/// Page-locked host memory.
///
/// Transfers from pinned memory run roughly twice as fast as from pageable
/// memory and can overlap with compute, which matters when streaming tens of
/// gigabytes of weights onto the GPU.
pub struct PinnedBuffer<T> {
    ptr: *mut c_void,
    len: usize,
    _marker: PhantomData<T>,
}

// SAFETY: pinned host memory is ordinary addressable memory with no affinity.
unsafe impl<T: Send> Send for PinnedBuffer<T> {}

impl<T: Copy + Default> PinnedBuffer<T> {
    pub fn new(len: usize) -> Result<Self> {
        let bytes = std::mem::size_of::<T>() * len;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-parameter.
        let status = unsafe { ffi::airun_host_alloc(bytes as u64, &mut ptr) };
        if status != ffi::AIRUN_OK {
            return Err(CudaError::Runtime {
                code: status as i32,
                name: "AIRUN_HOST_ALLOC".into(),
                message: format!(
                    "could not pin {} of RAM (page-locked memory, which Windows caps); close other programs, \
                     or pin less KV cache with a smaller -c or --parallel, or --alloc gpu",
                    crate::human_bytes(bytes as u64)
                ),
            });
        }
        PINNED.fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(Self {
            ptr,
            len,
            _marker: PhantomData,
        })
    }

    pub fn as_slice(&self) -> &[T] {
        // SAFETY: the allocation holds `len` contiguous, initialized-or-Copy elements.
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: exclusive access via &mut self; the allocation holds `len` elements.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The allocation's host address, for asynchronous copies the caller
    /// orders against every other access.
    pub fn as_raw(&self) -> *mut c_void {
        self.ptr
    }

    /// The address a kernel on `device` reads this buffer through (it is
    /// allocated mapped). Every access crosses PCIe, so this suits data read
    /// sparsely, not streamed.
    pub fn device_ptr(&self, device: i32) -> Result<*const c_void> {
        let mut out: *mut c_void = std::ptr::null_mut();
        // SAFETY: `self.ptr` is a live airun_host_alloc allocation; `out` is a valid out-parameter.
        ffi::check(unsafe { ffi::airun_host_device_ptr(device, self.ptr, &mut out) })?;
        Ok(out)
    }
}

impl<T> Drop for PinnedBuffer<T> {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        // SAFETY: allocated by airun_host_alloc, freed exactly once.
        unsafe {
            ffi::airun_host_free(self.ptr);
        }
        PINNED.fetch_sub((self.len * std::mem::size_of::<T>()) as u64, Ordering::Relaxed);
    }
}

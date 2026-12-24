//! Rows from one GPU to another through mapped host memory: a verify's last to
//! the GPU that drafts (airun-core's head_share.rs), and the n-gram block's to
//! the one that runs its layer (ple_share.rs); see `kernels/relay.cu`. Each part
//! ends with a mark, one more than its last one or a number from the host, which
//! the other side waits for on the GPU: [`take`] may be queued long before.

use std::ffi::c_void;

#[cfg(not(airun_cuda))]
use crate::error::CudaError;
use crate::error::Result;
use crate::ffi::{self, Status};
use crate::stream::Stream;

#[cfg(airun_cuda)]
unsafe extern "C" {
    fn airun_relay_post(host: *mut c_void, rows: *const c_void, bytes: u64, seq: *mut c_void, mark: *mut c_void,
        stream: ffi::Stream) -> Status;
    fn airun_relay_take(rows: *mut c_void, host: *const c_void, bytes: u64, seq: *mut c_void, mark: *const c_void,
        stop: *mut c_void, stream: ffi::Stream) -> Status;
    fn airun_relay_take_numbered(rows: *mut c_void, host: *const c_void, bytes: u64, number: *const c_void,
        mark: *const c_void, stop: *mut c_void, stream: ffi::Stream) -> Status;
    fn airun_relay_fetch(rows: *mut c_void, host: *const c_void, bytes: u64, seq: *mut c_void, number: *const c_void,
        ready: *const c_void, stop: *mut c_void, stream: ffi::Stream) -> Status;
    fn airun_relay_pack(host: *mut c_void, x: *const c_void, rows: i32, d: i32, seq: *mut c_void, mark: *mut c_void,
        stream: ffi::Stream) -> Status;
    fn airun_relay_unpack(x: *mut c_void, packed: *const c_void, rows: i32, d: i32, stream: ffi::Stream) -> Status;
}

macro_rules! call {
    ($e:expr, $($unused:expr),*) => {{
        #[cfg(airun_cuda)]
        // SAFETY: the callers' doc comments state the buffer sizes each kernel
        // reads and writes; every pointer comes from a live buffer.
        unsafe { ffi::check($e) }
        #[cfg(not(airun_cuda))]
        {
            $( let _ = &$unused; )*
            Err(CudaError::NotBuiltWithCuda)
        }
    }};
}

/// Bytes of `rows` rows of `d` values as [`pack`] writes them.
pub fn packed_bytes(rows: usize, d: usize) -> usize {
    (rows * (2 * d + 4)).next_multiple_of(16)
}

/// `bytes` (a multiple of 16) at `rows` to `host`, as they are, then the mark.
/// `seq`: a u32 on this GPU, 0 before the first post; `mark`: a u32 in mapped
/// host memory.
pub fn post(host: *mut c_void, rows: *const c_void, bytes: usize, seq: *mut c_void, mark: *mut c_void,
    stream: &Stream) -> Result<()> {
    call!(airun_relay_post(host, rows, bytes as u64, seq, mark, stream.raw()), host, rows, bytes, seq, mark, stream)
}

/// Waits for the next mark, then `bytes` (a multiple of 16) at `host` into
/// `rows`. `seq`: a u32 on this GPU, 0 before the first take. A mark that does
/// not come in time leaves the rows alone and sets [`crate::pool::LOST`] in
/// `stop`, a u32 in mapped host memory ([`crate::pool::patience`]); with it set
/// nobody waits.
pub fn take(rows: *mut c_void, host: *const c_void, bytes: usize, seq: *mut c_void, mark: *const c_void,
    stop: *mut c_void, stream: &Stream) -> Result<()> {
    call!(airun_relay_take(rows, host, bytes as u64, seq, mark, stop, stream.raw()), rows, host, bytes, seq, mark, stop,
        stream)
}

/// [`take`] of the mark that `number`, a u32 in mapped host memory, names.
pub fn take_numbered(rows: *mut c_void, host: *const c_void, bytes: usize, number: *const c_void, mark: *const c_void,
    stop: *mut c_void, stream: &Stream) -> Result<()> {
    call!(airun_relay_take_numbered(rows, host, bytes as u64, number, mark, stop, stream.raw()), rows, host, bytes, number,
        mark, stop, stream)
}

/// `bytes` (a multiple of 16) at `host`, once the host has written them there
/// and then the u32 `number` into `ready` as well; `number` may name them long
/// before. The next mark of the [`pack`] with this `seq` is that number.
#[allow(clippy::too_many_arguments)]
pub fn fetch(rows: *mut c_void, host: *const c_void, bytes: usize, seq: *mut c_void, number: *const c_void,
    ready: *const c_void, stop: *mut c_void, stream: &Stream) -> Result<()> {
    call!(airun_relay_fetch(rows, host, bytes as u64, seq, number, ready, stop, stream.raw()), rows, host, bytes, seq, number,
        ready, stop, stream)
}

/// `rows` rows of `d` floats (a multiple of 8) as halves, each row scaled to
/// their range, into [`packed_bytes`] at `host`, then the mark. `seq`: two u32
/// on this GPU, 0 before the first.
pub fn pack(host: *mut c_void, x: *const c_void, rows: usize, d: usize, seq: *mut c_void, mark: *mut c_void,
    stream: &Stream) -> Result<()> {
    call!(airun_relay_pack(host, x, rows as i32, d as i32, seq, mark, stream.raw()), host, x, rows, d, seq, mark, stream)
}

/// Rows [`pack`] wrote, from device memory, as floats again.
pub fn unpack(x: *mut c_void, packed: *const c_void, rows: usize, d: usize, stream: &Stream) -> Result<()> {
    call!(airun_relay_unpack(x, packed, rows as i32, d as i32, stream.raw()), x, packed, rows, d, stream)
}

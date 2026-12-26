//! The best tokens of a Q6_K output head without reading all of it: a look at
//! every weight's two high bits bounds each logit, and only the tokens whose
//! bound reaches the best ones get their exact logit; see
//! `kernels/head_look.cu`. The matrix lies in two parts ([`split_rows`]).

use std::ffi::c_void;

#[cfg(not(airun_cuda))]
use crate::error::CudaError;
use crate::error::Result;
use crate::ffi::{self, Status};
use crate::stream::Stream;

#[cfg(airun_cuda)]
unsafe extern "C" {
    fn airun_head_look_bytes(k: i32) -> i64;
    fn airun_head_split(w: *const c_void, hi: *mut c_void, lo: *mut c_void, k: i32, to: *const i32, from: *const i32,
        count: i32, stream: ffi::Stream) -> Status;
    fn airun_head_look(hi: *const c_void, lo: *const c_void, xq: *const c_void, k: i32, n_rows: i32, n_tokens: i32,
        about: *mut c_void, upper: *mut c_void, stream: ffi::Stream) -> Status;
    fn airun_head_exact(hi: *const c_void, lo: *const c_void, xq: *const c_void, k: i32, n_rows: i32, n_tokens: i32,
        upper: *const c_void, top: *const c_void, floor: *mut c_void, out: *mut c_void, stream: ffi::Stream) -> Status;
}

/// The best logits a row that [`exact`] gets right, and in how many parts it
/// wants the look's estimates ranked: by [`crate::ops::topk_rows`] of
/// `tokens * PARTS` rows of `rows / PARTS` values, the best [`TOP`] of each.
pub const TOP: usize = 64;
pub const PARTS: usize = 4;

/// The fewest rows of a matrix worth a look, and enough for the ranking.
pub const MIN_ROWS: usize = 1024;

/// Floats of the ranking, as `topk_rows` leaves it, and of the scratch that
/// goes with it, a token.
pub const RANKED: usize = 2 * PARTS * TOP;
pub const FLOOR: usize = PARTS * TOP + 1;

/// The most tokens of one [`look`].
pub const TOKENS: usize = 8;

/// Bytes of the two parts of a row of `k` weights, or None for a width that
/// the kernels do not take (or a build without them).
pub fn row_bytes(k: usize) -> Option<(usize, usize)> {
    #[cfg(airun_cuda)]
    // SAFETY: pure arithmetic on the argument.
    let hi = unsafe { airun_head_look_bytes(i32::try_from(k).unwrap_or(0)) };
    #[cfg(not(airun_cuda))]
    let hi = 0i64;
    (hi > 0).then_some((hi as usize, k / 2))
}

/// Q6_K rows of `k` weights as the two parts, `hi` and `lo` ([`row_bytes`] a
/// row): the high bits of every superblock, then the scales of all, then their
/// `d`; and the low bits.
pub fn split_rows(rows: &[u8], k: usize, hi: &mut [u8], lo: &mut [u8]) {
    const SUPER: usize = 210;
    let blocks = k / 256;
    let (high, low) = (hi.len() / (rows.len() / (blocks * SUPER)), k / 2);
    let parts = hi.chunks_exact_mut(high).zip(lo.chunks_exact_mut(low));
    for (row, (hi, lo)) in rows.chunks_exact(blocks * SUPER).zip(parts) {
        for (b, block) in row.chunks_exact(SUPER).enumerate() {
            lo[128 * b..][..128].copy_from_slice(&block[..128]);
            hi[64 * b..][..64].copy_from_slice(&block[128..192]);
            hi[64 * blocks + 16 * b..][..16].copy_from_slice(&block[192..208]);
            hi[80 * blocks + 2 * b..][..2].copy_from_slice(&block[208..]);
        }
        hi[82 * blocks..].fill(0);
    }
}

/// [`split_rows`] by the GPU that holds the Q6_K matrix `w`: its first `rows`
/// rows, into parts of at least as many.
pub fn split_first(w: *const c_void, k: usize, rows: usize, [hi, lo]: [*mut c_void; 2], stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: the caller's matrix and parts have these rows and live until the stream's work is done.
    unsafe {
        ffi::check(airun_head_split(w, hi, lo, k as i32, std::ptr::null(), std::ptr::null(), rows as i32, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    { let _ = (w, k, rows, hi, lo, stream); Err(CudaError::NotBuiltWithCuda) }
}

/// ... and row `from` of it as row `to` of the parts for each (to, from) of
/// `pairs`: at most [`crate::ops::ROW_COPIES`], no two to the same row.
pub fn split_listed(w: *const c_void, k: usize, pairs: &[(u32, u32)], [hi, lo]: [*mut c_void; 2], stream: &Stream)
    -> Result<()> {
    let (to, from): (Vec<i32>, Vec<i32>) = pairs.iter().map(|&(t, f)| (t as i32, f as i32)).unzip();
    #[cfg(airun_cuda)]
    // SAFETY: as in `split_first`; the lists are read at launch.
    unsafe {
        ffi::check(airun_head_split(w, hi, lo, k as i32, to.as_ptr(), from.as_ptr(), to.len() as i32, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    { let _ = (w, k, to, from, hi, lo, stream); Err(CudaError::NotBuiltWithCuda) }
}

/// A matrix in two parts, in VRAM and 16-byte aligned, and what it multiplies:
/// `tokens` rows (at most [`TOKENS`]) as [`crate::ops::quantize_act`] has them.
#[derive(Clone, Copy)]
pub struct Product {
    pub hi: *const c_void,
    pub lo: *const c_void,
    pub xq: *const c_void,
    pub k: usize,
    pub rows: usize,
    pub tokens: usize,
}

/// `about` and `upper` (tokens x rows floats each): what each logit is near,
/// and what it does not exceed.
pub fn look(p: &Product, about: *mut c_void, upper: *mut c_void, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: the caller's buffers have the sizes above and live until the stream's work is done.
    unsafe {
        ffi::check(airun_head_look(p.hi, p.lo, p.xq, p.k as i32, p.rows as i32, p.tokens as i32, about, upper,
            stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    { let _ = (p, about, upper, stream); Err(CudaError::NotBuiltWithCuda) }
}

/// `out` (tokens x rows floats): the logits of `ops::matvec_q8` where a token
/// may be among some row's best [`TOP`], -inf elsewhere. `among`: `upper` of
/// [`look`], the ranking of its `about` ([`RANKED`]), which `out` may write
/// over, and scratch ([`FLOOR`]); None: every logit.
pub fn exact(p: &Product, among: Option<(*const c_void, *const c_void, *mut c_void)>, out: *mut c_void, stream: &Stream)
    -> Result<()> {
    let (upper, top, floor) = among.unwrap_or((std::ptr::null(), std::ptr::null(), std::ptr::null_mut()));
    #[cfg(airun_cuda)]
    // SAFETY: as in `look`.
    unsafe {
        ffi::check(airun_head_exact(p.hi, p.lo, p.xq, p.k as i32, p.rows as i32, p.tokens as i32, upper, top, floor, out,
            stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    { let _ = (p, upper, top, floor, out, stream); Err(CudaError::NotBuiltWithCuda) }
}

//! A pool of experts on another GPU; see `kernels/pool.cu` and airun-core's
//! expert_pool.rs. The home GPU runs every layer; the pool's computes the
//! pairs of a pass routed to the experts it holds.

use std::ffi::c_void;

#[cfg(not(airun_cuda))]
use crate::error::CudaError;
use crate::error::Result;
use crate::ffi::{self, Status};
use crate::stream::Stream;

/// Most tokens and routed pairs a mailbox pass holds (POOL_TOKENS, POOL_PAIRS).
pub const TOKENS: usize = 16;
pub const PAIRS: usize = 256;

/// The mailbox's words the host reads and writes: requests posted and answered,
/// the flag that either side gave up, and the request whose rows are there
/// (POOL_SEQ, POOL_DONE, POOL_STOP, POOL_ROWED).
pub const SEQ: usize = 0;
pub const DONE: usize = 64;
pub const STOP: usize = 128;
pub const ROWED: usize = 192;
/// Bits of the flag (POOL_LOST, POOL_PATIENT).
pub const LOST: u32 = 1;
const PATIENT: u32 = 2;

/// What did not come, for the log, of a flag with [`LOST`] (POOL_NO).
pub fn missing(flag: u32) -> String {
    let number = flag >> 8;
    match flag >> 4 & 0xF {
        1 => format!("the rows of request {number}"),
        2 => format!("the experts of request {number}"),
        3 => format!("line {} of an answer", number & 0xFFFF),
        4 => format!("the queries of index search {number}"),
        5 => "what an index search found".into(),
        6 => format!("the host's n-gram rows for verify {number}"),
        _ => format!("the other GPU's rows of verify {number}"),
    }
}

/// What the flag of kernels on `gpus` that wait for one another starts as: a
/// host that stands still, short of RAM, may take seconds to write what they
/// wait for, and only where a watchdog would end them do they give up after one.
pub fn patience(gpus: &[i32]) -> u32 {
    if gpus.iter().any(|&d| crate::device::has_watchdog(d)) { 0 } else { PATIENT }
}
/// The u32 counters the home keeps: requests posted, and requests whose rows
/// were sent.
pub const HOME_WORDS: usize = 2;

#[cfg(airun_cuda)]
unsafe extern "C" {
    fn airun_pool_mailbox_bytes(n_embd: i32) -> u64;
    fn airun_pool_awake(pass: *mut c_void, mbox: *const c_void, stream: ffi::Stream) -> Status;
    fn airun_pool_done(pass: *mut c_void, stream: ffi::Stream) -> Status;
    fn airun_pool_post(ids: *const c_void, weights: *const c_void, rows: *const c_void, n_tokens: i32, top_k: i32,
        n_embd: i32, seq: *mut c_void, mbox: *mut c_void, stream: ffi::Stream) -> Status;
    fn airun_pool_take(seq: *mut c_void, mbox: *mut c_void, resident: *const c_void, ids: *mut c_void,
        weights: *mut c_void, sidx: *mut c_void, rows: *mut c_void, n_tokens: i32, top_k: i32, n_embd: i32,
        stream: ffi::Stream) -> Status;
    fn airun_pool_take_few(seq: *mut c_void, mbox: *mut c_void, resident: *const c_void, gate_tab: *const c_void,
        up_tab: *const c_void, down_tab: *const c_void, work: *mut c_void, rows: *mut c_void, weights: *mut c_void,
        n_tokens: i32, top_k: i32, n_embd: i32, stream: ffi::Stream) -> Status;
    fn airun_pool_put(y: *mut c_void, n_tokens: i32, n_embd: i32, seq: *const c_void, mbox: *mut c_void,
        stream: ffi::Stream) -> Status;
    fn airun_pool_add(y: *mut c_void, n_tokens: i32, n_embd: i32, seq: *const c_void, mbox: *mut c_void,
        stream: ffi::Stream) -> Status;
    fn airun_pool_mask(ids: *const c_void, weights: *mut c_void, resident: *const c_void, away: i32, n: i32,
        stream: ffi::Stream) -> Status;
    fn airun_pool_pack(y: *const c_void, out: *mut c_void, scales: *mut c_void, n_tokens: i32, n_embd: i32,
        stream: ffi::Stream) -> Status;
    fn airun_pool_unpack(y: *mut c_void, input: *const c_void, scales: *const c_void, n_tokens: i32, n_embd: i32,
        stream: ffi::Stream) -> Status;
    fn airun_pool_guess(rows: *const c_void, codes: *const c_void, scale: *const c_void, n_embd: i32, n_experts: i32,
        n_tokens: i32, rank: *mut c_void, resident: *const c_void, gate_tab: *const c_void, up_tab: *const c_void,
        down_tab: *const c_void, gate_bytes: u64, down_bytes: u64, ranks: i32, cap: i32, seq: *const c_void,
        rowed: *const c_void, stream: ffi::Stream) -> Status;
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

/// Bytes of the mapped mailbox for rows of `n_embd`.
pub fn mailbox_bytes(n_embd: usize) -> usize {
    #[cfg(airun_cuda)]
    // SAFETY: a pure function of the size.
    unsafe {
        airun_pool_mailbox_bytes(n_embd as i32) as usize
    }
    #[cfg(not(airun_cuda))]
    {
        let _ = n_embd;
        0
    }
}

/// On the pool, on a stream beside the one with a pass's kernels: keeps the
/// link to host memory from going to sleep until that pass's [`done`]. `pass`:
/// PASS_WORDS u32 there, zero before the first; the one at PASS_ROWED is the
/// request whose rows were last seen in the mailbox.
pub fn awake(pass: *mut c_void, mbox: *const c_void, stream: &Stream) -> Result<()> {
    call!(airun_pool_awake(pass, mbox, stream.raw()), pass, mbox, stream)
}

/// Of [`awake`]'s words.
pub const PASS_WORDS: usize = 3;
pub const PASS_ROWED: usize = 2;

/// Ends the pass's [`awake`], behind its kernels.
pub fn done(pass: *mut c_void, stream: &Stream) -> Result<()> {
    call!(airun_pool_done(pass, stream.raw()), pass, stream)
}

/// On the home: a layer's routed `ids`, their `weights` and the rows quantized
/// by hybrid::moe_quantize_rows into the mailbox, as the next request. `seq`
/// (one u32 on the home) counts them. At most TOKENS rows and PAIRS pairs.
#[allow(clippy::too_many_arguments)]
pub fn post(ids: *const c_void, weights: *const c_void, rows: *const c_void, n_tokens: usize, top_k: usize,
    n_embd: usize, seq: *mut c_void, mbox: *mut c_void, stream: &Stream) -> Result<()> {
    call!(airun_pool_post(ids, weights, rows, n_tokens as i32, top_k as i32, n_embd as i32, seq, mbox, stream.raw()),
        ids, weights, rows, n_tokens, top_k, n_embd, seq, mbox, stream)
}

/// On the pool: waits for the next request (`seq`, one u32 there, counts) and
/// copies it into `ids`, `weights` and `rows`; `sidx` gets -1 for a pair whose
/// expert `resident` marks 1, -2 for the others (all of them when no request
/// came within the time limit).
#[allow(clippy::too_many_arguments)]
pub fn take(seq: *mut c_void, mbox: *mut c_void, resident: *const c_void, ids: *mut c_void, weights: *mut c_void,
    sidx: *mut c_void, rows: *mut c_void, n_tokens: usize, top_k: usize, n_embd: usize, stream: &Stream) -> Result<()> {
    call!(airun_pool_take(seq, mbox, resident, ids, weights, sidx, rows, n_tokens as i32, top_k as i32, n_embd as i32,
        stream.raw()), seq, mbox, resident, ids, weights, sidx, rows, n_tokens, top_k, n_embd, stream)
}

/// [`take`] for a request in two parts (hybrid::moe_ahead, then
/// hybrid::moe_route_few): the rows as soon as they are there, then the ids,
/// listed in `work` where `resident` marks 1, with their addresses from `tab`
/// (gate, up, down).
#[allow(clippy::too_many_arguments)]
pub fn take_few(seq: *mut c_void, mbox: *mut c_void, resident: *const c_void, tab: [*const c_void; 3],
    work: *mut c_void, rows: *mut c_void, weights: *mut c_void, n_tokens: usize, top_k: usize, n_embd: usize,
    stream: &Stream) -> Result<()> {
    call!(airun_pool_take_few(seq, mbox, resident, tab[0], tab[1], tab[2], work, rows, weights, n_tokens as i32,
        top_k as i32, n_embd as i32, stream.raw()), seq, mbox, resident, tab, work, rows, weights, n_tokens, top_k,
        n_embd, stream)
}

/// On the pool: the sums `y` ([n_tokens][n_embd] f32) into the mailbox as the
/// answer to the request [`take`] took, zeroing `y`.
pub fn put(y: *mut c_void, n_tokens: usize, n_embd: usize, seq: *const c_void, mbox: *mut c_void, stream: &Stream)
    -> Result<()> {
    call!(airun_pool_put(y, n_tokens as i32, n_embd as i32, seq, mbox, stream.raw()), y, n_tokens, n_embd, seq, mbox,
        stream)
}

/// On the home: waits for the answer to the last [`post`] and adds it to `y`.
pub fn add(y: *mut c_void, n_tokens: usize, n_embd: usize, seq: *const c_void, mbox: *mut c_void, stream: &Stream)
    -> Result<()> {
    call!(airun_pool_add(y, n_tokens as i32, n_embd as i32, seq, mbox, stream.raw()), y, n_tokens, n_embd, seq, mbox,
        stream)
}

/// Of the `n` routed pairs, those whose expert the residency map marks `away`
/// (computed on the other GPU) get weight 0.
pub fn mask(ids: *const c_void, weights: *mut c_void, resident: *const c_void, away: i32, n: usize, stream: &Stream)
    -> Result<()> {
    call!(airun_pool_mask(ids, weights, resident, away, n as i32, stream.raw()), ids, weights, resident, away, n, stream)
}

/// `y` ([n_tokens][n_embd] f32) as halves in `out`, each row divided by its
/// scale in `scales` ([n_tokens] f32).
pub fn pack(y: *const c_void, out: *mut c_void, scales: *mut c_void, n_tokens: usize, n_embd: usize, stream: &Stream)
    -> Result<()> {
    call!(airun_pool_pack(y, out, scales, n_tokens as i32, n_embd as i32, stream.raw()), y, out, scales, n_tokens,
        n_embd, stream)
}

/// `y += in * scales`, the reverse of [`pack`].
pub fn unpack(y: *mut c_void, input: *const c_void, scales: *const c_void, n_tokens: usize, n_embd: usize,
    stream: &Stream) -> Result<()> {
    call!(airun_pool_unpack(y, input, scales, n_tokens as i32, n_embd as i32, stream.raw()), y, input, scales, n_tokens,
        n_embd, stream)
}

/// Most experts of a layer, tokens and experts to read that [`Guess`] takes.
pub const GUESS_EXPERTS: usize = 1024;
pub const GUESS_TOKENS: usize = 8;
pub const GUESS_READ: usize = 64;

/// What names the experts a layer will likely take before its rows are known,
/// from those of the layer before (`kernels/pool_ahead.cu`).
#[derive(Clone, Copy, Debug)]
pub struct Guess {
    /// Its router, [n_experts][n_embd] int8, and a scale a row (f32).
    pub codes: *const c_void,
    pub scales: *const c_void,
    pub n_embd: usize,
    pub n_experts: usize,
    /// An expert must score among the best so many of a token.
    pub ranks: usize,
    /// How many are read at most.
    pub cap: usize,
    /// Bytes of an expert's gate (and up), and of its down.
    pub bytes: (usize, usize),
}

impl Guess {
    /// On the pool: reads them into the L2 cache, those `resident` marks 1 at
    /// their addresses in `tab` (gate, up, down), until the rows of the request
    /// after `seq` are seen in `rowed` ([`awake`]'s PASS_ROWED). `rows`: `n_tokens`
    /// quantized ones; `rank`: scratch of [n_tokens][n_experts] u16.
    #[allow(clippy::too_many_arguments)]
    pub fn read(&self, rows: *const c_void, n_tokens: usize, rank: *mut c_void, resident: *const c_void,
        tab: [*const c_void; 3], seq: *const c_void, rowed: *const c_void, stream: &Stream) -> Result<()> {
        call!(airun_pool_guess(rows, self.codes, self.scales, self.n_embd as i32, self.n_experts as i32, n_tokens as i32,
            rank, resident, tab[0], tab[1], tab[2], self.bytes.0 as u64, self.bytes.1 as u64, self.ranks as i32,
            self.cap as i32, seq, rowed, stream.raw()), rows, n_tokens, rank, resident, tab, seq, rowed, stream)
    }
}

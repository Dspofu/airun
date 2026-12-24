//! QSA sparse attention (qwen4exp); see `kernels/qsa.cu`. The indexer's raw
//! keys wait in a ring until their block completes, then pool into one key per
//! block; each query scores the blocks it sees and selects the cells it
//! attends to, as a list (decode, and prefill through [`attention`]) or a bit
//! mask (the masked prefill kernels).

use std::ffi::c_void;

#[cfg(not(airun_cuda))]
use crate::error::CudaError;
use crate::error::Result;
use crate::ffi::{self, Status};
use crate::ops::RopeParams;
use crate::stream::Stream;

#[cfg(airun_cuda)]
unsafe extern "C" {
    fn airun_qsa_store(ring: *mut c_void, k: *const c_void, pos: *const c_void, n: i32, dim: i32, ring_len: i32,
        stream: ffi::Stream) -> Status;
    fn airun_qsa_pool(pooled: *mut c_void, ring: *const c_void, norm: *const c_void, pos: *const c_void, n: i32,
        dim: i32, ratio: i32, ring_len: i32, max_blocks: i32, eps: f32, rope_dim: i32, rope: RopeParams,
        stream: ffi::Stream) -> Status;
    fn airun_qsa_score(scores: *mut c_void, stride: i32, q: *const c_void, pooled: *const c_void,
        pos: *const c_void, t0: i32, n_queries: i32, heads: i32, dim: i32, ratio: i32, width: i32,
        max_blocks: i32, ahead: i32, stream: ffi::Stream) -> Status;
    fn airun_qsa_select(scores: *const c_void, stride: i32, pos: *const c_void, t0: i32, n_queries: i32,
        ratio: i32, width: i32, list: *mut c_void, list_stride: i32, mask: *mut c_void, words: i32,
        stream: ffi::Stream) -> Status;
    fn airun_attention_qsa(out: *mut c_void, q: *const c_void, k: *const c_void, v: *const c_void,
        lists: *const c_void, list_stride: i32, n_tokens: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32,
        max_seq: i32, scale: f32, kv_type: i32, max_splits: i32, partial: *mut c_void, stream: ffi::Stream)
        -> Status;
    fn airun_attention_qsa_ok(n_heads: i32, n_kv_heads: i32, head_dim: i32, kv_type: i32) -> i32;
    fn airun_qsa_inputs_takes(n: i32, heads: i32, dim: i32, k: i32, ratio: i32, ring_len: i32, rope_dim: i32) -> i32;
    fn airun_qsa_inputs(a: *const Inputs, stream: ffi::Stream) -> Status;
    fn airun_qsa_share_bytes(heads: i32, dim: i32, ratio: i32, width: i32, max_blocks: i32) -> u64;
    fn airun_qsa_ask(q: *const c_void, pooled: *const c_void, pos: *const c_void, n: i32, heads: i32, dim: i32,
        ratio: i32, seq: *mut c_void, ask: *mut c_void, stream: ffi::Stream) -> Status;
    fn airun_qsa_asked(q: *mut c_void, pos: *mut c_void, pooled: *mut c_void, n: i32, heads: i32, dim: i32, ratio: i32,
        max_blocks: i32, seq: *mut c_void, ask: *const c_void, mbox: *mut c_void, stream: ffi::Stream) -> Status;
    fn airun_qsa_tell(lists: *const c_void, list_stride: i32, pos: *const c_void, n: i32, heads: i32, dim: i32,
        ratio: i32, width: i32, seq: *const c_void, ask: *mut c_void, stream: ffi::Stream) -> Status;
    fn airun_qsa_told(lists: *mut c_void, list_stride: i32, pos: *const c_void, n: i32, heads: i32, dim: i32,
        ratio: i32, width: i32, seq: *const c_void, ask: *const c_void, mbox: *mut c_void, stream: ffi::Stream)
        -> Status;
}

macro_rules! call {
    ($e:expr, $($unused:expr),*) => {{
        #[cfg(airun_cuda)]
        // SAFETY: the callers' doc comments state the buffer sizes each kernel
        // reads and writes; every pointer comes from a live DeviceBuffer.
        unsafe { ffi::check($e) }
        #[cfg(not(airun_cuda))]
        {
            $( let _ = &$unused; )*
            Err(CudaError::NotBuiltWithCuda)
        }
    }};
}

/// `ring[pos[t] % ring_len] = k[t]` as f16: ring [ring_len][dim] halves, k [n][dim].
pub fn store(ring: *mut c_void, k: *const c_void, pos: *const c_void, n: usize, dim: usize, ring_len: usize,
    stream: &Stream) -> Result<()> {
    call!(airun_qsa_store(ring, k, pos, n as i32, dim as i32, ring_len as i32, stream.raw()),
        ring, k, pos, n, dim, ring_len, stream)
}

/// Blocks whose pooled keys lie side by side: the cache's pooled keys are
/// `[run][dim / 8][block of the run][8]` halves.
pub const RUN: usize = 8;

/// Halves of the pooled keys of `blocks` blocks: whole runs.
pub fn pooled_len(blocks: usize, dim: usize) -> usize {
    blocks.div_ceil(RUN) * RUN * dim
}

/// Where dimension `i` of block `b`'s pooled key lies.
pub fn pooled_at(b: usize, dim: usize, i: usize) -> usize {
    b / RUN * RUN * dim + i / 8 * 8 * RUN + b % RUN * 8 + i % 8
}

/// Floats of a query's row of scores over at most `blocks` blocks: a score a
/// block, then the best one of each run. Rows begin on 32 bytes: the scores
/// are written in pairs.
pub fn score_stride(blocks: usize) -> usize {
    blocks.div_ceil(RUN).next_multiple_of(8) * (RUN + 1)
}

/// Pools the blocks of `ratio` the n consecutive positions completed into
/// `pooled` ([`pooled_len`] halves): mean, RMSNorm by `norm`, RoPE at the
/// block's first position. `ring_len` must exceed n + ratio.
#[allow(clippy::too_many_arguments)]
pub fn pool(pooled: *mut c_void, ring: *const c_void, norm: *const c_void, pos: *const c_void, n: usize,
    dim: usize, ratio: usize, ring_len: usize, max_blocks: usize, eps: f32, rope_dim: usize, rope: RopeParams,
    stream: &Stream) -> Result<()> {
    call!(airun_qsa_pool(pooled, ring, norm, pos, n as i32, dim as i32, ratio as i32, ring_len as i32,
        max_blocks as i32, eps, rope_dim as i32, rope, stream.raw()),
        pooled, ring, norm, pos, n, dim, ratio, ring_len, max_blocks, eps, rope_dim, rope, stream)
}

/// Block scores of queries t0..t0+n_queries ([n_queries][stride] f32, `stride`
/// a [`score_stride`]) from their indexer queries `q` ([n][heads][dim]);
/// queries whose context fits `width` are skipped. Positions rise with t.
/// `ahead`: the kernel before this one waits for the queries, and only the
/// keys of blocks it does not write are read meanwhile.
#[allow(clippy::too_many_arguments)]
pub fn score(scores: *mut c_void, stride: usize, q: *const c_void, pooled: *const c_void, pos: *const c_void,
    t0: usize, n_queries: usize, heads: usize, dim: usize, ratio: usize, width: usize, max_blocks: usize, ahead: bool,
    stream: &Stream) -> Result<()> {
    call!(airun_qsa_score(scores, stride as i32, q, pooled, pos, t0 as i32, n_queries as i32, heads as i32,
        dim as i32, ratio as i32, width as i32, max_blocks as i32, i32::from(ahead), stream.raw()),
        scores, stride, q, pooled, pos, t0, n_queries, heads, dim, ratio, width, max_blocks, ahead, stream)
}

/// The shapes of a search another GPU does (`kernels/qsa_share.cu`), as both
/// sides give them.
#[derive(Clone, Copy, Debug)]
pub struct Shared {
    pub heads: usize,
    pub dim: usize,
    pub ratio: usize,
    pub width: usize,
    pub max_blocks: usize,
}

/// Queries a request to another GPU can have.
pub const SHARED_TOKENS: usize = 8;
/// The u32 counters each side keeps, zero at first: requests, those of 1, 2,
/// ... queries, and two of [`Inputs`].
pub const SHARED_COUNTS: usize = SHARED_TOKENS + 3;

/// What a sparse layer's index takes from the rows of a pass of a few tokens at
/// consecutive positions: the queries as [`score`] takes them, and the keys,
/// stored and pooled as by [`store`] and [`pool`]. The results are those of the
/// separate kernels to rounding. Mirrors QsaInputs in `kernels/qsa_share.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Inputs {
    /// BF16 [heads * 128][k].
    pub wq: *const c_void,
    /// BF16 [128][k], or null when the keys are stored already.
    pub wk: *const c_void,
    pub q_norm: *const c_void,
    pub k_norm: *const c_void,
    /// [n][k] f32.
    pub x: *const c_void,
    pub pos: *const c_void,
    /// The queries, [n][heads][128] f32, or null.
    pub q: *mut c_void,
    pub ring: *mut c_void,
    pub pooled: *mut c_void,
    /// SHARED_COUNTS u32, which count the requests.
    pub counts: *mut c_void,
    /// Null, or where the queries and the keys of the blocks the pass completes
    /// go as the next request for another GPU: [`Shared::ask`] at once.
    pub ask: *mut c_void,
    pub n: i32,
    pub heads: i32,
    pub k: i32,
    pub ratio: i32,
    pub ring_len: i32,
    pub max_blocks: i32,
    pub rope_dim: i32,
    pub eps: f32,
    pub rope: RopeParams,
}

impl Inputs {
    /// Whether the kernel takes such a pass; `dim`: of a key.
    pub fn takes(n: usize, heads: usize, dim: usize, k: usize, ratio: usize, ring_len: usize, rope_dim: usize) -> bool {
        #[cfg(airun_cuda)]
        // SAFETY: only looks at the numbers.
        return unsafe {
            airun_qsa_inputs_takes(n as i32, heads as i32, dim as i32, k as i32, ratio as i32, ring_len as i32,
                rope_dim as i32) != 0
        };
        #[cfg(not(airun_cuda))]
        {
            let _ = (n, heads, dim, k, ratio, ring_len, rope_dim);
            false
        }
    }

    pub fn run(&self, stream: &Stream) -> Result<()> {
        call!(airun_qsa_inputs(self, stream.raw()), stream)
    }
}

impl Shared {
    /// Bytes of a request and its answer in mapped host memory; 0 when the
    /// kernels do not take these shapes.
    pub fn bytes(&self) -> usize {
        #[cfg(airun_cuda)]
        // SAFETY: a pure function of the sizes.
        return unsafe {
            airun_qsa_share_bytes(self.heads as i32, self.dim as i32, self.ratio as i32, self.width as i32,
                self.max_blocks as i32) as usize
        };
        #[cfg(not(airun_cuda))]
        0
    }

    /// On the home: `n` queries as [`score`] takes them, at the consecutive
    /// positions `pos`, and the keys in `pooled` of the blocks they complete,
    /// as the next request at `area` of the pool's mailbox. `counts`: the home's.
    #[allow(clippy::too_many_arguments)]
    pub fn ask(&self, q: *const c_void, pooled: *const c_void, pos: *const c_void, n: usize, counts: *mut c_void,
        area: *mut c_void, stream: &Stream) -> Result<()> {
        call!(airun_qsa_ask(q, pooled, pos, n as i32, self.heads as i32, self.dim as i32, self.ratio as i32, counts, area,
            stream.raw()), q, pooled, pos, n, counts, area, stream)
    }

    /// On the other GPU: waits for the next request and takes it: its queries,
    /// their positions, and the new keys into `pooled`.
    #[allow(clippy::too_many_arguments)]
    pub fn asked(&self, q: *mut c_void, pos: *mut c_void, pooled: *mut c_void, n: usize, counts: *mut c_void,
        area: *const c_void, mbox: *mut c_void, stream: &Stream) -> Result<()> {
        call!(airun_qsa_asked(q, pos, pooled, n as i32, self.heads as i32, self.dim as i32, self.ratio as i32,
            self.max_blocks as i32, counts, area, mbox, stream.raw()), q, pos, pooled, n, counts, area, mbox, stream)
    }

    /// On the other GPU: sends the `lists` [`select`] made of those queries.
    #[allow(clippy::too_many_arguments)]
    pub fn tell(&self, lists: *const c_void, list_stride: usize, pos: *const c_void, n: usize, counts: *const c_void,
        area: *mut c_void, stream: &Stream) -> Result<()> {
        call!(airun_qsa_tell(lists, list_stride as i32, pos, n as i32, self.heads as i32, self.dim as i32,
            self.ratio as i32, self.width as i32, counts, area, stream.raw()),
            lists, list_stride, pos, n, counts, area, stream)
    }

    /// On the home: waits for them; `lists` as [`select`] leaves it here.
    #[allow(clippy::too_many_arguments)]
    pub fn told(&self, lists: *mut c_void, list_stride: usize, pos: *const c_void, n: usize, counts: *const c_void,
        area: *const c_void, mbox: *mut c_void, stream: &Stream) -> Result<()> {
        call!(airun_qsa_told(lists, list_stride as i32, pos, n as i32, self.heads as i32, self.dim as i32,
            self.ratio as i32, self.width as i32, counts, area, mbox, stream.raw()),
            lists, list_stride, pos, n, counts, area, mbox, stream)
    }
}

/// The cells queries t0..t0+n_queries attend to, from the rows [`score`] wrote: into
/// `list` ([1 + width] i32; for several queries, row qi of `list_stride` ints,
/// `list_stride` > `width`) and/or rows of `mask` ([n][words]).
#[allow(clippy::too_many_arguments)]
pub fn select(scores: *const c_void, stride: usize, pos: *const c_void, t0: usize, n_queries: usize, ratio: usize,
    width: usize, list: *mut c_void, list_stride: usize, mask: *mut c_void, words: usize, stream: &Stream)
    -> Result<()> {
    call!(airun_qsa_select(scores, stride as i32, pos, t0 as i32, n_queries as i32, ratio as i32, width as i32,
        list, list_stride as i32, mask, words as i32, stream.raw()),
        scores, stride, pos, t0, n_queries, ratio, width, list, list_stride, mask, words, stream)
}

/// Attention of n tokens over the cells [`select`] listed for each: `lists`
/// [n][list_stride] i32 (`[count - 1, cells ascending]`), q and out
/// [n][n_heads][head_dim] f32, the caches as for ops::attention. A block takes
/// a token and a KV head and reads only the token's cells; for the shapes
/// [`attention_ok`] accepts. With `partial`, a batch of too few tokens to
/// fill the card shares each token's cells among several blocks, as many as
/// `partial` holds n * n_heads * (head_dim + 2) floats for (at most
/// [`MAX_SPLITS`]); None never splits.
#[allow(clippy::too_many_arguments)]
pub fn attention(out: *mut c_void, q: *const c_void, k: *const c_void, v: *const c_void, lists: *const c_void,
    list_stride: usize, n_tokens: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize, max_seq: usize,
    scale: f32, kv_type: crate::ops::KvType, partial: Option<&crate::DeviceBuffer<f32>>, stream: &Stream)
    -> Result<()> {
    let per_split = (n_tokens * n_heads * (head_dim + 2)).max(1);
    let (max_splits, partial) = match partial {
        Some(p) if p.len() >= 2 * per_split => ((p.len() / per_split).min(MAX_SPLITS), p.as_mut_ptr()),
        _ => (1, std::ptr::null_mut()),
    };
    call!(airun_attention_qsa(out, q, k, v, lists, list_stride as i32, n_tokens as i32, n_heads as i32,
        n_kv_heads as i32, head_dim as i32, max_seq as i32, scale, kv_type.id(), max_splits as i32, partial,
        stream.raw()),
        out, q, k, v, lists, list_stride, n_tokens, n_heads, n_kv_heads, head_dim, max_seq, scale, kv_type,
        max_splits, partial, stream)
}

/// The most blocks [`attention`] shares one token's cells among.
pub const MAX_SPLITS: usize = 32;

/// Whether [`attention`] runs these heads and cache type on the current
/// device (head_dim 256, as many query heads for every KV head, sm_80+), and
/// AIRUN_NO_QSA_SPARSE is unset.
pub fn attention_ok(n_heads: usize, n_kv_heads: usize, head_dim: usize, kv_type: crate::ops::KvType) -> bool {
    #[cfg(airun_cuda)]
    // SAFETY: only reads the current device's attributes.
    return unsafe { airun_attention_qsa_ok(n_heads as i32, n_kv_heads as i32, head_dim as i32, kv_type.id()) }
        != 0;
    #[cfg(not(airun_cuda))]
    {
        let _ = (n_heads, n_kv_heads, head_dim, kv_type);
        false
    }
}

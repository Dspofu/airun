//! The forward pass and the generation loop.
//!
//! Handles both plain dense decoders and Qwen3-Next style hybrids, where most
//! layers are gated delta-net linear attention and only every Nth is softmax
//! attention. The two layer kinds differ in what they carry between tokens: a
//! KV cache that grows with context, or a recurrent state that does not.

use airun_cuda::{DeviceBuffer, Stream, device, hc, hybrid, ops};

use crate::config::{Config, LayerKind, QSA_GROUP};
use crate::error::{CoreError, Result};
use crate::model::{Block, FfnWeights, GpuTensor, Model};
use crate::plan::Placement;
use crate::sample::Sampler;
use crate::tokenizer::Tokenizer;

use airun_cuda::qsa;

#[path = "spec.rs"]
mod spec;
pub use spec::rows_draft_fixed;
#[path = "draft_pace.rs"]
mod draft_pace;
#[path = "draft_words.rs"]
mod draft_words;
#[path = "kv_loan.rs"]
mod kv_loan;

#[path = "expert_moves.rs"]
mod expert_moves;
#[path = "expert_pool.rs"]
mod expert_pool;
#[path = "pool_prompt.rs"]
mod pool_prompt;
#[path = "index_share.rs"]
mod index_share;
#[path = "pool_ahead.rs"]
mod pool_ahead;
#[path = "ple_share.rs"]
mod ple_share;
#[path = "delta_late.rs"]
mod delta_late;
#[path = "l2_ahead.rs"]
mod l2_ahead;
#[path = "moe_few.rs"]
mod moe_few;
#[path = "head_share.rs"]
mod head_share;
#[path = "spare_vram.rs"]
mod spare_vram;
pub use draft_words::draft_parts_bytes;
pub use head_share::head_share_bytes;
pub use index_share::index_share_bytes;
pub use ple_share::ple_share_bytes;
pub use delta_late::late_state_bytes;
pub use pool_ahead::pool_ahead_bytes;
pub use pool_prompt::pool_home_bytes;
pub use spec::RowsVerify;

/// What a layer carries from one token to the next.
enum LayerState {
    /// Softmax attention: keys and values for every position so far.
    Kv {
        // Raw rows in cfg.kv_type's format.
        k: DeviceBuffer<u8>,
        v: DeviceBuffer<u8>,
        /// The QSA indexer's keys, on layers that attend sparsely.
        qsa: Option<QsaCache>,
    },
    /// Linear attention: a fixed-size recurrent matrix plus the convolution's
    /// short history. Neither grows with sequence length.
    Delta {
        state: DeviceBuffer<f32>,
        conv: DeviceBuffer<f32>,
    },
}

/// A conversation held apart from the active one (see [`Runtime::set_slots`]):
/// its layer states, one set per shard, and where its sequence stands. The
/// active slot's states live in the shards themselves; its entry is empty.
#[derive(Default)]
struct SlotStore {
    states: Vec<Vec<LayerState>>,
    n_past: usize,
    history: Vec<u32>,
    rope_shift: i32,
    image_spans: Vec<(usize, usize, i32)>,
    /// Its own turn snapshot, so a request on another slot does not take it.
    turn_snap: Option<TurnSnapshot>,
    /// Its own MTP head cache (the active slot's is in `Runtime::spec`).
    head: Option<spec::SlotHead>,
    /// Its PLE convolution history, on the shard that runs the PLE layer
    /// (the active slot's is in that shard's `PleScratch`).
    ple_hist: Option<DeviceBuffer<f32>>,
}

/// A hybrid's recurrent state (delta-net matrices and convolutions, the QSA
/// ring, PLE history) as it stood just before the prompt's last `<|im_start|>`.
///
/// The KV rows and the QSA pooled keys are kept by position, so cutting the
/// cache back is free, but a
/// recurrent state only moves forward. A chat's next request repeats the
/// transcript up to the assistant turn just generated and then differs (the
/// template drops or rewrites the previous `<think>`), so without this a
/// hybrid reprocessed the whole conversation every turn. Restoring the state
/// at that header reuses everything before it.
struct TurnSnapshot {
    /// Tokens before the header; the state is what they leave.
    tokens: Vec<u32>,
    /// Whether the bytes are in `Runtime::snap_dev`, the active slot's copy
    /// in VRAM, one buffer per shard. A copy within a GPU costs nothing; the
    /// host round trip it replaces took ~190 ms a turn on a card behind PCIe
    /// x1 (27B, 151 MB of state). A slot switched out moves it to `host`.
    on_device: bool,
    /// [`Runtime::walk_state`] without the KV rows, in pinned memory when it
    /// can be: the copies are queued on each shard's stream, in order with
    /// the prefill, and nothing waits for them. Kept, as its size is fixed.
    host: Option<SnapBytes>,
    /// Whether `bytes` ends with the MTP head's `pending` row at the same
    /// point (hidden of the last token): the prefill that took it ran the
    /// head too, so the head's cache rows before it are good.
    pending: bool,
}

/// Where a turn snapshot lives. Pinned RAM when the driver grants it; else
/// ordinary RAM, which the copies reach synchronously (the CUDA runtime
/// stages them) -- slower, but the chat goes on. Windows caps pinned memory:
/// Qwen3.8-27B Q6_K at -c 248144 --parallel 4 had 15 GB of KV pinned on a
/// 32 GB PC, and every chat request (the snapshot is taken at
/// `<|im_start|>`) failed with cudaErrorMemoryAllocation.
enum SnapBytes {
    Pinned(airun_cuda::PinnedBuffer<u8>),
    Pageable(Box<[u8]>),
}

impl SnapBytes {
    fn new(bytes: usize) -> Self {
        match airun_cuda::PinnedBuffer::new(bytes) {
            Ok(b) => SnapBytes::Pinned(b),
            Err(e) => {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| eprintln!(
                    "note: could not pin {} of RAM for the chat-turn snapshot ({e}); keeping it in ordinary \
                     RAM, which is slower to copy. Pinned RAM is scarce: a smaller -c or --parallel, or \
                     --alloc gpu, pins less KV cache",
                    airun_cuda::human_bytes(bytes as u64)));
                SnapBytes::Pageable(vec![0u8; bytes].into_boxed_slice())
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            SnapBytes::Pinned(b) => b.len(),
            SnapBytes::Pageable(b) => b.len(),
        }
    }

    fn as_raw(&mut self) -> *mut std::ffi::c_void {
        match self {
            SnapBytes::Pinned(b) => b.as_raw(),
            SnapBytes::Pageable(b) => b.as_mut_ptr().cast(),
        }
    }
}

/// AIRUN_NO_STATE_SNAPSHOT=1 turns the turn snapshot off.
fn snapshot_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_STATE_SNAPSHOT").is_ok_and(|v| v.trim() != "0"))
}

/// The first bytes of a [`Runtime::save_state`] file, with its format version.
const STATE_MAGIC: &[u8] = b"AIRUNST1";

/// A cache buffer of any element type, for saving and restoring it.
enum StateBuf<'a> {
    U8(&'a DeviceBuffer<u8>),
    U16(&'a DeviceBuffer<u16>),
    F32(&'a DeviceBuffer<f32>),
}

impl StateBuf<'_> {
    /// Device address and byte count of `len` elements from `offset`.
    fn raw(&self, offset: usize, len: usize) -> (*mut std::ffi::c_void, usize) {
        fn go<T: Copy + Default>(b: &DeviceBuffer<T>, offset: usize, len: usize) -> (*mut std::ffi::c_void, usize) {
            let size = std::mem::size_of::<T>();
            (b.as_mut_ptr().wrapping_byte_add(offset * size), len * size)
        }
        match self {
            Self::U8(b) => go(b, offset, len),
            Self::U16(b) => go(b, offset, len),
            Self::F32(b) => go(b, offset, len),
        }
    }

    /// Appends `len` elements from `offset` to `out`, as little-endian bytes.
    fn save(&self, offset: usize, len: usize, stream: &Stream, out: &mut Vec<u8>) -> Result<()> {
        fn go<T: Copy + Default>(b: &DeviceBuffer<T>, offset: usize, len: usize, stream: &Stream,
            out: &mut Vec<u8>) -> Result<()> {
            let mut host = vec![T::default(); len];
            b.copy_to_host_at(offset, &mut host, stream)?;
            stream.synchronize()?;
            // SAFETY: plain integers and floats, read as their bytes (all
            // supported hosts are little-endian, as the GPUs are).
            out.extend_from_slice(unsafe {
                std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), std::mem::size_of_val(host.as_slice()))
            });
            Ok(())
        }
        match self {
            Self::U8(b) => go(b, offset, len, stream, out),
            Self::U16(b) => go(b, offset, len, stream, out),
            Self::F32(b) => go(b, offset, len, stream, out),
        }
    }

    /// Fills `len` elements from `offset` with the next bytes of `input`.
    fn load(&self, offset: usize, len: usize, stream: &Stream, input: &mut &[u8]) -> Result<()> {
        fn go<T: Copy + Default>(b: &DeviceBuffer<T>, offset: usize, len: usize, stream: &Stream,
            input: &mut &[u8]) -> Result<()> {
            let n = len * std::mem::size_of::<T>();
            let (head, rest) = input.split_at_checked(n).ok_or_else(|| CoreError::Other(
                "the saved state cannot be restored: it is truncated; save it again".into()))?;
            let mut host = vec![T::default(); len];
            // SAFETY: `host` has exactly n bytes of plain-old-data elements.
            unsafe { std::ptr::copy_nonoverlapping(head.as_ptr(), host.as_mut_ptr().cast::<u8>(), n) };
            b.copy_from_host_at(offset, &host, stream)?;
            stream.synchronize()?;
            *input = rest;
            Ok(())
        }
        match self {
            Self::U8(b) => go(b, offset, len, stream, input),
            Self::U16(b) => go(b, offset, len, stream, input),
            Self::F32(b) => go(b, offset, len, stream, input),
        }
    }
}

/// Which of a pass's tokens a block computes an output for. The others only
/// leave their keys and values in its cache, which is all the MTP head needs
/// of a prompt, and of the tokens a verify accepted before the last one.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Rows {
    All,
    /// The last token's output, as row 0.
    Last,
    None,
}

/// A sparse attention layer's indexer keys (see airun_cuda::qsa).
struct QsaCache {
    /// Raw keys of the newest tokens, [QSA_RING + batch][dim] f16.
    ring: DeviceBuffer<u16>,
    ring_len: usize,
    /// One pooled f16 key per complete block, in runs of blocks
    /// (qsa::pooled_len).
    pooled: DeviceBuffer<u16>,
    ratio: usize,
}

impl QsaCache {
    /// Zeroed indexer keys for layer `l` at context `ctx` with batches of up
    /// to `b` tokens, or None on a layer that attends densely.
    fn zeroed(cfg: &Config, l: usize, ctx: usize, b: usize, dev: i32, stream: &Stream) -> Result<Option<Self>> {
        let Some(ratio) = cfg.qsa_ratio(l, ctx) else { return Ok(None) };
        let dim = cfg.indexer.as_ref().expect("qsa_ratio checked it").dim;
        Ok(Some(QsaCache {
            ring: DeviceBuffer::zeroed(dev, (QSA_RING + b) * dim, stream)?,
            ring_len: QSA_RING + b,
            pooled: DeviceBuffer::zeroed(dev, qsa::pooled_len(ctx / ratio, dim), stream)?,
            ratio,
        }))
    }
}

/// Extra ring rows beyond the batch: a call reads up to ratio - 1 earlier keys.
const QSA_RING: usize = 64;
/// QSA batches of fewer tokens (a verify, a short message) attend through
/// each query's cell list (qsa::attention) at any depth, so a captured verify
/// replays at every position; larger ones once the context before them is
/// twice the budget, below which the masked flash kernel (which walks the
/// whole context) is the faster.
const QSA_LIST_MIN_TOKENS: usize = 64;

/// Indexer scratch for the sparse attention layers of one device.
struct QsaScratch {
    /// The most queries of a pass; past them it attends densely.
    rows: usize,
    /// Indexer queries [rows][heads][dim] and raw keys [b][dim].
    q: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    /// Block scores, [QSA_GROUP][stride] (qsa::score_stride).
    scores: DeviceBuffer<f32>,
    stride: usize,
    /// Decode: [count - 1, cells...], what qsa::attention (or
    /// attention_split_sel) reads.
    list: DeviceBuffer<i32>,
    /// Batches: [rows][words] bits of the cells each query sees, or each
    /// query's cell list as for `list` (qsa::attention).
    mask: DeviceBuffer<u32>,
    words: usize,
    /// Of qsa::Inputs, where no other GPU is asked.
    counts: DeviceBuffer<u32>,
}

/// Scratch buffers only hybrid models need.
struct HybridScratch {
    qkv: DeviceBuffer<f32>,
    /// The convolved qkv of a batch (the batch convolution is out of place).
    conv_out: DeviceBuffer<f32>,
    z: DeviceBuffer<f32>,
    core: DeviceBuffer<f32>,
    a: DeviceBuffer<f32>,
    b: DeviceBuffer<f32>,
    decay: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
    /// The wide q projection before the output gate is split off.
    q_wide: DeviceBuffer<f32>,
    attn_gate: DeviceBuffer<f32>,
}

/// Scratch for hyper-connection models (see config::HcConfig).
struct HcScratch {
    /// The streams normalized by the current mix, [b][hc][d].
    xn: DeviceBuffer<f32>,
    /// The mix's gate, [b][hc][d]; the PLE reuses it for its normalized value.
    gate: DeviceBuffer<f32>,
    /// The low-rank bottleneck, [b][low_rank].
    lo: DeviceBuffer<f32>,
    /// Stream weights for the combine after the block, [b][hc]; after a fused
    /// mix (Runtime::hc_mix), each stream's share of them, [b][hc][hc].
    inject: DeviceBuffer<f32>,
    /// The shares of a mix of a few tokens before a feed-forward: the kernel
    /// that writes a mix's shares is the one that reads those of the mix
    /// before it, so the two take turns with `inject`.
    inject_ffn: DeviceBuffer<f32>,
    /// A block's output that the next mix adds to the streams.
    pending: std::cell::Cell<Option<Pending>>,
    /// On the device that runs the PLE layer.
    ple: Option<PleScratch>,
}

/// How a mix left the stream weights of the combine after its block.
#[derive(Clone, Copy, PartialEq)]
enum Mixed {
    /// One a stream, in HcScratch::inject.
    Whole,
    /// Each stream's share of every one, in the same place.
    Shares,
    /// The shares, by the kernels of kernels/hc_mix.cu: the next mix may do
    /// the combine. `ffn`: in HcScratch::inject_ffn.
    Few { ffn: bool },
}

/// The combine a mix of a few tokens still has to do: `n` rows in xb2, and
/// `more` rows to add to those.
#[derive(Clone, Copy)]
struct Pending {
    n: usize,
    more: moe_few::More,
    ffn: bool,
}

// SAFETY: addresses of VRAM the runtime that holds this owns, too.
unsafe impl Send for Pending {}

impl HcScratch {
    fn shares(&self, ffn: bool) -> &DeviceBuffer<f32> {
        if ffn { &self.inject_ffn } else { &self.inject }
    }
}

struct PleScratch {
    /// The batch's n-gram embeddings, gathered on the host into pinned
    /// memory (a captured decode graph uploads from that address) ...
    emb_host: std::cell::RefCell<airun_cuda::PinnedBuffer<f32>>,
    /// ... and on the device.
    emb: DeviceBuffer<f32>,
    key: DeviceBuffer<f32>,
    value: DeviceBuffer<f32>,
    gated: DeviceBuffer<f32>,
    /// The convolution's history: the last (kernel-1)*ngram normalized rows.
    hist: DeviceBuffer<f32>,
    hist_scratch: DeviceBuffer<f32>,
    /// Recorded once the staged rows have been copied to the device, so the
    /// host does not overwrite them while the upload is still queued.
    uploaded: airun_cuda::Event,
    /// The table rows `emb_host` holds, in its order (`n_heads` a token):
    /// a fill reads only the tokens whose rows differ, so rows read ahead
    /// (`Runtime::ple_fill_after` during the drafts) are not read again.
    staged: std::cell::RefCell<Vec<u64>>,
}

/// Scratch buffers only mixture-of-experts models need.
struct MoeScratch {
    logits: DeviceBuffer<f32>,
    ids: DeviceBuffer<i32>,
    weights: DeviceBuffer<f32>,
    h: DeviceBuffer<f32>,
    shared_logit: DeviceBuffer<f32>,
    /// The shared expert's rows when it runs beside the routed ones (a pass
    /// whose host-side experts the CPU multiplies).
    shared_out: Option<DeviceBuffer<f32>>,
    /// int8 activations for the decode's integer expert kernels
    /// (hybrid::moe_q8_scratch_bytes).
    q8: DeviceBuffer<u8>,
    upload: Option<std::cell::RefCell<airun_cuda::PinnedBuffer<u8>>>,
    cached_ids: DeviceBuffer<i32>,
    cached_host_ids: std::cell::RefCell<airun_cuda::PinnedBuffer<i32>>,
    cache_group: usize,
    /// Present only when experts are streamed.
    reader: Option<ExpertReader>,
    /// Streamed experts kept in pinned RAM, between the VRAM slots and the
    /// file (see expert_ram.rs); None without a RAM budget for it.
    ram: Option<std::cell::RefCell<ExpertRam>>,
    /// Milliseconds spent waiting for routing results and reading misses.
    timing: std::cell::Cell<(f64, f64)>,
    /// With mapped experts: per local MoE layer, how often each expert was
    /// routed to since the last pass's copy (u32 on the device) ...
    counts: Option<DeviceBuffer<u32>>,
    /// ... those copies, a prompt's kept apart (see `CountFlush`) ...
    flush: Option<std::cell::RefCell<CountFlush>>,
    /// ... the experts on their way between RAM and VRAM (expert_moves.rs) ...
    moves: Option<std::cell::RefCell<expert_moves::ExpertMoves>>,
    /// ... the batch's host-side experts copied into VRAM before the expert
    /// kernels run: gate, up and down areas of STAGE_CAP experts, the per-id
    /// staging index, the staged experts and their count ...
    stage: Option<([DeviceBuffer<u8>; 3], DeviceBuffer<i32>, DeviceBuffer<i32>, DeviceBuffer<i32>)>,
    /// ... and the routed experts found in VRAM vs in host memory.
    mapped_hits: std::cell::Cell<(u64, u64)>,
    /// Expert-major batches (see hybrid::moe_grouped): per-expert counts,
    /// offsets, the sorted pairs, and per-pair down projections.
    /// (counts, offsets, perm, ypair, fp16 activations) of the expert-major batch path.
    grouped: Option<(DeviceBuffer<i32>, DeviceBuffer<i32>, DeviceBuffer<i32>, DeviceBuffer<f32>, DeviceBuffer<u16>)>,
    /// The pairs' SwiGLU outputs quantized for the integer down projection
    /// (hybrid::moe_mmq), which quantizes the layer input into the fp16
    /// activations' buffer above (1.125 bytes a value where that holds 2).
    mmq_hq: Option<DeviceBuffer<u8>>,
    /// Streamed experts, expert-major batches (see Runtime::moe_waves): the
    /// slot address of each expert of the wave for gate, up and down, and a
    /// residency map that is all ones.
    wave: Option<([DeviceBuffer<u64>; 3], DeviceBuffer<u8>)>,
    /// With mapped experts: the prediction of a layer's experts made as the
    /// layer starts (see Runtime::moe_prefetch).
    pre: Option<Prefetch>,
    /// With mapped experts: a decode token's host-side experts multiplied on
    /// the CPU (moe_cpu.rs) instead of copied into `stage`.
    cpu: Option<crate::moe_cpu::CpuExperts>,
    /// ... and what its passes of a few tokens need besides (moe_few.rs).
    few: Option<moe_few::MoeFew>,
}

/// Routing counts copied out of a GPU's `counts` after each pass, so a prompt's
/// routing (into the profile and the hit rate only) stays apart from the
/// decode's (also into the scores the expert moves are chosen by). The copies
/// are queued on the GPU's stream and read once a decode pass has ended:
/// successive prompt chunks still overlap across GPUs.
///
/// A prompt routes unlike the reply that follows it (2.5k tokens of code on
/// Qwen4-35B-A3B NVFP4 took the decode's misses from ~7% to 11-15%), and its
/// counts, a few hundred routings an expert, outweighed the decode's for
/// hundreds of tokens.
struct CountFlush {
    /// FLUSH_SLOTS copies of `counts`.
    slots: airun_cuda::PinnedBuffer<u32>,
    /// Per queued copy, whether it was a prompt pass's.
    prompt: Vec<bool>,
    len: usize,
    /// The copies read so far, split by kind.
    decode_sum: Vec<u32>,
    prompt_sum: Vec<u32>,
    /// Recorded behind the last copy: past it, the pass is over too.
    landed: airun_cuda::Event,
}

/// Copies of `counts` a run of prompt passes holds before they are read early.
const FLUSH_SLOTS: usize = 16;

impl CountFlush {
    fn new(len: usize) -> Result<Self> {
        Ok(Self { slots: airun_cuda::PinnedBuffer::new(FLUSH_SLOTS * len)?, prompt: Vec::with_capacity(FLUSH_SLOTS),
            len, decode_sum: vec![0; len], prompt_sum: vec![0; len], landed: airun_cuda::Event::new()? })
    }

    /// Adds the queued copies to the sums, once they have `landed`.
    fn drain(&mut self) {
        for (i, &p) in self.prompt.iter().enumerate() {
            let sum = if p { &mut self.prompt_sum } else { &mut self.decode_sum };
            for (d, &s) in sum.iter_mut().zip(&self.slots.as_slice()[i * self.len..(i + 1) * self.len]) {
                *d = d.saturating_add(s);
            }
        }
        self.prompt.clear();
    }
}

/// Copies of 16-byte units run as one launch (hybrid::moe_copy_jobs): the
/// expert tables' uploads, two a tensor, which cost ~35 us of overhead each as
/// cudaMemcpyAsync.
#[derive(Default)]
struct CopyBatch {
    /// Sources, destinations, and the running total of units (the jobs'
    /// boundaries, starting at 0).
    src: Vec<u64>,
    dst: Vec<u64>,
    start: Vec<u64>,
}

impl CopyBatch {
    /// One copy of `bytes` (a multiple of 16).
    fn copy(&mut self, src: u64, dst: u64, bytes: u64) {
        if self.start.is_empty() {
            self.start.push(0);
        }
        let last = *self.start.last().expect("starts with 0");
        self.src.push(src);
        self.dst.push(dst);
        self.start.push(last + bytes / 16);
    }

    /// The job list as the kernel reads it: sources, destinations, boundaries.
    fn list(self) -> impl Iterator<Item = u64> {
        self.src.into_iter().chain(self.dst).chain(self.start)
    }

    /// Queues the copies on `stream`; the returned buffer holds the job list
    /// and must outlive the launch.
    fn launch(self, device: i32, stream: &Stream) -> Result<Vec<DeviceBuffer<u64>>> {
        let n = self.src.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let all: Vec<u64> = self.list().collect();
        let buf = DeviceBuffer::<u64>::from_slice(device, &all, stream)?;
        hybrid::moe_copy_jobs(buf.as_ptr(), buf.offset_ptr(n), buf.offset_ptr(2 * n), n, 8, stream)?;
        Ok(vec![buf])
    }
}

/// Queues the uploads of a MoE layer's expert tables into `batch`, or uploads
/// them right away where they cannot batch.
fn publish_into(batch: &mut CopyBatch, tensors: [&GpuTensor; 3], stream: &Stream) -> Result<()> {
    for t in tensors {
        if let Some(tm) = &t.mapped {
            match tm.publish_jobs(&t.data, t.expert_stride)? {
                Some(jobs) => jobs.iter().for_each(|&(s, d, b)| batch.copy(s, d, b)),
                None => tm.publish(&t.data, t.expert_stride, stream)?,
            }
        }
    }
    Ok(())
}

/// Fails if a CPU expert request since the last check could not be served:
/// that step's output is missing those experts. Layers the GPU computed
/// itself because the CPU was late are only reported, once a while.
fn cpu_experts_ok(states: &[DeviceState]) -> Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    // Late layers so far, and the count at which the next note prints, of
    // decode passes and of prompt batches.
    static LATE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    static WARNED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    for st in states {
        let Some(cx) = st.moe.as_ref().and_then(|m| m.cpu.as_ref()) else { continue };
        if let Some(e) = cx.take_error() {
            return Err(CoreError::Other(format!(
                "the CPU could not compute the experts of decode request {e}; rerun with AIRUN_MOE_CPU=0 \
                 to copy them to the GPU instead, and report this with the model and the command")));
        }
        if let Some(e) = cx.take_prompt_error() {
            return Err(CoreError::Other(format!(
                "the CPU could not compute the experts of prompt request {e}; rerun with \
                 AIRUN_NO_MOE_CPU_PROMPT=1 to read a prompt's experts over PCIe instead (decode keeps the CPU), \
                 and report this with the model and the command")));
        }
        for (i, late) in [u64::from(cx.take_late()), u64::from(cx.take_prompt_late())].into_iter().enumerate() {
            if late == 0 {
                continue;
            }
            let total = LATE[i].fetch_add(late, Relaxed) + late;
            // At 1, 100, 10 000... late layers: a timeout costs its wait,
            // then the next 96 layers skip the CPU.
            if total >= WARNED[i].load(Relaxed).max(1) {
                WARNED[i].store(total.saturating_mul(100), Relaxed);
                if i == 0 {
                    eprintln!("note: the CPU fell behind on {total} decode layer(s) (other programs busy?); the GPU \
                        read those experts from RAM instead. Fewer CPU threads (AIRUN_CPU_THREADS) or AIRUN_MOE_CPU=0 \
                        avoid it if it keeps happening");
                } else {
                    eprintln!("note: the CPU fell behind on {total} prompt layer(s) (other programs busy?); the GPU \
                        read those experts from RAM instead. Fewer CPU threads (AIRUN_CPU_THREADS) or \
                        AIRUN_NO_MOE_CPU_PROMPT=1 (prompts only) avoid it if it keeps happening");
                }
            }
        }
    }
    Ok(())
}

/// The CPU's view of layer `l`'s host-side experts, when it can multiply
/// all three of its expert tensors (moe_cpu.rs).
fn cpu_expert_layer(layer: &crate::model::LayerWeights, top_k: usize) -> Option<crate::moe_cpu::LayerRef> {
    let FfnWeights::Moe { gate_exps, up_exps, down_exps, .. } = &layer.ffn else { return None };
    let r = |t: &GpuTensor| {
        let m = t.mapped.as_ref()?;
        let (host, dev, len) = m.host_region();
        crate::cpu::moe_expert_type(t.ty)
            .then_some(crate::moe_cpu::TensorRef { ty: t.ty, host, dev, len, stride: t.expert_stride })
    };
    let (gate, up, down) = (r(gate_exps)?, r(up_exps)?, r(down_exps)?);
    // Scaled stacks (NVFP4 sidecars, ModelOpt's per-expert scales): run_moe
    // puts down's and up's per-expert ones on the routing weights before the
    // request is posted; the gate's and up's global ones and the gate's per
    // expert go in before the SwiGLU, on the CPU as in the GPU's kernels.
    let scales = (gate_exps.scaled() || up_exps.scaled())
        .then(|| (gate_exps.global_scale, up_exps.global_scale, gate_exps.expert_scale.is_some()));
    let gate_scales = gate_exps.expert_scale.as_ref().map(|s| s.host.clone());
    (gate.ty == up.ty && top_k <= crate::moe_cpu::SLOTS)
        .then_some(crate::moe_cpu::LayerRef { gate, up, down, scales, gate_scales })
}

/// A decode's host-side experts copied while the layer's attention runs.
///
/// Routing is only known at the feed-forward, and copying the experts it
/// picks from RAM then left the expert kernels waiting on PCIe. The layer's
/// own router applied to the residual entering the layer (normed with the
/// feed-forward's weights) predicts most of them -- only the attention's
/// contribution is missing -- so their copy starts a whole token-mixing block
/// earlier, into the staging area's first slots. The feed-forward then copies
/// only what the prediction missed (moe_stage_plan_pre).
///
/// Off unless AIRUN_EXPERT_PREFETCH=1: on the RTX 3060 (35B-A3B, 87% of
/// experts in VRAM) it predicted 72% of the misses and cut the wait on PCIe
/// from 2.1 to 0.8 ms a token, but the prediction (norm, router, top-k, plan:
/// ~20 us a layer) and the copies running beside the attention cost more:
/// 67-69 against 70 tok/s, also predicting only 4 experts.
struct Prefetch {
    x: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    ids: DeviceBuffer<i32>,
    weights: DeviceBuffer<f32>,
    sidx: DeviceBuffer<i32>,
    list: DeviceBuffer<i32>,
    n_list: DeviceBuffer<i32>,
    /// Where the feed-forward's own copy starts.
    first: DeviceBuffer<i32>,
    /// Prefetched experts used, missed, unused (u32 each).
    stats: DeviceBuffer<u32>,
    /// The layer whose prediction is in the staging area.
    armed: std::cell::Cell<Option<usize>>,
}

/// Tokens per pass the prefetch runs for: the prediction and the misses
/// share the staging area, 2 * PRE_MAX * top_k <= STAGE_CAP.
const PRE_MAX: usize = 4;

fn prefetch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_EXPERT_PREFETCH").is_ok_and(|v| v.trim() != "0"))
}

/// What a delta-net layer saw during a speculative verify, so the accepted
/// prefix can be pushed into its state afterwards: the pre-convolution rows,
/// and the recurrence's inputs.
struct DeltaStash {
    raw: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    decay: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
}

/// A device's side of split feed-forwards: the CPU part's product in VRAM,
/// the event its input download records, and the copy stream that stages
/// the columns for prompt chunks into two slots (layers alternate between
/// them), with the events that order a slot's copy against its use, and the
/// layer each slot holds.
struct FfnCpuState {
    out: DeviceBuffer<f32>,
    input: airun_cuda::Event,
    copy: Stream,
    copied: [airun_cuda::Event; 2],
    used: [airun_cuda::Event; 2],
    slot: [std::cell::Cell<Option<usize>>; 2],
}

/// The activation-quantization scratch and its freshness flag.
///
/// `valid` means: `buf` holds the quantization of the input the current group
/// of matvec calls shares. [`matvec`] clears and lazily sets it; interior
/// mutability because the runtime hands out `&DeviceState` during a layer.
struct QAct {
    buf: DeviceBuffer<u8>,
    valid: std::cell::Cell<bool>,
    /// For matmuls on the CPU (layers in RAM, see cpu.rs): the input and
    /// output in pinned memory, and whether `host_x` holds the current input.
    host_x: std::cell::RefCell<Option<airun_cuda::PinnedBuffer<f32>>>,
    host_y: std::cell::RefCell<Option<airun_cuda::PinnedBuffer<f32>>>,
    host_valid: std::cell::Cell<bool>,
    /// A feed-forward's gate and up products on the CPU (cpu_ffn).
    host_mid: std::cell::RefCell<(Vec<f32>, Vec<f32>)>,
    /// The same input as NVFP4 blocks for the FP4 tensor cores, where the
    /// device and the model have them; same freshness protocol.
    fp4: Option<DeviceBuffer<u8>>,
    fp4_valid: std::cell::Cell<bool>,
    /// `buf` holds xb as the last mix left it (hc::mix), for the block after it.
    mixed: std::cell::Cell<bool>,
}

impl QAct {
    /// For inputs that fit `buf`.
    fn of(buf: DeviceBuffer<u8>) -> Self {
        Self {
            buf,
            valid: Default::default(),
            host_x: Default::default(),
            host_y: Default::default(),
            host_valid: Default::default(),
            host_mid: Default::default(),
            fp4: None,
            fp4_valid: Default::default(),
            mixed: Default::default(),
        }
    }

    /// The next products' input is xb, which the mix before them may have
    /// quantized.
    fn start_block(&self) {
        if !self.mixed.replace(false) {
            self.forget();
        }
    }

    /// The next product's input is another one.
    fn forget(&self) {
        self.valid.set(false);
        self.fp4_valid.set(false);
        self.host_valid.set(false);
        self.mixed.set(false);
    }
}

/// A prompt chunk's residual on its way between GPUs (Runtime::handoff_staged).
/// Without peer access cudaMemcpyPeerAsync stages the copy through RAM itself,
/// and the driver held the next launch on the receiving stream (a whole shard's
/// graph) until the sender had finished the chunk: the host thread waited in
/// cudaGraphLaunch, so it queued the GPUs one at a time and a 3-GPU prefill ran
/// them in turn, each idle two thirds of the time. Here the sender copies its
/// rows out of x on its stream and goes on; a stream of its own takes them to
/// RAM; one on the receiver brings them in beside its work on the chunk before.
/// The host never waits.
struct Handoff {
    /// The rows this GPU passes on (not on the last GPU).
    out: Option<DeviceBuffer<f32>>,
    /// Their copy in RAM and the stream that makes it, when the next GPU has
    /// no peer access to this one.
    host: Option<(airun_cuda::PinnedBuffer<f32>, Stream)>,
    /// The rows it receives, and the stream that copies them in (on a GPU in
    /// the middle; the last receives on its own stream, straight into x).
    inp: Option<(DeviceBuffer<f32>, Stream)>,
    /// `out` holds this chunk's rows.
    ready: airun_cuda::Event,
    /// `host` holds them, and the copy has read `out`.
    in_host: airun_cuda::Event,
    /// The copy from the GPU before landed, and has read its `out` or `host`.
    landed: airun_cuda::Event,
    /// `inp` went into x.
    taken: airun_cuda::Event,
    /// Uploads a prompt chunk's graph while the GPU's stream is still busy
    /// (see Runtime::queue_forward_graphed).
    graph_up: Stream,
    /// On the GPU that embeds the prompt: where its chunk inputs land first.
    early: Option<EarlyInputs>,
}

/// A prompt chunk's embedding and PLE rows, uploaded on a stream of their own
/// while the GPU still runs the chunk before, then copied into place on its
/// stream right before the chunk. Queued behind that chunk on the GPU's
/// stream, the 25 MB of a 2048-token chunk waited for the link it shares with
/// the handoff to the next GPU: ~50 ms a chunk, the GPU idle, on PCIe x1.
struct EarlyInputs {
    stream: Stream,
    /// Each buffer, and an event the GPU's stream records once it has copied
    /// the last rows out, so the next chunk's may land.
    embed: Option<(DeviceBuffer<u8>, airun_cuda::Event)>,
    ple: Option<(DeviceBuffer<f32>, airun_cuda::Event)>,
}

impl Handoff {
    /// The buffers of shard `si` of `devices` (the placement's GPUs in order)
    /// for chunks of up to `rows` x `width`; None if RAM cannot be pinned for
    /// them, and the chunks take the decode path.
    /// `embed_bytes` and `ple_floats` size [`EarlyInputs`] on a GPU that
    /// stages them (0: none).
    fn new(devices: &[i32], si: usize, rows: usize, width: usize, embed_bytes: usize, ple_floats: usize)
        -> Result<Option<Self>> {
        let dev = devices[si];
        let next = devices.get(si + 1).copied();
        let peer = next.is_some_and(|n| device::can_access_peer(dev, n).unwrap_or(false)
            && device::can_access_peer(n, dev).unwrap_or(false));
        let host = match next {
            Some(_) if !peer => match airun_cuda::PinnedBuffer::new(rows * width) {
                Ok(h) => Some((h, Stream::new(dev)?)),
                Err(_) => return Ok(None),
            },
            _ => None,
        };
        Ok(Some(Self {
            out: if next.is_some() { Some(DeviceBuffer::new(dev, rows * width)?) } else { None },
            host,
            inp: if si > 0 && next.is_some() {
                Some((DeviceBuffer::new(dev, rows * width)?, Stream::new(dev)?))
            } else {
                None
            },
            ready: airun_cuda::Event::new()?,
            in_host: airun_cuda::Event::new()?,
            landed: airun_cuda::Event::new()?,
            taken: airun_cuda::Event::new()?,
            graph_up: Stream::new(dev)?,
            early: if embed_bytes + ple_floats > 0 {
                Some(EarlyInputs {
                    stream: Stream::new(dev)?,
                    embed: if embed_bytes > 0 {
                        Some((DeviceBuffer::new(dev, embed_bytes)?, airun_cuda::Event::new()?))
                    } else {
                        None
                    },
                    ple: if ple_floats > 0 {
                        Some((DeviceBuffer::new(dev, ple_floats)?, airun_cuda::Event::new()?))
                    } else {
                        None
                    },
                })
            } else {
                None
            },
        }))
    }
}

/// Rows from which a handoff goes through [`Handoff`]: prompt chunks.
const HANDOFF_STAGE_MIN: usize = 256;

/// Everything that lives on one GPU.
struct DeviceState {
    device: i32,
    stream: Stream,
    /// The RAM layer whose weights the staging VRAM holds now (see
    /// shard_layers), in stream order.
    staged: Option<usize>,
    /// For split feed-forwards (plan::split_ffn).
    ffn_cpu: Option<FfnCpuState>,
    /// Copies host-side experts into the staging area while `stream`
    /// computes the resident ones (see run_moe), forked and joined by events.
    side: Stream,
    fork: airun_cuda::Event,
    join: airun_cuda::Event,
    /// Chains of small kernels beside a large one of `stream`, whose blocks
    /// they get ahead of (run_linear_verify).
    ahead: Stream,
    /// Bytes the GPU may read ahead of their product (l2_ahead.rs).
    l2_room: usize,
    /// Cross-GPU handoff (see Runtime::handoff): this shard finished the
    /// rows it passes on, and the rows it received have been copied in.
    sent: airun_cuda::Event,
    copied: airun_cuda::Event,
    /// Prompt chunks' handoffs, on a split (see [`Handoff`]).
    hand: Option<Handoff>,

    x: DeviceBuffer<f32>,
    xb: DeviceBuffer<f32>,
    xb2: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    attn: DeviceBuffer<f32>,
    attn_partial: DeviceBuffer<f32>,
    /// With --parallel: per local layer, 2 x slots device pointers -- a
    /// decode_rows step's K (or delta-net state) caches for rows 0..n, then
    /// its V (or convolution) ones -- rewritten before each step, so the
    /// batched kernels can reach every row's own state in one launch.
    rows_tab: Option<DeviceBuffer<u64>>,
    /// attn_partial for every slot at once, for the batched attention.
    rows_partial: Option<DeviceBuffer<f32>>,
    /// attn_partial for a speculative verify's 1 + drafts queries (see
    /// split_verify), set up with the drafting.
    verify_partial: Option<DeviceBuffer<f32>>,
    /// The VRAM copy (K, V) of one layer's cache that the attention layers
    /// whose KV cache stays in RAM run on (see Shard::kv_ram_cells).
    kv_stage: Option<(DeviceBuffer<u8>, DeviceBuffer<u8>)>,
    gate: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    positions: DeviceBuffer<i32>,
    tokens: DeviceBuffer<i32>,
    logits: Option<DeviceBuffer<f32>>,
    /// What the text's rotation positions lag its KV slots by: the positions
    /// images saved (see RopeParams::shift). One i32, read by the kernels, so
    /// captured graphs follow it.
    rope_shift: DeviceBuffer<i32>,
    /// An image chunk's (t, row, col) rotation positions, [3][batch].
    mpos: DeviceBuffer<i32>,

    /// Activation quantized to 8-bit groups, plus whether its contents match
    /// the input of the current matvec group. Sized for the widest matvec
    /// input. See [`matvec`] for the freshness protocol.
    q8act: QAct,

    hybrid: Option<HybridScratch>,
    moe: Option<MoeScratch>,
    hc: Option<HcScratch>,
    qsa: Option<QsaScratch>,

    /// One entry per layer on this device, in the same order as `layers`.
    states: Vec<LayerState>,
    layers: Vec<usize>,
    /// Per layer, parallel to `states`; allocated for delta-net layers once
    /// speculative decoding starts.
    stash: Vec<Option<DeltaStash>>,
    /// What the delta-net states lack of the tokens accepted last, allocated
    /// with the stash.
    late: Option<delta_late::LateStates>,
    /// On the embedding's GPU, with the table in RAM: a prompt chunk's rows.
    embed_stage: Option<EmbedStage>,
}

/// A prompt chunk's embedding rows, gathered on the host from the pinned
/// table and uploaded in one copy (see [`Runtime::embed_stage`]). Read row by
/// row through the mapping, 2048 BF16 rows took the embedding kernel ~24 ms a
/// chunk on a GPU behind PCIe x1; one copy of the same 8 MiB is ~2.5 ms.
struct EmbedStage {
    host: std::cell::RefCell<airun_cuda::PinnedBuffer<u8>>,
    dev: DeviceBuffer<u8>,
    /// 0, 1, ..., b - 1: the staged rows' ids in `dev`.
    iota: DeviceBuffer<i32>,
    /// Recorded after the copy, so the host does not refill `host` while the
    /// previous chunk's upload is still queued.
    uploaded: airun_cuda::Event,
    /// How many rows are staged for the next embedding, 0 for none.
    staged: std::cell::Cell<usize>,
}

/// Prompt chunks from this many tokens stage their embedding rows (see
/// [`EmbedStage`]); smaller passes (a decode step, an MTP verify, batched
/// rows) read the few rows they need through the mapping, also from graphs.
const EMBED_STAGE_MIN: usize = 64;

/// AIRUN_NO_HANDOFF_STAGE=1 queues a prompt chunk's copy between GPUs on the
/// receiver's stream, as for a decode step (see [`Handoff`]).
fn handoff_stage_on() -> bool {
    std::env::var("AIRUN_NO_HANDOFF_STAGE").map_or(true, |v| v.trim() == "0")
}

/// AIRUN_HANDOFF_DMA=1 copies a prompt chunk's rows to RAM on the GPU's copy
/// engine rather than with a kernel (see ops::copy_to_mapped).
fn handoff_dma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_HANDOFF_DMA").is_ok_and(|v| v.trim() != "0"))
}

/// AIRUN_NO_EARLY_INPUTS=1 uploads a prompt chunk's embedding and PLE rows on
/// the first GPU's stream, ahead of its part, rather than beside the previous
/// chunk's (see [`EarlyInputs`]).
fn early_inputs_on() -> bool {
    std::env::var("AIRUN_NO_EARLY_INPUTS").map_or(true, |v| v.trim() == "0")
}

/// Experiment: AIRUN_GRAPH_UPDATE=1 updates the previous prompt chunk's graph
/// rather than instantiating each chunk's anew (Graph::end_capture_into),
/// which skips the new graph's upload. Same text, speed within noise: off.
fn graph_update_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_GRAPH_UPDATE").is_ok_and(|v| v.trim() != "0"))
}

/// AIRUN_PIPE_TRACE=1 prints, after each prompt split over GPUs, when each
/// GPU ran its part of each chunk and each handoff copy, from CUDA events (a
/// profiler changes how the host gets ahead of the GPUs).
fn pipe_trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_PIPE_TRACE").is_ok_and(|v| v.trim() != "0"))
}

/// What [`pipe_trace_on`] collects.
#[derive(Default)]
struct PipeTrace {
    /// Per device, an event recorded on an idle stream when the trace began.
    origin: Vec<(i32, airun_cuda::Event)>,
    /// Chunk, what, device, and the events around it.
    marks: Vec<(usize, &'static str, i32, airun_cuda::Event, airun_cuda::Event)>,
    chunk: usize,
}

/// A layer-by-layer prompt pass's VRAM copies of host-side experts, on one
/// device (see [`Runtime::step_layered`]). Each batch of a prompt read every
/// host-side expert it routed to across PCIe, nearly all of a layer's for a
/// batch of hundreds of tokens: on Qwen4-35B-A3B with 96 of 256 experts a
/// layer in RAM, a 5060 Ti on PCIe 3.0 x8 spent 70% of a 4096-token prompt
/// on those reads. Layer by layer, a layer's host-side experts are copied
/// once into an area for all the span's batches, and its tables point there
/// meanwhile. With two areas the next such layer's copies run on their own
/// stream while this one computes.
struct SpanExperts {
    copy: Stream,
    areas: Vec<SpanArea>,
    /// VRAM taken for them, beside the KV cache's unused rows.
    _own: Option<DeviceBuffer<u8>>,
}

struct SpanArea {
    /// Where each expert it can hold goes: gate, up and down.
    slots: Vec<[u64; 3]>,
    /// Recorded on the copy stream once the area's copies have landed ...
    ready: airun_cuda::Event,
    /// ... and on the device's stream once its layer's batches are done.
    free: airun_cuda::Event,
    /// The layer whose experts the area holds (or is being filled with) ...
    layer: Option<usize>,
    /// ... the one whose tables point into it now ...
    applied: Option<usize>,
    /// ... and per gate, up and down the (expert, address) of each copy.
    over: [Vec<(usize, u64)>; 3],
}

/// VRAM for a layer-by-layer pass on one GPU ([`Runtime::span_room`]).
struct SpanRoom {
    /// The most experts one of its layers keeps in host memory, and per gate,
    /// up and down the widest of them.
    most: usize,
    sub: [usize; 3],
    /// Bytes a pass can allocate, and pieces of the KV cache it can borrow.
    free: usize,
    kv: Vec<(u64, usize)>,
}

impl SpanRoom {
    /// Experts there is room for beside `saved` allocated bytes.
    fn slots(&self, saved: usize) -> usize {
        let per = self.sub.iter().sum::<usize>().max(1);
        self.free.saturating_sub(saved) / per + self.kv.iter().map(|p| p.1 / per).sum::<usize>()
    }

    /// Of those, what an area holds: alone, and as one of two.
    fn areas(&self, saved: usize) -> (usize, usize) {
        let slots = self.slots(saved);
        (self.most.min(slots), self.most.min(slots / 2))
    }

    /// Adds the slots of a piece at `at` with room for `n`, `most` in all: its
    /// gates, then its ups, then its downs, for experts to go in long copies.
    fn cut(&self, at: u64, n: usize, most: usize, slots: &mut Vec<[u64; 3]>) {
        let n = n.min(most - slots.len());
        let [gate, up, down] = self.sub.map(|b| b as u64);
        let (ups, downs) = (at + n as u64 * gate, at + n as u64 * (gate + up));
        slots.extend((0..n as u64).map(|i| [at + i * gate, ups + i * up, downs + i * down]));
    }
}

/// The captured decode step and the pinned staging its replays read.
struct DecodeGraph {
    /// Per shard, the pieces of its step (see [`Runtime::decode_pieces`]) in
    /// launch order, each replayed on the device's stream; empty until
    /// captured. The residual rows cross between GPUs outside the graphs.
    graphs: Vec<Vec<airun_cuda::Graph>>,
    token: airun_cuda::PinnedBuffer<i32>,
    position: airun_cuda::PinnedBuffer<i32>,
}

/// One piece of a shard's decode step: its layers (local indices), and
/// whether it starts with the embedding, the PLE rows' upload, or ends with
/// the logits.
struct DecodePiece {
    layers: std::ops::Range<usize>,
    input: bool,
    ple: bool,
    output: bool,
}

/// Layers per piece of a decode graph (AIRUN_GRAPH_LAYERS; 0 keeps one graph
/// per shard). Launching a graph costs the host about a microsecond per node
/// on Windows, and the GPU waited for all of it: Qwen4 Flash-Next's ~2900
/// nodes took 2 ms of every token before its second layer could start. In
/// pieces the GPU runs each one while the host submits the next.
fn graph_piece_layers() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("AIRUN_GRAPH_LAYERS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8))
}

/// Captured [`Runtime::decode_rows`] passes, one per list of slots (in row
/// order), each a graph per shard as [`DecodeGraph`]. Every per-row state
/// buffer belongs to its slot for good (switch_slot moves the handles, not
/// the memory) and positions come from device buffers, so a graph stays good
/// for as long as the same slots decode together. Without them a batched
/// step issued ~2 launches per row and stateful layer one by one.
struct MixedGraphs {
    entries: Vec<(Vec<usize>, Vec<Option<airun_cuda::Graph>>)>,
    tokens: airun_cuda::PinnedBuffer<i32>,
    positions: airun_cuda::PinnedBuffer<i32>,
}

/// Slot lists kept captured at once; the oldest goes first.
const MIXED_GRAPHS: usize = 8;

/// AIRUN_NO_ROWS_BATCH=1 runs decode_rows' stateful kernels once per row.
fn rows_batched_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_ROWS_BATCH").is_ok_and(|v| v.trim() != "0"))
}

/// AIRUN_NO_ROWS_GRAPH=1 runs decode_rows without graphs.
fn mixed_graphs_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_ROWS_GRAPH").is_ok_and(|v| v.trim() != "0"))
}

/// AIRUN_HOST_TIMING=1: how long the host takes to queue each batch's forward
/// pass, on stderr. A pass whose kernels are short waits on that, not on them.
/// Also each expert rebalance and swap share.
fn host_timing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_HOST_TIMING").is_ok_and(|v| v.trim() != "0"))
}

/// Prompt chunks from this many tokens go through queue_forward_graphed.
const PREFILL_GRAPH_MIN: usize = 128;

/// Failed prompt-chunk captures after which they are not tried again. Each
/// failure is a kernel growing its scratch, which happens a few times at most.
const PREFILL_GRAPH_TRIES: usize = 8;

/// Whether AIRUN_NO_GRAPH=1 turned off decode graph capture, or some
/// layer's matmuls run on the CPU or read the model file, which a graph
/// cannot hold.
fn graphs_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_GRAPH").is_ok_and(|v| v.trim() != "0")) || crate::cpu::in_use()
        || crate::disk::in_use()
}

/// Whether `n` queries over one cache (a speculative verify) take the split
/// decode kernel (ops::attention_split_multi) on shard state `st`: its
/// scratch holds them and the shape suits. The prefill kernel it replaces
/// gave each (query, head) one block walking the whole cache, which on the
/// 27B at 27k cells halved decoding. AIRUN_NO_SPLIT_VERIFY=1 keeps that one.
fn split_verify(st: &DeviceState, n: usize, cfg: &Config, ctx: usize, window: usize) -> Option<*mut std::ffi::c_void> {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("AIRUN_NO_SPLIT_VERIFY").is_ok_and(|v| v.trim() != "0")) {
        return None;
    }
    let per_row = cfg.n_head * ops::attention_splits(ctx) * (cfg.head_dim + 2);
    st.verify_partial.as_ref()
        .filter(|p| n > 1 && n <= 8 && window == 0 && p.len() >= n * per_row)
        .filter(|_| ops::attention_split_rows_ok(cfg.n_head, cfg.n_head_kv, cfg.head_dim))
        .map(|p| p.as_mut_ptr())
}

/// Whether `w`'s matmuls run on the CPU: its weights stay in RAM and
/// AIRUN_RAM_ON_GPU=1 did not ask for the old copy into VRAM (see cpu.rs).
fn on_cpu(w: &GpuTensor) -> bool {
    w.ram.is_some() && crate::cpu::pass_on_cpu()
}

/// A dense feed-forward on the GPU, `out = W_down (silu(W_gate xb) * W_up xb)`
/// over `n` rows, by the fastest path the shapes and types allow. A split
/// feed-forward's GPU part passes its own column count in the tensors.
fn dense_ffn(st: &DeviceState, gate: &GpuTensor, up: &GpuTensor, down: &GpuTensor, out: &DeviceBuffer<f32>,
             n: usize, stream: &Stream) -> Result<()> {
    let mut down_done = false;
    // Prefill takes gate, up and SwiGLU as one integer tensor-core
    // launch where it can (see matvec_mmq_async_kernel's GLU).
    // The fused launches write silu(Wg·x)⊙(Wu·x) directly, so they
    // cannot apply a per-tensor scale afterwards (silu is not
    // scale-linear). Only fuse when neither projection carries a
    // global scale; otherwise the separate path scales gate and
    // up before the SwiGLU.
    // Matrices on the CPU take the plain path (each through matvec).
    let no_scale = gate.global_scale == 1.0 && up.global_scale == 1.0 && !on_cpu(gate);
    let glu = n > 1 && no_scale && !matvec_f32_forced() && same_shape(&[gate, up])
        && !fp4_prefill(gate, n, &st.q8act)
        && ops::matvec_q8_takes(gate.kernel_type(), n)
        && ops::mmq_glu_supported(gate.kernel_type(), gate.ptr(),
            up.ptr(), st.q8act.buf.as_ptr(), gate.k, gate.rows, gate.row_bytes, n);
    if no_scale && same_shape(&[gate, up]) && !half_glu_disabled()
        && ops::half_glu_takes(gate.kernel_type(), gate.ptr(), up.ptr(), st.xb.as_ptr(), gate.k,
            gate.row_bytes, n) {
        // BF16/F16 against a few tokens (a shared expert in decode and
        // verify): gate, up and SwiGLU in one launch whose warps split K, so
        // a matrix of few rows still fills the GPU.
        ops::matvec_half_glu(gate.kernel_type(), gate.ptr(), up.ptr(), st.xb.as_ptr(),
            st.gate.as_mut_ptr(), gate.k, gate.rows, n, gate.row_bytes, None, stream)?;
    } else if n == 1 && no_scale && same_shape(&[gate, up]) && !q8_decode(gate) {
        // Decode: gate, up and SwiGLU in one launch, bit-identical.
        ops::matvec_glu(gate.kernel_type(), gate.ptr(), up.ptr(),
            st.xb.as_ptr(), st.gate.as_mut_ptr(), gate.k, gate.rows, gate.row_bytes,
            stream)?;
    } else if glu {
        ops::quantize_act(st.xb.as_ptr(), st.q8act.buf.as_mut_ptr(), n * gate.k, stream)?;
        ops::matvec_q8_glu(gate.kernel_type(), gate.ptr(), up.ptr(),
            st.q8act.buf.as_ptr(), st.gate.as_mut_ptr(), gate.k, gate.rows, n,
            gate.row_bytes, stream)?;
    } else if no_scale && same_shape(&[gate, up]) && fp4_prefill(gate, n, &st.q8act)
        && fp4_prefill(down, n, &st.q8act) && !fp4_glu_disabled() {
        // Gate, up and SwiGLU in one FP4 launch (silu(g) * u in
        // its epilogue); the down projection quantizes that.
        let buf = st.q8act.fp4.as_ref().expect("checked by fp4_prefill");
        st.q8act.valid.set(false);
        st.q8act.fp4_valid.set(false);
        ops::quantize_act_nvfp4(st.xb.as_ptr(), buf.as_mut_ptr(), n, gate.k, stream)?;
        ops::matmul_nvfp4_glu(gate.ptr(), up.ptr(), gate.row_bytes, buf.as_ptr(),
            st.gate.as_mut_ptr(), gate.k, gate.rows, n, stream)?;
        matvec(down, &st.gate, out, n, &st.q8act, stream)?;
        down_done = true;
    } else if fp4_prefill(gate, n, &st.q8act) && fp4_prefill(down, n, &st.q8act) {
        // The SwiGLU goes into the down projection's quantization.
        matvec(gate, &st.xb, &st.gate, n, &st.q8act, stream)?;
        matvec_reuse(up, &st.xb, &st.up, n, &st.q8act, stream)?;
        let buf = st.q8act.fp4.as_ref().expect("checked by fp4_prefill");
        ops::quantize_glu_nvfp4(st.gate.as_ptr(), st.up.as_ptr(), buf.as_mut_ptr(), n, down.k,
            stream)?;
        st.q8act.valid.set(false);
        st.q8act.fp4_valid.set(true);
        matvec_reuse(down, &st.gate, out, n, &st.q8act, stream)?;
        down_done = true;
    } else {
        matvec_group(&[(gate, &st.gate), (up, &st.up)], &st.xb, n, &st.q8act, stream)?;
        ops::swiglu(st.gate.as_mut_ptr(), st.up.as_ptr(), n * gate.rows, stream)?;
    }
    if !down_done {
        matvec(down, &st.gate, out, n, &st.q8act, stream)?;
    }
    Ok(())
}

/// A dense feed-forward whose three matrices are on the CPU, there in one
/// go: `out = W_down (silu(W_gate x) * W_up x)`. One trip of the input down
/// and the product up, where three matvecs moved the 17408-wide gate and up
/// across PCIe too.
fn cpu_ffn(gate: &GpuTensor, up: &GpuTensor, down: &GpuTensor, x: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>,
           n: usize, q8: &QAct, stream: &Stream) -> Result<()> {
    let (nx, nf, ny) = (n * gate.k, n * gate.rows, n * down.rows);
    let grow = |slot: &std::cell::RefCell<Option<airun_cuda::PinnedBuffer<f32>>>, len: usize| -> Result<()> {
        if slot.borrow().as_ref().is_none_or(|b| b.len() < len) {
            *slot.borrow_mut() = Some(airun_cuda::PinnedBuffer::new(len)?);
        }
        Ok(())
    };
    grow(&q8.host_x, nx)?;
    grow(&q8.host_y, ny)?;
    let mut hx = q8.host_x.borrow_mut();
    let hx = hx.as_mut().expect("grown above");
    x.copy_to_host_at(0, &mut hx.as_mut_slice()[..nx], stream)?;
    stream.synchronize()?;
    // host_x now holds the FFN input, not what an earlier matvec cached.
    q8.host_valid.set(false);
    fn host(w: &GpuTensor) -> &[u8] {
        w.ram.as_ref().map(|r| r.host.as_slice()).expect("on_cpu checked it")
    }
    let mut mid = q8.host_mid.borrow_mut();
    let (g, u) = &mut *mid;
    g.resize(nf, 0.0);
    u.resize(nf, 0.0);
    let xs = &hx.as_slice()[..nx];
    crate::cpu::matvec(gate.ty, host(gate), gate.row_bytes, gate.k, gate.rows, xs, n, g)?;
    crate::cpu::matvec(up.ty, host(up), up.row_bytes, up.k, up.rows, xs, n, u)?;
    let (sg, su) = (gate.global_scale, up.global_scale);
    for (a, b) in g.iter_mut().zip(u.iter()) {
        let gv = *a * sg;
        *a = gv / (1.0 + (-gv).exp()) * (*b * su);
    }
    let mut hy = q8.host_y.borrow_mut();
    let hy = hy.as_mut().expect("grown above");
    crate::cpu::matvec(down.ty, host(down), down.row_bytes, down.k, down.rows, g, n, &mut hy.as_mut_slice()[..ny])?;
    if down.global_scale != 1.0 {
        hy.as_mut_slice()[..ny].iter_mut().for_each(|v| *v *= down.global_scale);
    }
    out.copy_from_host_at(0, &hy.as_slice()[..ny], stream)?;
    Ok(())
}

/// The CPU part of a split feed-forward (plan::split_ffn) over `n` rows of
/// `xs` (already on the host), into `ys`: its gate and up rows, the SwiGLU,
/// and its block of down's columns.
fn cpu_ffn_part(c: &crate::model::FfnCpu, xs: &[f32], n: usize, q8: &QAct, ys: &mut [f32]) -> Result<()> {
    fn host(w: &GpuTensor) -> &[u8] {
        w.ram.as_ref().map(|r| r.host.as_slice()).expect("a split part is in RAM")
    }
    let (gate, up, down) = (&c.gate, &c.up, &c.down);
    let nf = n * gate.rows;
    let mut mid = q8.host_mid.borrow_mut();
    let (g, u) = &mut *mid;
    g.resize(nf, 0.0);
    u.resize(nf, 0.0);
    crate::cpu::matvec(gate.ty, host(gate), gate.row_bytes, gate.k, gate.rows, xs, n, g)?;
    crate::cpu::matvec(up.ty, host(up), up.row_bytes, up.k, up.rows, xs, n, u)?;
    let (sg, su) = (gate.global_scale, up.global_scale);
    for (a, b) in g.iter_mut().zip(u.iter()) {
        let gv = *a * sg;
        *a = gv / (1.0 + (-gv).exp()) * (*b * su);
    }
    crate::cpu::matvec(down.ty, host(down), down.row_bytes, down.k, down.rows, g, n, ys)?;
    if down.global_scale != 1.0 {
        ys.iter_mut().for_each(|v| *v *= down.global_scale);
    }
    Ok(())
}

/// [`matvec_reuse`] on the CPU threads: the input comes to pinned memory
/// (once for several matrices of the same input), the product goes back.
fn cpu_matvec(w: &GpuTensor, x: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, n: usize, q8: &QAct,
              stream: &Stream) -> Result<()> {
    let ram = w.ram.as_ref().expect("on_cpu checked it");
    let (nx, ny) = (n * w.k, n * w.rows);
    let grow = |slot: &std::cell::RefCell<Option<airun_cuda::PinnedBuffer<f32>>>, len: usize| -> Result<()> {
        if slot.borrow().as_ref().is_none_or(|b| b.len() < len) {
            *slot.borrow_mut() = Some(airun_cuda::PinnedBuffer::new(len)?);
        }
        Ok(())
    };
    grow(&q8.host_x, nx)?;
    grow(&q8.host_y, ny)?;
    let mut hx = q8.host_x.borrow_mut();
    let hx = hx.as_mut().expect("grown above");
    if !q8.host_valid.get() {
        x.copy_to_host_at(0, &mut hx.as_mut_slice()[..nx], stream)?;
    }
    // Also orders the previous product's upload out of host_y before it is
    // overwritten.
    stream.synchronize()?;
    q8.host_valid.set(true);
    let mut hy = q8.host_y.borrow_mut();
    let hy = hy.as_mut().expect("grown above");
    crate::cpu::matvec(w.ty, ram.host.as_slice(), w.row_bytes, w.k, w.rows, &hx.as_slice()[..nx], n,
        &mut hy.as_mut_slice()[..ny])?;
    if w.global_scale != 1.0 {
        hy.as_mut_slice()[..ny].iter_mut().for_each(|v| *v *= w.global_scale);
    }
    out.copy_from_host_at(0, &hy.as_slice()[..ny], stream)?;
    Ok(())
}

/// A loaded model ready to generate.
/// How far a prompt's prefill has got: `processed` of `total` tokens, the
/// first `cached` of them reused from the cache, `elapsed_ms` since it began.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillProgress {
    pub total: usize,
    pub cached: usize,
    pub processed: usize,
    pub elapsed_ms: u64,
}

/// See [`Runtime::set_prefill_hook`].
pub type PrefillHook = Box<dyn FnMut(PrefillProgress) + Send>;

pub struct Runtime {
    pub model: Model,
    /// Shared, so a server can tokenize while a generation holds the runtime.
    pub tokenizer: std::sync::Arc<Tokenizer>,
    states: Vec<DeviceState>,
    ctx: usize,
    max_batch: usize,
    /// Tokens currently in the caches.
    n_past: usize,
    /// Which tokens those are, so a follow-up prompt that starts the same way
    /// can skip replaying the part already processed.
    history: Vec<u32>,
    /// Captured decode step; built on the first single-token forward.
    decode_graph: Option<DecodeGraph>,
    mixed_graphs: Option<MixedGraphs>,
    /// A batched step failed to capture once; they run uncaptured since.
    mixed_graph_off: bool,
    /// Per shard, the last prompt chunks' graphs (queue_forward_graphed),
    /// each with an event recorded after its launch, kept until it has run.
    prefill_graphs: Vec<std::collections::VecDeque<(airun_cuda::Graph, airun_cuda::Event)>>,
    /// The prompt chunk slot_begin queues after the current one, so that
    /// queue_forward_graphed stages its inputs early ([`Self::prefetch_inputs`]).
    pub(crate) next_chunk: Option<Vec<i32>>,
    /// The tokens whose embedding and PLE rows (the flags) prefetch_inputs put
    /// in the first GPU's EarlyInputs, and the position they go at: only the
    /// step right after may use them.
    prefetched: Option<(Vec<i32>, bool, bool, usize)>,
    /// The chunk being queued had the next one's inputs prefetched: the first
    /// GPU's copy out then goes on its copy engine (see handoff_staged).
    dma_out: std::cell::Cell<bool>,
    /// AIRUN_PIPE_TRACE's events.
    pipe: std::cell::RefCell<PipeTrace>,
    /// Prompt chunks failed to capture PREFILL_GRAPH_TRIES times; they are
    /// launched kernel by kernel since.
    prefill_graph_off: bool,
    prefill_graph_fails: usize,
    /// Hybrids only: the recurrent state at the last turn boundary prefilled.
    turn_snap: Option<TurnSnapshot>,
    /// Where the active slot's turn snapshot sits in VRAM, per shard (the
    /// last one also holds the MTP head's `pending` row). The plan counts it
    /// (Config::ssm_bytes_per_layer). None until first used, or for good
    /// once an allocation failed (then the snapshot goes to RAM).
    snap_dev: Option<Vec<DeviceBuffer<u8>>>,
    snap_dev_off: bool,
    /// Set for one pass: the row of the batch at which each delta-net layer
    /// copies its state into `snap_dev` (mid_snapshot). A turn's tail after
    /// the snapshot point then rides in the same pass instead of a pass of
    /// its own (~50 ms on 27B over two GPUs).
    snap_mid: std::cell::Cell<Option<usize>>,
    /// Greedy decoding's pick on the device, its pinned landing slot and the
    /// argmax scratch.
    pick: Option<(DeviceBuffer<i32>, airun_cuda::PinnedBuffer<i32>, DeviceBuffer<i32>)>,
    /// The pipelined greedy decode step; built on first use.
    chain: Option<ChainGraph>,
    /// Pinned landing buffer for the logits a sampler reads, reused per token.
    logits_host: Option<airun_cuda::PinnedBuffer<f32>>,
    /// A sampled decode step's best SPARSE_CANDIDATES logits: the top-k's
    /// output and scratch on the output device, and the pinned landing slot.
    sparse: Option<(DeviceBuffer<f32>, DeviceBuffer<f32>, airun_cuda::PinnedBuffer<f32>)>,
    /// decode_rows' logits, on the output device and pinned on the host,
    /// kept: allocating them each step synchronized the device (cudaFree).
    rows_logits: Option<(DeviceBuffer<f32>, airun_cuda::PinnedBuffer<f32>)>,
    /// decode_rows_sparse's best SPARSE_CANDIDATES logits of every row: the
    /// top-k's output and scratch on the output device, the pinned landing.
    rows_topk: Option<(DeviceBuffer<f32>, DeviceBuffer<f32>, airun_cuda::PinnedBuffer<f32>)>,
    /// Rows of the last decode_rows(_sparse) (1: its logits are the active
    /// slot's in the output shard's buffer), for rows_logits_row.
    rows_last: usize,
    /// Set during a speculative verify: delta-net layers stash their inputs
    /// instead of advancing their state.
    defer: bool,
    /// Set while a layer-by-layer pass runs a batch whose experts on the pool
    /// are added later (pool_prompt.rs).
    put_off: bool,
    /// Set when the caller projects the logits itself (a verify needs every
    /// row, not just the last).
    skip_logits: bool,
    /// The MTP draft head's state, once speculative decoding has run.
    spec: Option<spec::Spec>,
    /// Images a prompt may name by their sentinel ids (see [`ImageInput`]).
    images: Vec<std::sync::Arc<ImageInput>>,
    /// While an image chunk runs: its row count, so RoPE reads the chunk's
    /// (t, row, col) positions; and that its embeddings are already in place
    /// of the token lookup.
    image_rows: Option<usize>,
    embeds_ready: bool,
    /// While the MTP head runs an image's rows: its embedding rows are already
    /// in `spec.e` (spec::head_image_rows), in place of the token lookup.
    head_embeds: bool,
    /// Rotation positions the cached images saved (each takes max(rows,
    /// cols) positions for rows * cols slots): the text's position is its slot
    /// minus this. Mirrored into every shard's `rope_shift`.
    rope_shift: i32,
    /// (first slot, slots, shift before it) of every cached image, to rewind.
    image_spans: Vec<(usize, usize, i32)>,
    /// Conversations kept side by side (`set_slots`), the active one's state
    /// in the shards and the others' here.
    slots: Vec<SlotStore>,
    active_slot: usize,
    /// During a multi-slot decode step: the slot of each row.
    mixed: Option<Vec<usize>>,
    /// Tokens per row of a mixed pass: 1 for decode_rows, 1 + drafts for a
    /// batched verify (spec::verify_rows) or the head's rows.
    mixed_t: usize,
    /// Each row's first position in a mixed pass of several tokens a row.
    mixed_past: Vec<usize>,
    /// The mixed pass is the MTP head's: attention reads each row's head cache.
    mixed_head: bool,
    /// The last batched verify's rows, which spec::accept_rows completes.
    rows_spec: Option<spec::RowsSpec>,
    /// Drafts per speculative step (see `set_draft`); 0 decodes plainly.
    draft: usize,
    /// Called after each prefill batch (see `set_prefill_hook`).
    prefill_hook: Option<PrefillHook>,
    /// Set by a prompt pass for the `rebalance_experts` that follows it.
    prompt_pass: bool,
    /// A decode pass's routing was noted and its expert moves are not chosen
    /// yet ([`Self::place_experts`]).
    place_due: bool,
    /// Decode passes so far; every so many the routing profile is saved.
    decode_passes: usize,
    /// Experts in the KV cache's unused rows (see kv_loan.rs).
    loan: Option<kv_loan::LoanState>,
    /// The GPU of the layers scores part of a verify's tokens itself.
    head_share: Option<head_share::HeadShare>,
    /// Experts in VRAM the plan left over, on the layers' GPUs and the pool's.
    spare: Vec<spare_vram::SpareSlots>,
    pool_extra: Option<DeviceBuffer<u8>>,
    /// What the last pass needed of scratch that lends to experts
    /// (spare_vram.rs); None when none does.
    scratch: Option<usize>,
    /// See [`Self::note_plain_prefill`].
    plain_batch_ns: std::cell::Cell<Option<f64>>,
    /// Time spent reading PLE rows so far (`ple_fill_after`).
    pub(crate) ple_read: std::cell::Cell<std::time::Duration>,
    /// The GPU that computes part of every layer's experts, if one does.
    pool: Option<expert_pool::ExpertPool>,
}

/// Greedy decode as a chain of graph launches (see [`Runtime::generate`]): the
/// step reads its token and position from the device, and its argmax writes
/// the next token there and advances the position, so step i+1 can be queued
/// before the host has read step i's pick. Between steps the GPU used to idle
/// 170-340 us while the host copied the pick back, synchronized and relaunched
/// -- 1-2% of a Qwen3-4B decode step.
struct ChainGraph {
    graph: Option<airun_cuda::Graph>,
    scratch: DeviceBuffer<i32>,
    /// Each step's pick lands here, alternating between the two slots: the
    /// host reads one while the step after it fills the other.
    slots: airun_cuda::PinnedBuffer<i32>,
    ready: [airun_cuda::Event; 2],
    /// Token and position a chain starts from.
    seed: airun_cuda::PinnedBuffer<i32>,
    launches: usize,
}

/// AIRUN_NO_DECODE_PIPELINE=1 waits for every greedy pick before queuing the
/// next step.
fn decode_pipeline_disabled() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("AIRUN_NO_DECODE_PIPELINE").is_ok_and(|v| v.trim() != "0"))
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // The counts since the last rebalance are lost; the rest is kept.
        self.save_expert_profile();
    }
}

/// A zeroed K or V cache of `bytes`, in VRAM or (`in_ram`) pinned RAM.
fn kv_cache(dev: i32, bytes: usize, in_ram: bool, stream: &Stream) -> Result<DeviceBuffer<u8>> {
    Ok(if in_ram { DeviceBuffer::in_ram(dev, bytes)? } else { DeviceBuffer::zeroed(dev, bytes, stream)? })
}

impl Runtime {
    pub fn new(
        model: Model,
        tokenizer: Tokenizer,
        _streams: Vec<(i32, Stream)>,
        max_batch: usize,
    ) -> Result<Self> {
        let cfg = &model.config;
        let placement: &Placement = &model.placement;
        let ctx = placement.ctx;
        let b = max_batch;

        // Scratch buffers are shared between the attention and linear-attention
        // paths, so each must be sized for whichever path needs it wider. These
        // do not track each other: a hybrid's delta-net key width comes from
        // `group_count * state_size` and can easily exceed the attention
        // `n_head_kv * head_dim`, which is exactly the case on Qwen3.5-9B
        // (2048 against 1024).
        let ffn_width = cfg
            .ffn_len
            .max(cfg.moe.as_ref().map_or(0, |m| m.shared_expert_ff));

        let (ssm_k, ssm_v) = match &cfg.ssm {
            Some(s) => (s.k_dim(), s.v_dim()),
            None => (0, 0),
        };
        let q_width = cfg.q_dim().max(ssm_k);
        let k_width = cfg.kv_dim().max(ssm_k);
        let v_width = cfg.kv_dim().max(ssm_v);
        let attn_width = cfg.q_dim().max(ssm_v);

        // Hyper-connections widen the residual to `count` streams.
        let streams = cfg.hc.map_or(1, |h| h.count);
        let hc_width = streams * cfg.n_embd;

        let model_has_nvfp4 = model.layers.iter().any(|l| match &l.ffn {
            FfnWeights::Dense { gate, .. } => gate.kernel_type().0 == 40,
            FfnWeights::Moe { gate_exps, .. } => gate_exps.kernel_type().0 == 40,
        });
        let mut states = Vec::new();
        for shard in &placement.shards {
            let dev = shard.device;
            device::set_device(dev)?;
            let stream = Stream::new(dev)?;
            let rope_shift = DeviceBuffer::zeroed(dev, 1, &stream)?;

            let mut layer_states = Vec::with_capacity(shard.layers.len());
            for &l in &shard.layers {
                layer_states.push(match cfg.layer_kind(l) {
                    LayerKind::Attention => LayerState::Kv {
                        k: kv_cache(dev, cfg.n_head_kv * ctx * cfg.kv_type.row_bytes(cfg.head_dim),
                            placement.kv_in_ram(l, 0), &stream)?,
                        v: kv_cache(dev, cfg.n_head_kv * ctx * cfg.kv_type.row_bytes(cfg.head_dim),
                            placement.kv_in_ram(l, 0), &stream)?,
                        qsa: QsaCache::zeroed(cfg, l, ctx, b, dev, &stream)?,
                    },
                    LayerKind::LinearAttention => {
                        let ssm = cfg.ssm.as_ref().ok_or_else(|| {
                            CoreError::Other("linear layer without an ssm config".into())
                        })?;
                        LayerState::Delta {
                            state: DeviceBuffer::zeroed(dev, ssm.state_elements(), &stream)?,
                            conv: DeviceBuffer::zeroed(dev, ssm.conv_state_elements(), &stream)?,
                        }
                    }
                });
            }

            // A GPU without layers (the output's and the MTP head's, or an
            // expert pool's) needs fewer rows of what only layers fill: a head's
            // prompt passes stop at its caches (spec::Rows::None), and a pool
            // takes a batch in parts.
            let layerless = shard.layers.is_empty();
            let head_rows = if layerless { b.min(spec::HEAD_ROWS) } else { b };
            let moe_rows = if model.layers.iter().any(|l| l.pool.as_ref().is_some_and(|p| p.device == dev)) {
                head_rows.max(pool_prompt::part_rows(b))
            } else {
                head_rows
            };
            let hybrid_scratch = match &cfg.ssm {
                Some(ssm) => {
                    let delta = if layerless { 1 } else { b };
                    Some(HybridScratch {
                        qkv: DeviceBuffer::new(dev, delta * ssm.qkv_dim())?,
                        conv_out: DeviceBuffer::new(dev, delta * ssm.qkv_dim())?,
                        z: DeviceBuffer::new(dev, delta * ssm.inner_size)?,
                        core: DeviceBuffer::new(dev, delta * ssm.v_dim())?,
                        a: DeviceBuffer::new(dev, delta * ssm.n_v_heads)?,
                        b: DeviceBuffer::new(dev, delta * ssm.n_v_heads)?,
                        decay: DeviceBuffer::new(dev, delta * ssm.n_v_heads)?,
                        beta: DeviceBuffer::new(dev, delta * ssm.n_v_heads)?,
                        q_wide: DeviceBuffer::new(dev, head_rows * cfg.q_dim() * 2)?,
                        attn_gate: DeviceBuffer::new(dev, head_rows * cfg.q_dim())?,
                    })
                }
                None => None,
            };

            // Layers of this shard whose experts are split VRAM/host, and the
            // widest expert among them.
            let mapped: Vec<&GpuTensor> = shard.layers.iter().filter_map(|&l| match &model.layers[l].ffn {
                FfnWeights::Moe { gate_exps, .. } if gate_exps.mapped.is_some() => Some(gate_exps),
                _ => None,
            }).collect();
            let mapped_layers = if mapped.is_empty() { 0 } else { shard.layers.len() };
            let mapped_stride = shard.layers.iter().filter_map(|&l| match &model.layers[l].ffn {
                FfnWeights::Moe { gate_exps, up_exps, down_exps, .. } =>
                    Some(gate_exps.expert_stride.max(up_exps.expert_stride).max(down_exps.expert_stride)),
                _ => None,
            }).max().unwrap_or(0);

            let moe_scratch = match &cfg.moe {
                Some(moe) => Some(MoeScratch {
                    logits: DeviceBuffer::new(dev, b * moe.n_experts)?,
                    ids: DeviceBuffer::new(dev, b * moe.n_experts_used)?,
                    weights: DeviceBuffer::new(dev, b * moe.n_experts_used)?,
                    h: DeviceBuffer::new(dev, moe_rows * moe.n_experts_used * moe.expert_ff)?,
                    shared_logit: DeviceBuffer::new(dev, b)?,
                    shared_out: if mapped_layers > 0 && crate::moe_cpu::enabled() && model.layers.iter()
                        .any(|l| matches!(&l.ffn, FfnWeights::Moe { shared: Some(_), .. })) {
                        Some(DeviceBuffer::new(dev, hybrid::MOE_CPU_TOKENS * cfg.n_embd)?)
                    } else {
                        None
                    },
                    q8: DeviceBuffer::new(dev, hybrid::moe_q8_scratch_bytes(cfg.n_embd, moe.n_experts_used,
                        moe.expert_ff))?,
                    upload: {
                        let staging_bytes = model.layers.iter().filter_map(|l| match &l.ffn {
                            FfnWeights::Moe { gate_exps, up_exps, down_exps, .. }
                                if gate_exps.host_experts.is_some() => Some(
                                    gate_exps.expert_stride.max(up_exps.expert_stride).max(down_exps.expert_stride)
                                    * gate_exps.cache_capacity().min(b * moe.n_experts_used)),
                            _ => None,
                        }).max().unwrap_or(0);
                        if staging_bytes == 0 { None } else {
                            Some(std::cell::RefCell::new(airun_cuda::PinnedBuffer::new(3 * staging_bytes)?))
                        }
                    },
                    cached_ids: DeviceBuffer::new(dev, b * moe.n_experts_used)?,
                    cached_host_ids: std::cell::RefCell::new(airun_cuda::PinnedBuffer::new(b * moe.n_experts_used)?),
                    reader: model.layers.iter().find_map(|l| match &l.ffn {
                        FfnWeights::Moe { gate_exps, .. } => gate_exps.expert_file_paths(),
                        _ => None,
                    }).map(|paths| ExpertReader::new(&paths, EXPERT_READERS))
                    .transpose()
                    .map_err(|e| CoreError::Other(format!(
                        "cannot reopen the model to stream experts ({e}); check the file is still readable")))?,
                    ram: {
                        let streamed = |ls: &mut dyn Iterator<Item = &crate::model::LayerWeights>| ls.filter(|l| matches!(&l.ffn,
                            FfnWeights::Moe { gate_exps, .. } if gate_exps.host_experts.is_some())).count() as u64;
                        let (mine, all) = (streamed(&mut shard.layers.iter().map(|&l| &model.layers[l])),
                            streamed(&mut model.layers.iter()));
                        // Each GPU's share of the tier follows its streamed layers.
                        let budget = if all == 0 { 0 } else { crate::model::expert_ram() / all * mine };
                        (budget > 0).then(|| std::cell::RefCell::new(ExpertRam::new(budget as usize)))
                    },
                    timing: std::cell::Cell::new((0.0, 0.0)),
                    counts: if mapped_layers > 0 {
                        Some(DeviceBuffer::zeroed(dev, mapped_layers * moe.n_experts, &stream)?)
                    } else {
                        None
                    },
                    moves: if mapped_layers > 0 {
                        expert_moves::ExpertMoves::new(dev, &shard.layers, &model, &stream)?.map(std::cell::RefCell::new)
                    } else {
                        None
                    },
                    // The per-id indices and the list also serve a CPU
                    // expert request, of up to moe_cpu::SLOTS routed ids.
                    stage: if mapped_layers > 0 {
                        let ids = STAGE_CAP.max(crate::moe_cpu::SLOTS);
                        Some(([DeviceBuffer::new(dev, STAGE_CAP * mapped_stride)?,
                               DeviceBuffer::new(dev, STAGE_CAP * mapped_stride)?,
                               DeviceBuffer::new(dev, STAGE_CAP * mapped_stride)?],
                              DeviceBuffer::new(dev, ids)?, DeviceBuffer::new(dev, ids)?,
                              DeviceBuffer::new(dev, 1)?))
                    } else {
                        None
                    },
                    mapped_hits: std::cell::Cell::new((0, 0)),
                    flush: if mapped_layers > 0 {
                        Some(std::cell::RefCell::new(CountFlush::new(mapped_layers * moe.n_experts)?))
                    } else {
                        None
                    },
                    grouped: if b >= MOE_MMQ_MIN {
                        Some((DeviceBuffer::new(dev, moe.n_experts)?, DeviceBuffer::new(dev, moe.n_experts + 1)?,
                              DeviceBuffer::new(dev, b * moe.n_experts_used)?,
                              DeviceBuffer::new(dev, moe_rows * moe.n_experts_used * cfg.n_embd)?,
                              DeviceBuffer::new(dev, b * cfg.n_embd)?))
                    } else {
                        None
                    },
                    mmq_hq: if b >= MOE_MMQ_MIN {
                        let (_, hq) = hybrid::moe_mmq_scratch_bytes(cfg.n_embd, moe.expert_ff, moe.n_experts_used);
                        Some(DeviceBuffer::new(dev, b * hq)?)
                    } else {
                        None
                    },
                    wave: if b >= GROUPED_MIN && model.layers.iter().any(|l| matches!(&l.ffn,
                        FfnWeights::Moe { gate_exps, .. } if gate_exps.host_experts.is_some())) {
                        let ones = DeviceBuffer::<u8>::from_slice(dev, &vec![1u8; moe.n_experts], &stream)?;
                        Some(([DeviceBuffer::new(dev, moe.n_experts)?, DeviceBuffer::new(dev, moe.n_experts)?,
                               DeviceBuffer::new(dev, moe.n_experts)?], ones))
                    } else {
                        None
                    },
                    // Its plan kernel does not know experts on another GPU.
                    pre: if mapped_layers > 0 && prefetch_enabled() && 2 * PRE_MAX * moe.n_experts_used <= STAGE_CAP
                        && model.layers.iter().all(|l| l.pool.is_none()) {
                        let k = PRE_MAX * moe.n_experts_used;
                        Some(Prefetch {
                            x: DeviceBuffer::new(dev, PRE_MAX * cfg.n_embd)?,
                            logits: DeviceBuffer::new(dev, PRE_MAX * moe.n_experts)?,
                            ids: DeviceBuffer::new(dev, k)?,
                            weights: DeviceBuffer::new(dev, k)?,
                            sidx: DeviceBuffer::new(dev, k)?,
                            list: DeviceBuffer::new(dev, k)?,
                            n_list: DeviceBuffer::zeroed(dev, 1, &stream)?,
                            first: DeviceBuffer::zeroed(dev, 1, &stream)?,
                            stats: DeviceBuffer::zeroed(dev, 3, &stream)?,
                            armed: std::cell::Cell::new(None),
                        })
                    } else {
                        None
                    },
                    cache_group: model.layers.iter().filter_map(|l| match &l.ffn {
                        FfnWeights::Moe { gate_exps, .. } if gate_exps.host_experts.is_some() =>
                            Some(gate_exps.cache_capacity() / moe.n_experts_used), _ => None,
                    }).min().unwrap_or(1).max(1),
                    // The mailbox kernels move rows as 16-byte units.
                    cpu: if mapped_layers > 0 && crate::moe_cpu::enabled() && cfg.n_embd % 4 == 0 {
                        let mut refs: Vec<Option<crate::moe_cpu::LayerRef>> = vec![None; model.layers.len()];
                        for &l in &shard.layers {
                            refs[l] = cpu_expert_layer(&model.layers[l], moe.n_experts_used);
                        }
                        if refs.iter().any(Option::is_some) {
                            // Prompt batches weigh the CPU against this GPU's link.
                            let shape = crate::moe_cpu::PromptShape {
                                n_experts: moe.n_experts,
                                top_k: moe.n_experts_used,
                                max_batch: b,
                                h2d_gbps: if crate::moe_cpu::prompt_enabled() && b >= GROUPED_MIN {
                                    crate::loader::h2d_gbps(dev)
                                } else {
                                    None
                                },
                            };
                            device::set_device(dev)?;
                            let router = |l: usize| match &model.layers[l].ffn {
                                FfnWeights::Moe { router, .. } => router.floats(&stream),
                                _ => None,
                            };
                            Some(crate::moe_cpu::CpuExperts::new(dev, refs, cfg.n_embd, moe.expert_ff, &shape, &router,
                                &stream)?)
                        } else {
                            None
                        }
                    } else {
                        None
                    },
                    few: if mapped_layers > 0 && crate::moe_cpu::enabled() {
                        Some(moe_few::MoeFew::at_home(&stream, moe.n_experts_used, moe.expert_ff, cfg.n_embd)?)
                    } else {
                        None
                    },
                }),
                None => None,
            };

            let hc_scratch = match &cfg.hc {
                Some(h) => Some(HcScratch {
                    xn: DeviceBuffer::new(dev, b * hc_width)?,
                    gate: DeviceBuffer::new(dev, b * hc_width)?,
                    lo: DeviceBuffer::new(dev, b * h.low_rank)?,
                    inject: DeviceBuffer::new(dev, b * h.count * h.count)?,
                    inject_ffn: DeviceBuffer::new(dev, HC_MIX_MAX * h.count * h.count)?,
                    pending: std::cell::Cell::new(None),
                    ple: match &cfg.ple {
                        Some(p) if shard.layers.contains(&p.layer) => Some(PleScratch {
                            emb_host: std::cell::RefCell::new(airun_cuda::PinnedBuffer::new(b * p.n_heads() * p.head_dim)?),
                            emb: DeviceBuffer::new(dev, b * p.n_heads() * p.head_dim)?,
                            key: DeviceBuffer::new(dev, b * hc_width)?,
                            value: DeviceBuffer::new(dev, b * cfg.n_embd)?,
                            gated: DeviceBuffer::new(dev, b * hc_width)?,
                            hist: DeviceBuffer::zeroed(dev, p.conv_history() * hc_width, &stream)?,
                            hist_scratch: DeviceBuffer::new(dev, p.conv_history() * hc_width)?,
                            uploaded: airun_cuda::Event::new()?,
                            staged: std::cell::RefCell::new(Vec::new()),
                        }),
                        _ => None,
                    },
                }),
                None => None,
            };

            // The MTP head's block, on the output's GPU, has an index too.
            let head = (model.mtp.is_some() && states.len() + 1 == placement.shards.len()).then_some(cfg.n_run_layers());
            let sparse = shard.layers.iter().any(|&l| cfg.qsa_ratio(l, ctx).is_some());
            let qsa_scratch = match (&cfg.indexer, cfg.qsa_extent(shard.layers.iter().copied().chain(head), ctx)) {
                (Some(ix), Some(e)) => {
                    let rows = if sparse { b } else { cfg.head_queries(b) };
                    Some(QsaScratch {
                        rows,
                        q: DeviceBuffer::new(dev, rows * ix.heads * ix.dim)?,
                        k: DeviceBuffer::new(dev, b * ix.dim)?,
                        scores: DeviceBuffer::new(dev, QSA_GROUP.min(rows) * e.stride)?,
                        stride: e.stride,
                        list: DeviceBuffer::new(dev, 1 + e.width)?,
                        mask: DeviceBuffer::new(dev, rows * e.words)?,
                        words: e.words,
                        counts: DeviceBuffer::zeroed(dev, qsa::SHARED_COUNTS, &stream)?,
                    })
                }
                _ => None,
            };

            let split = shard.layers.iter().any(|&l| model.layers[l].ffn_cpu.is_some());
            let ffn_cpu = if split {
                Some(FfnCpuState {
                    out: DeviceBuffer::new(dev, b * cfg.n_embd)?,
                    input: airun_cuda::Event::new()?,
                    copy: Stream::new(dev)?,
                    copied: [airun_cuda::Event::new()?, airun_cuda::Event::new()?],
                    used: [airun_cuda::Event::new()?, airun_cuda::Event::new()?],
                    slot: [std::cell::Cell::new(None), std::cell::Cell::new(None)],
                })
            } else {
                None
            };
            let embed_stage = match &model.token_embd_host {
                Some(_) if shard.hosts_embedding && b >= EMBED_STAGE_MIN
                    && std::env::var("AIRUN_NO_EMBED_STAGE").map_or(true, |v| v.trim() == "0") => {
                    let rb = model.token_embd.row_bytes;
                    let iota: Vec<i32> = (0..b as i32).collect();
                    let ids = DeviceBuffer::new(dev, b)?;
                    ids.copy_from_host_at(0, &iota, &stream)?;
                    stream.synchronize()?;
                    Some(EmbedStage {
                        host: std::cell::RefCell::new(airun_cuda::PinnedBuffer::new(b * rb)?),
                        dev: DeviceBuffer::new(dev, b * rb)?,
                        iota: ids,
                        uploaded: airun_cuda::Event::new()?,
                        staged: std::cell::Cell::new(0),
                    })
                }
                _ => None,
            };
            let embed_bytes = if embed_stage.is_some() { b * model.token_embd.row_bytes } else { 0 };
            states.push(DeviceState {
                device: dev,
                staged: None,
                embed_stage,
                ffn_cpu,
                stream,
                side: Stream::new(dev)?,
                fork: airun_cuda::Event::new()?,
                join: airun_cuda::Event::new()?,
                ahead: Stream::ahead(dev)?,
                l2_room: l2_ahead::room(dev)?,
                sent: airun_cuda::Event::new()?,
                copied: airun_cuda::Event::new()?,
                hand: if placement.shards.len() > 1 && b >= HANDOFF_STAGE_MIN && handoff_stage_on() {
                    let devices: Vec<i32> = placement.shards.iter().map(|s| s.device).collect();
                    let ple_floats = match &cfg.ple {
                        Some(p) if shard.layers.contains(&p.layer) => b * p.n_heads() * p.head_dim,
                        _ => 0,
                    };
                    let (embed_bytes, ple_floats) = if early_inputs_on() { (embed_bytes, ple_floats) } else { (0, 0) };
                    Handoff::new(&devices, states.len(), b, hc_width, embed_bytes, ple_floats)?
                } else {
                    None
                },
                x: DeviceBuffer::new(dev, b * hc_width)?,
                xb: DeviceBuffer::new(dev, b * cfg.n_embd)?,
                xb2: DeviceBuffer::new(dev, b * cfg.n_embd)?,
                q: DeviceBuffer::new(dev, head_rows * q_width)?,
                k: DeviceBuffer::new(dev, b * k_width)?,
                v: DeviceBuffer::new(dev, b * v_width)?,
                attn: DeviceBuffer::new(dev, head_rows * attn_width)?,
                attn_partial: DeviceBuffer::new(dev, cfg.n_head * ops::attention_splits(ctx) * (cfg.head_dim + 2))?,
                rows_tab: None,
                rows_partial: None,
                verify_partial: None,
                kv_stage: if shard.kv_ram_cells.is_empty() { None } else {
                    let bytes = cfg.n_head_kv * ctx * cfg.kv_type.row_bytes(cfg.head_dim);
                    Some((DeviceBuffer::new(dev, bytes)?, DeviceBuffer::new(dev, bytes)?))
                },
                gate: DeviceBuffer::new(dev, b * ffn_width.max(1))?,
                up: DeviceBuffer::new(dev, b * ffn_width.max(1))?,
                positions: DeviceBuffer::new(dev, b)?,
                tokens: DeviceBuffer::new(dev, b)?,
                rope_shift,
                mpos: DeviceBuffer::new(dev, 3 * b)?,
                logits: if shard.hosts_output {
                    Some(DeviceBuffer::new(dev, cfg.vocab_size)?)
                } else {
                    None
                },
                // 36 bytes per 32 floats; sized for the widest input any
                // matvec on this device sees (xb, gate, or attn).
                q8act: QAct {
                    buf: DeviceBuffer::new(
                        dev,
                        b * cfg.n_embd.max(ffn_width).max(attn_width).max(hc_width) / 32 * 36,
                    )?,
                    valid: std::cell::Cell::new(false),
                    host_x: std::cell::RefCell::new(None),
                    host_y: std::cell::RefCell::new(None),
                    host_valid: std::cell::Cell::new(false),
                    host_mid: std::cell::RefCell::new((Vec::new(), Vec::new())),
                    // The hyper-connection down mix reads all streams
                    // (hc_width); without it a 512-token NVFP4 Qwen4 prefill
                    // wrote past the end.
                    fp4: if model_has_nvfp4 && ops::fp4_supported() {
                        Some(DeviceBuffer::new(dev, ops::nvfp4_act_bytes(b,
                            cfg.n_embd.max(ffn_width).max(attn_width).max(hc_width).next_multiple_of(64)))?)
                    } else {
                        None
                    },
                    fp4_valid: std::cell::Cell::new(false),
                    mixed: std::cell::Cell::new(false),
                },
                hybrid: hybrid_scratch,
                moe: moe_scratch,
                hc: hc_scratch,
                qsa: qsa_scratch,

                states: layer_states,
                layers: shard.layers.clone(),
                stash: Vec::new(),
                late: None,
            });
        }

        let pool = expert_pool::ExpertPool::new(&model, &states, max_batch, ctx)?;
        let mut rt = Self {
            model,
            tokenizer: std::sync::Arc::new(tokenizer),
            states,
            ctx,
            max_batch,
            n_past: 0,
            history: Vec::new(),
            decode_graph: None,
            mixed_graphs: None,
            rows_logits: None,
            rows_topk: None,
            rows_last: 0,
            mixed_graph_off: false,
            prefill_graphs: Vec::new(),
            next_chunk: None,
            prefetched: None,
            dma_out: std::cell::Cell::new(false),
            pipe: Default::default(),
            prefill_graph_off: false,
            prefill_graph_fails: 0,
            turn_snap: None,
            snap_dev: None,
            snap_dev_off: false,
            snap_mid: std::cell::Cell::new(None),
            pick: None,
            chain: None,
            logits_host: None,
            sparse: None,
            defer: false,
            put_off: false,
            skip_logits: false,
            spec: None,
            images: Vec::new(),
            image_rows: None,
            embeds_ready: false,
            head_embeds: false,
            rope_shift: 0,
            image_spans: Vec::new(),
            slots: vec![SlotStore::default()],
            active_slot: 0,
            mixed: None,
            mixed_t: 1,
            mixed_past: Vec::new(),
            mixed_head: false,
            rows_spec: None,
            draft: 0,
            prefill_hook: None,
            prompt_pass: false,
            place_due: false,
            decode_passes: 0,
            loan: None,
            head_share: None,
            spare: Vec::new(),
            pool_extra: None,
            scratch: None,
            plain_batch_ns: Default::default(),
            ple_read: Default::default(),
            pool,
        };
        rt.setup_kv_loans()?;
        Ok(rt)
    }

    /// Installs (or with None removes) a callback told after each prefill
    /// batch how far the prompt has got -- what llama-server's
    /// `return_progress` streams as `prompt_progress`. The batch is queued,
    /// not waited on, when the call comes; the launch queue keeps the host at
    /// most about a batch ahead of the GPU.
    pub fn set_prefill_hook(&mut self, hook: Option<PrefillHook>) {
        self.prefill_hook = hook;
    }

    /// Takes the prefill hook back out, to install again for a later call.
    pub fn take_prefill_hook(&mut self) -> Option<PrefillHook> {
        self.prefill_hook.take()
    }

    /// Reports `processed` of `total` prompt tokens (`cached` of them from
    /// the cache) to the prefill hook, if any.
    pub(crate) fn prefill_report(&mut self, processed: usize, total: usize, cached: usize, start: std::time::Instant) {
        if let Some(h) = self.prefill_hook.as_mut() {
            h(PrefillProgress { total, cached, processed, elapsed_ms: start.elapsed().as_millis() as u64 });
        }
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    /// Tensor-cache hits/misses, including prefill and warm-up.
    /// Milliseconds spent (waiting on the GPU for routing, reading expert
    /// misses) since load; the first includes all GPU work queued before it.
    /// The streamed experts' RAM tier: bytes pinned, VRAM misses it served
    /// and misses read from the file.
    pub fn expert_ram_stats(&self) -> (usize, u64, u64) {
        self.states.iter().filter_map(|s| s.moe.as_ref()?.ram.as_ref()).fold((0, 0, 0), |(b, h, r), t| {
            let t = t.borrow();
            (b + t.held(), h + t.hits, r + t.reads + t.refused)
        })
    }

    pub fn expert_stream_timing(&self) -> (f64, f64) {
        self.states.iter().filter_map(|s| s.moe.as_ref())
            .fold((0.0, 0.0), |(w, r), m| { let (a, b) = m.timing.get(); (w + a, r + b) })
    }

    pub fn expert_cache_stats(&self) -> (u64, u64) {
        let stream = self.model.layers.iter().fold((0, 0), |(hits, misses), layer| {
            if let FfnWeights::Moe { gate_exps, up_exps, down_exps, .. } = &layer.ffn {
                [gate_exps, up_exps, down_exps].iter().fold((hits, misses), |(h, m), w| {
                    let (wh, wm) = w.cache_stats(); (h + wh, m + wm)
                })
            } else { (hits, misses) }
        });
        // Mapped experts count once per routed expert, not per tensor.
        let (mh, mm) = self.states.iter().filter_map(|s| s.moe.as_ref())
            .fold((0, 0), |(h, m), s| { let (a, b) = s.mapped_hits.get(); (h + a, m + b) });
        (stream.0 + mh, stream.1 + mm)
    }

    /// Tokens per forward pass this runtime was built for, which the planner
    /// may have lowered from the batch asked for.
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn n_past(&self) -> usize {
        self.n_past
    }

    /// Starts a fresh sequence.
    ///
    /// A KV cache only needs its position counter reset, because entries are
    /// overwritten by position. A recurrent state does not: it accumulates every
    /// token it has seen, so it has to be zeroed or the next sequence would
    /// continue the previous one.
    pub fn reset(&mut self) {
        self.n_past = 0;
        self.history.clear();
        // Its KV rows are about to be overwritten.
        self.turn_snap = None;
        self.image_spans.clear();
        let _ = self.set_rope_shift(0);
        self.late_forget();
        for st in &self.states {
            if device::set_device(st.device).is_err() {
                continue;
            }
            for state in &st.states {
                if let LayerState::Delta { state, conv } = state {
                    let _ = state.fill_zero(&st.stream);
                    let _ = conv.fill_zero(&st.stream);
                }
            }
            if let Some(p) = st.hc.as_ref().and_then(|h| h.ple.as_ref()) {
                let _ = p.hist.fill_zero(&st.stream);
            }
            let _ = st.stream.synchronize();
        }
    }

    /// Makes the runtime usable again after a panic unwound through its
    /// caller: every slot empty, whatever was queued finished. Err when the
    /// panic came from inside a pass or a slot switch: what is half set there
    /// (a graph being captured, states moved out of a shard) could turn into
    /// wrong text rather than an error.
    pub fn recover(&mut self) -> Result<()> {
        let mid_pass = self.mixed.is_some() || self.mixed_head || self.defer || self.skip_logits
            || self.image_rows.is_some() || self.next_chunk.is_some();
        let whole = |states: &[Vec<LayerState>]| states.len() == self.states.len()
            && states.iter().zip(&self.states).all(|(s, st)| s.len() == st.layers.len());
        let moved = self.states.iter().any(|st| st.states.len() != st.layers.len())
            || self.slots.iter().enumerate().any(|(s, slot)| s != self.active_slot && !whole(&slot.states));
        if mid_pass || moved {
            return Err(CoreError::Other("an internal error interrupted a pass through the model".into()));
        }
        for st in &self.states {
            device::set_device(st.device)?;
            // Also fails on a stream left capturing a graph.
            st.stream.synchronize()?;
        }
        self.rows_spec = None;
        self.prefetched = None;
        self.mixed_graphs = None;
        for s in 0..self.slots.len() {
            self.switch_slot(s)?;
            self.reset();
            self.set_head_synced(s, false);
        }
        self.switch_slot(0)
    }

    /// The sequence in the caches, as bytes: its tokens, the KV rows they
    /// filled, and every recurrent state (delta-net matrices and convolution
    /// histories, the QSA key ring, the PLE history). [`load_state`] puts it
    /// back, so a conversation resumes without replaying its prompt --
    /// llama-server's slot save and restore.
    pub fn save_state(&self) -> Result<Vec<u8>> {
        if !self.image_spans.is_empty() {
            return Err(CoreError::Other(
                "a conversation holding images cannot be saved yet; send the images again after a restore".into()));
        }
        let mut out = Vec::new();
        out.extend_from_slice(STATE_MAGIC);
        for v in self.state_fingerprint() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(self.n_past as u64).to_le_bytes());
        out.extend_from_slice(&(self.history.len() as u64).to_le_bytes());
        for t in &self.history {
            out.extend_from_slice(&t.to_le_bytes());
        }
        self.walk_state(true, |buf, offset, len, stream| buf.save(offset, len, stream, &mut out))?;
        Ok(out)
    }

    /// Restores what [`save_state`] wrote, for this same model and context.
    /// Returns how many tokens the caches now hold.
    pub fn load_state(&mut self, bytes: &[u8]) -> Result<usize> {
        let bad = |why: &str| CoreError::Other(format!(
            "the saved state cannot be restored: {why}; save it again with this model and --ctx-size"));
        let mut input = bytes.strip_prefix(STATE_MAGIC).ok_or_else(|| bad("it is not an airun state file"))?;
        let u64_at = |input: &mut &[u8]| -> Result<u64> {
            let (head, rest) = input.split_at_checked(8).ok_or_else(|| bad("it is truncated"))?;
            *input = rest;
            Ok(u64::from_le_bytes(head.try_into().unwrap()))
        };
        for want in self.state_fingerprint() {
            if u64_at(&mut input)? != want {
                return Err(bad("it was saved from a different model or context size"));
            }
        }
        let n_past = u64_at(&mut input)? as usize;
        let n_hist = u64_at(&mut input)? as usize;
        if n_past > self.ctx || n_hist != n_past {
            return Err(bad("its token count does not fit this context"));
        }
        let (hist, rest) = input.split_at_checked(n_hist * 4).ok_or_else(|| bad("it is truncated"))?;
        let history: Vec<u32> = hist.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        input = rest;
        self.loan_guard(n_past, 0)?;
        self.index_forget();
        // The rows written depend on the position, so it must be set first.
        self.n_past = n_past;
        self.turn_snap = None;
        let loaded = self.walk_state(true, |buf, offset, len, stream| buf.load(offset, len, stream, &mut input));
        if let Err(e) = loaded {
            // Half-written caches are garbage: start over rather than resume them.
            self.reset();
            return Err(e);
        }
        if !input.is_empty() {
            self.reset();
            return Err(bad("it has trailing data"));
        }
        self.history = history;
        if let Some(sp) = self.spec.as_mut() {
            sp.synced = false;
        }
        Ok(n_past)
    }

    /// The final hidden state (after the output norm) of every token of
    /// `tokens`, run as a fresh sequence, `n_embd` floats per token: what
    /// embeddings are pooled from. The caches then hold `tokens`.
    pub fn hidden_states(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.len() > self.ctx {
            return Err(CoreError::Other(format!(
                "{} tokens do not fit a context of {}; shorten the input or raise --ctx-size",
                tokens.len(), self.ctx)));
        }
        self.reset();
        if let Some(sp) = self.spec.as_mut() {
            sp.synced = false;
        }
        let n_embd = self.model.config.n_embd;
        let mut out = vec![0f32; tokens.len() * n_embd];
        for start in (0..tokens.len()).step_by(self.max_batch.max(1)) {
            let chunk = &tokens[start..(start + self.max_batch).min(tokens.len())];
            let ids: Vec<i32> = chunk.iter().map(|&t| t as i32).collect();
            let positions: Vec<i32> = (0..chunk.len()).map(|i| (self.n_past + i) as i32).collect();
            self.skip_logits = true;
            let queued = self.queue_forward(&ids, &positions);
            self.skip_logits = false;
            queued?;
            self.n_past += chunk.len();
            self.history.extend_from_slice(chunk);
            let st = self.states.last().expect("a runtime has at least one device");
            device::set_device(st.device)?;
            st.xb.copy_to_host(&mut out[start * n_embd..(start + chunk.len()) * n_embd], &st.stream)?;
            st.stream.synchronize()?;
        }
        Ok(out)
    }

    /// What a state file must agree with to be loaded here.
    fn state_fingerprint(&self) -> [u64; 6] {
        let cfg = &self.model.config;
        // How the block keys of a model with an indexer lie.
        let index = cfg.indexer.as_ref().map_or(0, |_| qsa::RUN as u64);
        [cfg.n_layers as u64 | index << 32, cfg.n_embd as u64, cfg.vocab_size as u64, self.ctx as u64,
            cfg.kv_type.row_bytes(cfg.head_dim) as u64, cfg.n_head_kv as u64]
    }

    /// Calls `f(buffer, offset, len, stream)` on every stretch of cache that
    /// holds the current sequence, in a fixed order. Without `kv`, only the
    /// state that does not stay valid when the sequence is cut back (see
    /// [`TurnSnapshot`]).
    fn walk_state(&self, kv: bool, mut f: impl FnMut(StateBuf<'_>, usize, usize, &Stream) -> Result<()>)
        -> Result<()> {
        self.walk_state_at(kv, |_, buf, offset, len, stream| f(buf, offset, len, stream))
    }

    /// [`walk_state`], also naming the shard each buffer is on.
    fn walk_state_at(&self, kv: bool,
                     mut f: impl FnMut(usize, StateBuf<'_>, usize, usize, &Stream) -> Result<()>) -> Result<()> {
        let cfg = &self.model.config;
        let row = cfg.kv_type.row_bytes(cfg.head_dim);
        for (si, st) in self.states.iter().enumerate() {
            let mut f = |buf: StateBuf<'_>, offset: usize, len: usize, stream: &Stream| f(si, buf, offset, len, stream);
            device::set_device(st.device)?;
            for state in &st.states {
                match state {
                    LayerState::Kv { k, v, qsa } => {
                        // [head][ctx][row]: the first n_past rows of each head.
                        for h in (0..cfg.n_head_kv).filter(|_| kv) {
                            f(StateBuf::U8(k), h * self.ctx * row, self.n_past * row, &st.stream)?;
                            f(StateBuf::U8(v), h * self.ctx * row, self.n_past * row, &st.stream)?;
                        }
                        if let Some(q) = qsa {
                            f(StateBuf::U16(&q.ring), 0, q.ring.len(), &st.stream)?;
                            // A block's pooled key comes from its own tokens and sits at
                            // its position: like the KV rows, it stays valid when the
                            // sequence is cut back past it. At a 248k context the turn
                            // snapshot copied ~30 MiB of them a layer, uncounted by the
                            // plan, and Flash-Next at --parallel 4 ran out of VRAM.
                            // Only the blocks in use: experts may borrow the rest.
                            if kv {
                                let dim = cfg.indexer.as_ref().map_or(0, |ix| ix.dim);
                                let len = qsa::pooled_len(self.n_past / q.ratio, dim).min(q.pooled.len());
                                f(StateBuf::U16(&q.pooled), 0, len, &st.stream)?;
                            }
                        }
                    }
                    LayerState::Delta { state, conv } => {
                        f(StateBuf::F32(state), 0, state.len(), &st.stream)?;
                        f(StateBuf::F32(conv), 0, conv.len(), &st.stream)?;
                    }
                }
            }
            if let Some(p) = st.hc.as_ref().and_then(|h| h.ple.as_ref()) {
                f(StateBuf::F32(&p.hist), 0, p.hist.len(), &st.stream)?;
            }
        }
        Ok(())
    }

    /// Runs `tokens` through the model and returns the logits for the last one.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.step(tokens)?;
        let st = &self.states[self.states.len() - 1];
        device::set_device(st.device)?;
        let logits = st
            .logits
            .as_ref()
            .ok_or_else(|| CoreError::Other("output shard has no logits buffer".into()))?;
        Ok(logits.to_vec(&st.stream)?)
    }

    /// Runs `tokens` through the model in one pass, as a prefill does, and hands
    /// every row's logits to `each(row, logits)` in order -- what a batched
    /// perplexity scores. The head runs eight rows at a time, so the logits of a
    /// whole chunk never sit in VRAM at once.
    pub fn forward_all(&mut self, tokens: &[u32], mut each: impl FnMut(usize, &[f32])) -> Result<()> {
        let n = tokens.len();
        if n > self.max_batch || self.n_past + n > self.ctx {
            return Err(CoreError::Other(format!(
                "{n} tokens at position {} do not fit a batch of {} and a context of {}; raise --batch-size or --ctx-size", self.n_past, self.max_batch, self.ctx)));
        }
        if let Some(sp) = self.spec.as_mut() {
            sp.synced = false;
        }
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let positions: Vec<i32> = (0..n).map(|i| (self.n_past + i) as i32).collect();
        self.skip_logits = true;
        let queued = self.queue_forward(&ids, &positions);
        self.skip_logits = false;
        queued?;
        self.n_past += n;
        self.history.extend_from_slice(tokens);

        let cfg = &self.model.config;
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        let out_w = self.model.output_tensor();
        const ROWS: usize = 8;
        let buf = DeviceBuffer::<f32>::new(st.device, ROWS * cfg.vocab_size)?;
        let mut host = vec![0f32; ROWS * cfg.vocab_size];
        for r0 in (0..n).step_by(ROWS) {
            let m = ROWS.min(n - r0);
            ops::matvec(out_w.kernel_type(), out_w.ptr(), st.xb.offset_ptr(r0 * cfg.n_embd),
                buf.as_mut_ptr(), cfg.n_embd, cfg.vocab_size, m, out_w.row_bytes, &st.stream)?;
            if out_w.global_scale != 1.0 {
                ops::scale(buf.as_mut_ptr(), out_w.global_scale, m * cfg.vocab_size, &st.stream)?;
            }
            buf.copy_to_host(&mut host[..m * cfg.vocab_size], &st.stream)?;
            st.stream.synchronize()?;
            for i in 0..m {
                each(r0 + i, &host[i * cfg.vocab_size..(i + 1) * cfg.vocab_size]);
            }
        }
        Ok(())
    }

    /// [`forward`], with the logits landing in a reused pinned buffer rather
    /// than a fresh vector: a pageable copy of a 152k vocabulary goes through a
    /// driver staging buffer every token.
    fn forward_pinned(&mut self, tokens: &[u32]) -> Result<&mut [f32]> {
        self.step(tokens)?;
        let st = &self.states[self.states.len() - 1];
        device::set_device(st.device)?;
        let logits = st
            .logits
            .as_ref()
            .ok_or_else(|| CoreError::Other("output shard has no logits buffer".into()))?;
        if self.logits_host.as_ref().is_none_or(|h| h.len() != logits.len()) {
            self.logits_host = Some(airun_cuda::PinnedBuffer::new(logits.len())?);
        }
        let host = self.logits_host.as_mut().expect("allocated above");
        logits.copy_to_host(host.as_mut_slice(), &st.stream)?;
        st.stream.synchronize()?;
        self.experts_ok()?;
        Ok(self.logits_host.as_mut().expect("allocated above").as_mut_slice())
    }

    /// [`Self::forward_pinned`] for a sampler that can work from a row's best
    /// logits (`Sampler::sparse_rank`): the GPU selects the best
    /// SPARSE_CANDIDATES, and only they (512 bytes) cross to the host. The
    /// full row stays on the device for [`Self::logits_to_host`] in case the
    /// sampler refuses them. None when there is no top-k scratch (an
    /// unsupported vocabulary) or AIRUN_NO_SPARSE_SAMPLING=1.
    ///
    /// Copying Qwen4's 248k logits and selecting over them on the host left
    /// the GPU idle ~0.3 ms of every sampled token.
    fn forward_sparse(&mut self, tokens: &[u32]) -> Result<Option<Vec<(u32, f32)>>> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var("AIRUN_NO_SPARSE_SAMPLING").is_ok_and(|v| v.trim() != "0"));
        let vocab = self.model.config.vocab_size;
        let k = crate::sample::SPARSE_CANDIDATES;
        let Some(scratch) = ops::topk_scratch(1, vocab, k).filter(|_| !off) else {
            self.forward_pinned(tokens)?;
            return Ok(None);
        };
        self.step(tokens)?;
        let st = &self.states[self.states.len() - 1];
        device::set_device(st.device)?;
        if self.sparse.is_none() {
            self.sparse = Some((DeviceBuffer::new(st.device, 2 * k)?, DeviceBuffer::new(st.device, scratch)?,
                airun_cuda::PinnedBuffer::new(2 * k)?));
        }
        let logits = st.logits.as_ref()
            .ok_or_else(|| CoreError::Other("output shard has no logits buffer".into()))?;
        let (out, scratch, host) = self.sparse.as_mut().expect("allocated above");
        ops::topk_rows(logits.as_ptr(), 1, vocab, k, out.as_mut_ptr(), scratch.as_mut_ptr(), &st.stream)?;
        out.copy_to_host(host.as_mut_slice(), &st.stream)?;
        st.stream.synchronize()?;
        let cands = {
            let h = host.as_slice();
            (0..k).map(|i| (h[k + i].to_bits(), h[i])).collect()
        };
        self.experts_ok()?;
        Ok(Some(cands))
    }

    /// The last step's logits row, still on the device, to the pinned host
    /// buffer (after [`Self::forward_sparse`], when the sampler refused).
    fn logits_to_host(&mut self) -> Result<&mut [f32]> {
        let st = &self.states[self.states.len() - 1];
        device::set_device(st.device)?;
        let logits = st.logits.as_ref()
            .ok_or_else(|| CoreError::Other("output shard has no logits buffer".into()))?;
        if self.logits_host.as_ref().is_none_or(|h| h.len() != logits.len()) {
            self.logits_host = Some(airun_cuda::PinnedBuffer::new(logits.len())?);
        }
        let host = self.logits_host.as_mut().expect("allocated above");
        logits.copy_to_host(host.as_mut_slice(), &st.stream)?;
        st.stream.synchronize()?;
        Ok(host.as_mut_slice())
    }

    /// [`forward`] for greedy decoding: the argmax of the logits, computed on
    /// the GPU, so four bytes cross the bus instead of the whole vocabulary.
    /// Picks the same token as [`crate::Sampler`] with temperature 0.
    fn forward_argmax(&mut self, tokens: &[u32]) -> Result<u32> {
        self.step(tokens)?;
        let last = self.states.len() - 1;
        let st = &self.states[last];
        device::set_device(st.device)?;
        let logits = st
            .logits
            .as_ref()
            .ok_or_else(|| CoreError::Other("output shard has no logits buffer".into()))?;
        if self.pick.is_none() {
            self.pick = Some((
                DeviceBuffer::new(st.device, 1)?,
                airun_cuda::PinnedBuffer::new(1)?,
                DeviceBuffer::new(st.device, ops::ARGMAX_SCRATCH)?,
            ));
        }
        let (dev, host, scratch) = self.pick.as_mut().expect("allocated above");
        ops::argmax(logits.as_ptr(), logits.len(), dev.as_mut_ptr(), scratch.as_mut_ptr(),
                    std::ptr::null_mut(), &st.stream)?;
        dev.copy_to_host(host.as_mut_slice(), &st.stream)?;
        st.stream.synchronize()?;
        let pick = host.as_slice()[0] as u32;
        self.experts_ok()?;
        Ok(pick)
    }

    /// Whether greedy decode can run as a [`ChainGraph`]: where the graphed
    /// step runs, and not on a hybrid, whose recurrent state would absorb a
    /// speculative step that the end of a generation then throws away.
    /// Whether a MoE layer uploads its missed experts from the host (the
    /// expert cache with experts read from the file): it reads the routing
    /// back mid-pass, which a captured graph cannot hold (the capture fails
    /// with cudaErrorStreamCaptureInvalidated).
    pub(crate) fn uploads_experts(&self) -> bool {
        self.states.iter().any(|s| s.moe.as_ref().is_some_and(|m| m.upload.is_some()))
    }

    fn chain_eligible(&self) -> bool {
        self.states.len() == 1
            && !graphs_disabled()
            && !decode_pipeline_disabled()
            && !self.model.config.is_hybrid()
            && !self.states[0].moe.as_ref().is_some_and(|m| m.upload.is_some())
    }

    /// Puts `token` and the current position where the chained step reads them.
    fn chain_seed(&mut self, token: u32) -> Result<()> {
        let mut ch = match self.chain.take() {
            Some(ch) => ch,
            None => {
                let dev = self.states[0].device;
                ChainGraph {
                    graph: None,
                    scratch: DeviceBuffer::new(dev, ops::ARGMAX_SCRATCH)?,
                    slots: airun_cuda::PinnedBuffer::new(2)?,
                    ready: [airun_cuda::Event::new()?, airun_cuda::Event::new()?],
                    seed: airun_cuda::PinnedBuffer::new(2)?,
                    launches: 0,
                }
            }
        };
        // The previous chain's seed copies finished before its first pick was
        // read, so the staging is free to overwrite.
        ch.seed.as_mut_slice()[0] = token as i32;
        ch.seed.as_mut_slice()[1] = self.n_past as i32;
        let st = &mut self.states[0];
        device::set_device(st.device)?;
        let queued = st.tokens.copy_from_host(&ch.seed.as_slice()[..1], &st.stream)
            .and_then(|_| st.positions.copy_from_host(&ch.seed.as_slice()[1..], &st.stream));
        self.chain = Some(ch);
        Ok(queued?)
    }

    /// Queues one chained step; returns the slot its pick lands in.
    fn chain_launch(&mut self) -> Result<usize> {
        self.loan_guard(self.n_past + 2, 1)?;
        let mut ch = self.chain.take().ok_or_else(|| {
            CoreError::Other("chained decode launched before it was seeded; this is a bug".into())
        })?;
        device::set_device(self.states[0].device)?;
        if ch.graph.is_none() {
            // SAFETY of the capture: everything queued lives in `self` or in
            // `ch`, both of which outlive the graph.
            airun_cuda::Graph::begin_capture(&self.states[0].stream)?;
            let queued = self.queue_forward_with(&[0], &[0], false).and_then(|_| {
                let st = &self.states[0];
                let logits = st.logits.as_ref().ok_or_else(|| {
                    CoreError::Other("output shard has no logits buffer".into())
                })?;
                ops::argmax(logits.as_ptr(), logits.len(), st.tokens.as_mut_ptr(),
                            ch.scratch.as_mut_ptr(), st.positions.as_mut_ptr(), &st.stream)?;
                Ok(())
            });
            let ended = airun_cuda::Graph::end_capture(&self.states[0].stream);
            let built = queued.and_then(|_| Ok(ended?));
            match built {
                Ok(graph) => ch.graph = Some(graph),
                Err(e) => {
                    self.chain = Some(ch);
                    return Err(e);
                }
            }
        }
        let st = &self.states[0];
        let slot = ch.launches % 2;
        let queued = ch.graph.as_ref().expect("graph was just built").launch(&st.stream)
            .and_then(|_| st.tokens.copy_to_host(&mut ch.slots.as_mut_slice()[slot..slot + 1], &st.stream))
            .and_then(|_| ch.ready[slot].record(&st.stream));
        ch.launches += 1;
        self.chain = Some(ch);
        queued?;
        Ok(slot)
    }

    /// Waits for the chained step that fills `slot` and returns its pick.
    fn chain_read(&self, slot: usize) -> Result<u32> {
        let ch = self.chain.as_ref().ok_or_else(|| {
            CoreError::Other("chained decode read before it was seeded; this is a bug".into())
        })?;
        ch.ready[slot].synchronize()?;
        Ok(ch.slots.as_slice()[slot] as u32)
    }

    /// Saves the routing profile; a failure is reported and otherwise ignored,
    /// since the profile only speeds up the next load.
    fn save_expert_profile(&self) {
        if let Some(p) = &self.model.expert_profile {
            let mut p = p.borrow_mut();
            if let Err(e) = p.save() {
                eprintln!("warning: cannot save the expert routing profile to {} ({e}); the next load                     will place experts without it -- check the directory is writable, or set                     AIRUN_EXPERT_PROFILE to another path", p.path().display());
            }
        }
    }

    /// Streamed experts: puts each layer's most routed experts of earlier
    /// runs (the routing profile) in its VRAM slots, and the next most routed
    /// in the RAM tier, before the first request. Without it every expert's
    /// first use is a read from the file: Qwen4 Flash-Next generated its
    /// first 300 tokens at 11.5 tok/s for that, 27 once warm. Returns the
    /// bytes read; 0 without streamed experts or a profile.
    /// AIRUN_NO_EXPERT_WARM=1 skips it.
    pub fn warm_experts(&mut self) -> Result<u64> {
        // A warmed expert's score in the tier is its share of the layer's
        // routings times the expert count: 1 for an average expert. The
        // tier then counts each later miss as 1, so an expert the profile
        // did not expect takes the block of a below-average one the first
        // time it is routed. At 10 per average expert, 60% of a
        // generation's misses were refused a block and read from the file.
        let share_scale = self.model.config.moe.as_ref().map_or(1.0, |m| m.n_experts as f32);
        /// Tier reads issued together.
        const READS: usize = 384;
        if std::env::var("AIRUN_NO_EXPERT_WARM").is_ok_and(|v| v.trim() != "0") {
            return Ok(0);
        }
        let Some(profile) = &self.model.expert_profile else { return Ok(0) };
        let profile = profile.borrow();
        let mut bytes = 0u64;
        for st in &self.states {
            let Some(m) = &st.moe else { continue };
            let (Some(upload), Some(reader)) = (&m.upload, &m.reader) else { continue };
            // Only with the RAM tier: reading ahead without it took the load
            // from 25 to over 100 s for experts the file cache then lost.
            if m.ram.is_none() { continue; }
            let mut staging = upload.borrow_mut();
            // (share of the layer's routings, layer, expert) of what VRAM does not take
            let mut rest: Vec<(f32, usize, usize)> = Vec::new();
            for &l in &st.layers {
                let FfnWeights::Moe { gate_exps, up_exps, down_exps, .. } = &self.model.layers[l].ffn else { continue };
                if gate_exps.host_experts.is_none() { continue; }
                let Some(shares) = profile.shares(l) else { continue };
                let order = profile.order(l);
                let cap = gate_exps.cache_capacity().min(order.len());
                let top: Vec<i32> = order[..cap].iter().map(|&e| e as i32).collect();
                let tensors = [gate_exps, up_exps, down_exps];
                let fail = |e: CoreError| { tensors.iter().for_each(|w| w.invalidate_experts()); e };
                let mut picks = Vec::with_capacity(3);
                for w in tensors {
                    picks.push(w.select_experts(&top).map_err(fail)?);
                }
                upload_experts(&tensors, &picks, staging.as_mut_slice(), reader, None, &|_| 0.0, &st.stream)
                    .map_err(fail)?;
                // The staging buffer is the next layer's too.
                st.stream.synchronize()?;
                bytes += tensors.iter().zip(&picks).map(|(w, p)| (p.1.len() * w.expert_stride) as u64).sum::<u64>();
                rest.extend(order[cap..].iter().filter(|&&e| shares[e] > 0.0).map(|&e| (shares[e], l, e)));
            }
            let Some(ram) = &m.ram else { continue };
            let mut ram = ram.borrow_mut();
            ram.begin();
            rest.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut reads = Vec::new();
            let mut keys = Vec::new();
            let mut flush = |reads: &mut Vec<(usize, u64, &mut [u8])>, keys: &mut Vec<(usize, u32)>, ram: &mut ExpertRam|
                -> Result<()> {
                let n: u64 = reads.iter().map(|r| r.2.len() as u64).sum();
                if let Err(e) = reader.read_all(std::mem::take(reads)) {
                    keys.drain(..).for_each(|k| ram.forget(k));
                    return Err(CoreError::Other(format!(
                        "reading experts from the model file failed ({e}); check the drive and that the file is unchanged")));
                }
                keys.clear();
                bytes += n;
                Ok(())
            };
            'fill: for (share, l, e) in rest {
                let FfnWeights::Moe { gate_exps, up_exps, down_exps, .. } = &self.model.layers[l].ffn else { continue };
                for w in [gate_exps, up_exps, down_exps] {
                    let Some(offset) = w.expert_file_offset(e) else { continue };
                    let key = (w.data.as_ptr() as usize, e as u32);
                    match ram.block(key, w.expert_stride, share * share_scale) {
                        Some(b) if !b.filled => {
                            keys.push(key);
                            // SAFETY: a tier block of expert_stride bytes, handed
                            // out once in this pass.
                            reads.push((offset.0, offset.1, unsafe { std::slice::from_raw_parts_mut(b.ptr, w.expert_stride) }));
                        }
                        Some(_) => {}
                        // The tier is full; the rest are routed less.
                        None => break 'fill,
                    }
                }
                if reads.len() >= READS {
                    flush(&mut reads, &mut keys, &mut ram)?;
                }
            }
            flush(&mut reads, &mut keys, &mut ram)?;
            // The counters are for what requests do.
            (ram.hits, ram.reads, ram.refused) = (0, 0, 0);
        }
        Ok(bytes)
    }

    /// Queues `tokens` into the caches without reading anything back: a
    /// prompt chunk that is not the last. Successive chunks overlap across
    /// GPUs; [`Self::forward`] on the last one waits for all of them.
    pub fn prefill_chunk(&mut self, tokens: &[u32]) -> Result<()> {
        self.step(tokens)
    }

    /// Runs `tokens` through the model, leaving the last one's logits on the
    /// device.
    fn step(&mut self, tokens: &[u32]) -> Result<()> {
        // Past what a decode pass can be (a token, a verify, batched rows):
        // a prompt chunk, whose routing stays out of the swap scores.
        let prompt = tokens.len() > crate::moe_cpu::TOKENS;
        self.step_inner(tokens)?;
        self.prompt_pass = prompt;
        self.rebalance_experts()
    }

    fn step_inner(&mut self, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Err(CoreError::Other("forward called with no tokens".into()));
        }
        if tokens.len() > self.max_batch {
            return Err(CoreError::Other(format!(
                "batch of {} exceeds the {} this runtime was built for; \
                 raise --batch-size or feed the prompt in chunks",
                tokens.len(),
                self.max_batch
            )));
        }
        if self.n_past + tokens.len() > self.ctx {
            return Err(CoreError::Other(format!(
                "sequence would reach {} tokens, past the {} context this model was \
                 loaded with; raise --ctx-size or start a new conversation",
                self.n_past + tokens.len(),
                self.ctx
            )));
        }

        self.loan_guard(self.n_past + tokens.len(), tokens.len())?;
        self.index_follow()?;

        // The MTP head's cache does not follow a plain pass.
        if let Some(sp) = self.spec.as_mut() {
            sp.synced = false;
        }
        self.kick_cpu_experts(tokens.len());

        // Decode goes through a captured CUDA graph where possible: a step is
        // hundreds of tiny launches, and issuing them one by one measured
        // ~40% of a decode step as GPU idle time on a 1.7B.
        if tokens.len() < PREFILL_GRAPH_MIN {
            self.pipe_flush()?;
        }
        if tokens.len() == 1 && !graphs_disabled()
            && !self.states.iter().any(|s| s.moe.as_ref().is_some_and(|m| m.upload.is_some())) {
            return self.forward_decode_graphed(tokens[0]);
        }

        let n = tokens.len();
        let positions: Vec<i32> = (0..n).map(|i| (self.n_past + i) as i32).collect();
        let token_ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let issued = host_timing().then(std::time::Instant::now);
        // Rows prefetched for these tokens serve only this step.
        let pre = self.prefetched.take().filter(|p| p.0 == token_ids && p.3 == self.n_past)
            .map_or((false, false), |p| (p.1, p.2));
        if n >= PREFILL_GRAPH_MIN && self.prefill_graphable() {
            self.queue_forward_graphed(&token_ids, &positions, pre)?;
            self.pipe.borrow_mut().chunk += 1;
        } else {
            self.queue_forward(&token_ids, &positions)?;
        }
        if let Some(t) = issued {
            eprintln!("host: {n} tokens queued in {:.2} ms", t.elapsed().as_secs_f64() * 1000.0);
        }
        self.n_past += n;
        self.history.extend_from_slice(tokens);
        Ok(())
    }

    /// Wakes the CPU expert threads (moe_cpu.rs) for a pass of `n` tokens
    /// about to be queued, if they take it, so the first layer's request finds
    /// them spinning.
    pub(crate) fn kick_cpu_experts(&self, n: usize) {
        let k = self.model.config.moe.as_ref().map_or(0, |m| m.n_experts_used);
        // A prompt batch may hand experts to the CPU too (run_moe).
        if (n >= GROUPED_MIN || !crate::moe_cpu::CpuExperts::takes(n, k))
            && !(n >= GROUPED_MIN && crate::moe_cpu::prompt_enabled()) {
            return;
        }
        for st in &self.states {
            if let Some(cx) = st.moe.as_ref().and_then(|m| m.cpu.as_ref()) {
                cx.kick();
            }
        }
    }

    /// Prompt tokens one layer-by-layer pass takes at most (see
    /// [`Self::step_layered`]): AIRUN_LAYERED_TOKENS, default 8192. Its saved
    /// rows cost 8 bytes per token and model width on each GPU (27B: 168 MiB
    /// for 4096 tokens), 4 per stream on a hyper-connection model. Fewer where
    /// that keeps the rows in VRAM, for the answers of an expert pool to be
    /// added to (pool_prompt.rs), with room for areas beside them.
    fn layered_span(&self, upto: usize) -> usize {
        static SPAN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let span = *SPAN.get_or_init(|| std::env::var("AIRUN_LAYERED_TOKENS").ok()
            .and_then(|v| v.trim().parse().ok()).unwrap_or(8192));
        let most = span.max(self.max_batch) / self.max_batch;
        most.min(self.batches_in_vram(most, upto).unwrap_or(most)) * self.max_batch
    }

    /// Whether answers of the pool can be added after the batch's layer.
    fn pool_can_wait(&self) -> bool {
        self.model.config.hc.is_some() && self.max_batch > HC_FUSED_MAX
            && self.pool.as_ref().is_some_and(|p| p.prompt.is_some())
    }

    /// The most batches, of `most`, whose saved rows fit in the first shard's
    /// VRAM, at best with the smallest areas worth having beside them; None
    /// where nothing is to be gained from that, or not two of them fit.
    fn batches_in_vram(&self, most: usize, upto: usize) -> Option<usize> {
        if !self.pool_can_wait() {
            return None;
        }
        let row = self.model.config.head_width() * std::mem::size_of::<f32>() * self.max_batch;
        let room = self.span_room(0, upto);
        let fits = |b: usize, slots: usize| room.free >= b * row && room.slots(b * row) >= slots;
        (2..=most).rev().find(|&b| fits(b, room.most / 2 + 1)).or_else(|| (2..=most.min(4)).rev().find(|&b| fits(b, 0)))
    }

    /// Of a prompt with `done` tokens in the caches, `len` in all and an
    /// optional snapshot point, how many tokens from `done` go through
    /// [`Self::step_layered`] before the loop resumes batch by batch: the
    /// whole batches before the last one (whose logits the caller reads) or
    /// before the snapshot point. 0 when that is fewer than two batches, or
    /// no layer is read from disk, (on one GPU) staged from RAM or has
    /// experts in host memory with the VRAM free to copy them; with only
    /// such experts, when [`Self::span_pays`] says no.
    pub(crate) fn layered_take(&self, prompt: &[u32], done: usize, snap_at: Option<usize>) -> usize {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| std::env::var("AIRUN_NO_LAYERED").is_ok_and(|v| v.trim() != "0")) {
            return 0;
        }
        // With layers on disk, or in pinned RAM on one GPU: the staging VRAM
        // keeps the last layer copied (shard_layers), so a layer runs for
        // every batch of the span on one copy (27B Q4_K_M, 6 RAM layers on a
        // 5060 Ti at PCIe 3.0 x8, 3793 tokens: 603 -> 770 tok/s). On a split
        // the layer order loses the overlap of GPUs on batches (27B, 4420
        // tokens, two GPUs, when each batch still copied: 3.2 -> 3.9 s), so
        // with RAM layers there it stays off.
        let ram = crate::cpu::in_use() && self.states.len() == 1
            && self.model.layers.iter().any(|l| !l.ram_copies.is_empty());
        // Host-side experts: a batch of a prompt reads nearly all of a layer's
        // across PCIe, so layer by layer they are copied once for the span
        // instead (SpanExperts). That pays a copy of each layer's and, on a
        // split, the GPUs' overlap on batches: hence span_pays.
        // Qwen4-35B-A3B Q4_K_M with 96 of 256 experts a layer in RAM, 5060 Ti
        // (PCIe 3.0 x8) + 3060, prompts of 3.7k-17k tokens: ~780-870 ->
        // ~1340-1620 tok/s.
        let only_experts = self.model.disk.is_none() && !ram;
        if self.embeds_ready {
            return 0;
        }
        let mb = self.max_batch;
        let len = prompt.len();
        let take = match snap_at.filter(|&p| p > done && p < len) {
            Some(p) => p - done,
            None if len > done => (len - done - 1) / mb * mb,
            None => 0,
        };
        let mut take = take.min(self.layered_span(done + take));
        // A pool of experts takes a few tokens as one pass over all layers.
        if !self.pool_captures(mb) && take % mb < GROUPED_MIN {
            take -= take % mb;
        }
        if take <= mb || prompt[done..done + take].iter().any(|&t| is_image_token(t))
            || self.n_past + take > self.ctx || (only_experts && !self.span_pays(take, done + take)) {
            return 0;
        }
        take
    }

    /// The same as [`Self::step`] over `tokens` in batches of `max_batch`,
    /// one after another, but run one layer at a time across the batches
    /// wherever a layer's weights are staged from RAM or read from disk
    /// (--alloc, --disk-offload), or some of its experts live in host memory:
    /// each such layer is copied or read once for the whole span, not once
    /// per batch (the experts into [`SpanExperts`] areas). Layers in VRAM
    /// still run as a block per batch. Between runs each batch's residual and
    /// the fused norm the last layer left (x and xb; a hyper-connection model
    /// only its streams, x) wait in a buffer, and every layer sees the
    /// inputs, caches, recurrent states and positions the batch-by-batch
    /// order gives it, so the result is the same. `after` runs for each
    /// batch, in order, right after its output norm and logits on the output
    /// device, with the batch and its first position.
    pub(crate) fn step_layered(&mut self, tokens: &[u32],
                               after: &mut dyn FnMut(&mut Self, &[u32], usize) -> Result<()>) -> Result<()> {
        self.loan_guard(self.n_past + tokens.len(), tokens.len())?;
        self.index_follow()?;
        // The layers' tables are rewritten from the experts' places.
        self.settle_moves()?;
        self.spare_lend()?;
        self.pool_forgive();
        let cfg = self.model.config.clone();
        if let Some(sp) = self.spec.as_mut() {
            sp.synced = false;
        }
        let start = self.n_past;
        let mb = self.max_batch;
        let chunks: Vec<(usize, usize)> = (0..tokens.len()).step_by(mb)
            .map(|o| (o, (tokens.len() - o).min(mb))).collect();
        // A hyper-connection model hands its streams from layer to layer and
        // each mix computes its own norm: only x is saved, at its width.
        let hc = cfg.hc.is_some();
        let width = cfg.hc.map_or(1, |h| h.count) * cfg.n_embd;
        let row = width * std::mem::size_of::<f32>();
        let n_shards = self.states.len();
        let ple_layer = cfg.ple.as_ref().map(|p| p.layer);
        // Each shard's saved x (and xb) rows, for the shards that need them,
        // and its copies of host-side experts.
        let mut saved: Vec<Option<(DeviceBuffer<f32>, Option<DeviceBuffer<f32>>)>> = Vec::new();
        let mut span: Vec<Option<SpanExperts>> = Vec::new();
        let result = (|| -> Result<()> {
            for si in 0..n_shards {
                let dev = self.states[si].device;
                device::set_device(dev)?;
                let len = tokens.len() * width;
                let saved_bytes = if hc { 1 } else { 2 } * len * std::mem::size_of::<f32>();
                let waits = si == 0 && self.pool_can_wait();
                let (sx, saved_vram) = self.span_setup(si, saved_bytes, chunks.len(), waits, start + tokens.len())?;
                span.push(sx);
                // Runs of layers: the VRAM ones together, each staged one alone.
                let n_local = self.states[si].layers.len();
                let staged = |rt: &Self, j: usize| {
                    let l = rt.states[si].layers[j];
                    !rt.model.layers[l].ram_copies.is_empty() || (span[si].is_some() && rt.host_experts_of(l).is_some())
                        || (waits && rt.model.layers[l].pool.is_some())
                };
                let mut segs: Vec<std::ops::Range<usize>> = Vec::new();
                let mut i = 0;
                while i < n_local {
                    let mut j = i + 1;
                    if !staged(self, i) {
                        while j < n_local && !staged(self, j) {
                            j += 1;
                        }
                    }
                    segs.push(i..j);
                    i = j;
                }
                if segs.is_empty() {
                    segs.push(0..0);
                }
                let last_shard = si + 1 == n_shards;
                saved.push(if segs.len() > 1 || !last_shard {
                    // VRAM first; a full card (layers in RAM fill it on purpose) holds
                    // them in pinned RAM. A failed cudaMalloc leaves its error for the
                    // next launch check to report, so it is cleared here.
                    let alloc = || if !saved_vram { DeviceBuffer::<f32>::in_ram(dev, len) } else {
                        DeviceBuffer::<f32>::new(dev, len).or_else(|_| {
                            // SAFETY: only reads and resets the runtime's last-error slot.
                            unsafe { airun_cuda::ffi::airun_clear_error() };
                            DeviceBuffer::<f32>::in_ram(dev, len)
                        })
                    };
                    Some((alloc()?, if hc { None } else { Some(alloc()?) }))
                } else {
                    None
                });
                // The runs whose layer's host-side experts go into an area, in order.
                let with_experts: Vec<usize> = (0..segs.len()).filter(|&k| span[si].is_some() && segs[k].len() == 1
                    && self.host_experts_of(self.states[si].layers[segs[k].start]).is_some()).collect();
                let mut nth = 0;
                for (k, seg) in segs.iter().enumerate() {
                    let last_seg = k + 1 == segs.len();
                    let area = match span[si].as_mut() {
                        Some(sx) if with_experts.get(nth) == Some(&k) => {
                            let a = nth % sx.areas.len();
                            let layer = self.states[si].layers[seg.start];
                            if sx.areas[a].layer != Some(layer) {
                                self.span_fill(sx, a, si, layer)?;
                            }
                            // The next one's copies, into the other area, while this one runs.
                            if let (true, Some(&k2)) = (sx.areas.len() > 1, with_experts.get(nth + 1)) {
                                let (a2, l2) = ((nth + 1) % sx.areas.len(), self.states[si].layers[segs[k2].start]);
                                self.span_fill(sx, a2, si, l2)?;
                            }
                            self.span_apply(sx, a, si, layer)?;
                            nth += 1;
                            Some((a, layer))
                        }
                        _ => None,
                    };
                    let has_ple = ple_layer.is_some_and(|p| seg.clone().any(|j| self.states[si].layers[j] == p));
                    for &(off, n) in &chunks {
                        let pos0 = start + off;
                        // The attention reads how many keys there are from it.
                        self.n_past = pos0;
                        let ids: Vec<i32> = tokens[off..off + n].iter().map(|&t| t as i32).collect();
                        let pos: Vec<i32> = (0..n).map(|i| (pos0 + i) as i32).collect();
                        if k == 0 && si == 0 {
                            // The PLE rows are filled with the PLE layer's run, below.
                            self.shard_input(0, &ids, &pos, true, false, false, false, &cfg)?;
                        } else {
                            device::set_device(dev)?;
                            crate::cpu::set_pass(n);
                            let st = &self.states[si];
                            st.positions.copy_from_host_at(0, &pos, &st.stream)?;
                            if k == 0 {
                                // As the handoff: the previous shard's residual, whose norm
                                // the first layer computes itself.
                                let (px, _) = saved[si - 1].as_ref().expect("a shard with a successor saves");
                                if px.is_in_ram() || px.device() == dev {
                                    airun_cuda::copy_d2d(st.x.as_mut_ptr(), px.offset_ptr(off * width), n * row, &st.stream)?;
                                } else {
                                    airun_cuda::copy_peer(st.x.as_mut_ptr(), dev, px.offset_ptr(off * width), px.device(),
                                        n * row, &st.stream)?;
                                }
                            } else {
                                let (sx, sxb) = saved[si].as_ref().expect("allocated for several runs");
                                self.pool_catch_up(si, sx, off * width, n * width)?;
                                airun_cuda::copy_d2d(st.x.as_mut_ptr(), sx.offset_ptr(off * width), n * row, &st.stream)?;
                                if let Some(sxb) = sxb {
                                    airun_cuda::copy_d2d(st.xb.as_mut_ptr(), sxb.offset_ptr(off * width), n * row,
                                        &st.stream)?;
                                }
                            }
                        }
                        if has_ple {
                            // The previous batch's upload must have read the pinned rows.
                            if let Some(ps) = self.states[si].hc.as_ref().and_then(|h| h.ple.as_ref()) {
                                ps.uploaded.synchronize()?;
                            }
                            self.ple_fill_after(&tokens[..off], &ids)?;
                            self.ple_upload(si, n, true)?;
                        }
                        // The pool's part of the layer is added to the saved rows
                        // while the next batches run.
                        self.put_off = waits && seg.len() == 1 && saved[si].as_ref().is_some_and(|(sx, _)| !sx.is_in_ram())
                            && self.model.layers[self.states[si].layers[seg.start]].pool.is_some();
                        let ran = self.shard_layers(si, seg.clone(), n, &cfg);
                        let put_off = std::mem::take(&mut self.put_off);
                        ran?;
                        if last_seg && last_shard {
                            self.shard_output(n, &cfg)?;
                            // As after a step: the MTP head's attention counts its keys
                            // from it, and its kernels split by that count.
                            self.n_past = pos0 + n;
                            after(self, &tokens[off..off + n], pos0)?;
                        } else {
                            let st = &self.states[si];
                            let (sx, sxb) = saved[si].as_ref().expect("allocated when not the end");
                            airun_cuda::copy_d2d(sx.offset_ptr(off * width), st.x.as_ptr(), n * row, &st.stream)?;
                            if put_off {
                                self.pool_put_off(si, sx, off * width)?;
                            }
                            if let Some(sxb) = sxb {
                                airun_cuda::copy_d2d(sxb.offset_ptr(off * width), st.xb.as_ptr(), n * row, &st.stream)?;
                            }
                        }
                    }
                    if let (Some(sx), Some((a, layer))) = (span[si].as_mut(), area) {
                        device::set_device(dev)?;
                        self.span_release(sx, a, si, layer)?;
                    }
                }
                // The next shard reads the rows saved on this one's stream.
                device::set_device(dev)?;
                if let Some((sx, _)) = &saved[si] {
                    self.pool_catch_up(si, sx, 0, len)?;
                }
                self.states[si].stream.synchronize()?;
            }
            Ok(())
        })();
        // The saved rows and expert areas are freed below; nothing may still
        // read them, and no table may still point into an area.
        if result.is_err() {
            for (si, sx) in span.iter_mut().enumerate() {
                if let Some(sx) = sx {
                    let _ = device::set_device(self.states[si].device);
                    for a in 0..sx.areas.len() {
                        if let Some(layer) = sx.areas[a].applied {
                            let _ = self.span_release(sx, a, si, layer);
                        }
                    }
                }
            }
        }
        for (si, st) in self.states.iter().enumerate() {
            device::set_device(st.device)?;
            st.stream.synchronize()?;
            if let Some(Some(sx)) = span.get(si) {
                sx.copy.synchronize()?;
            }
        }
        drop(span);
        drop(saved);
        self.spare_back()?;
        self.n_past = start + tokens.len();
        result?;
        self.history.extend_from_slice(tokens);
        self.prompt_pass = true;
        self.rebalance_experts()
    }

    /// Layer `layer`'s expert tensors and how many of its experts live in
    /// host memory, if any do.
    fn host_experts_of(&self, layer: usize) -> Option<([&GpuTensor; 3], usize)> {
        let FfnWeights::Moe { gate_exps, up_exps, down_exps, .. } = &self.model.layers[layer].ffn else { return None };
        let (Some(gm), true) = (&gate_exps.mapped, up_exps.mapped.is_some() && down_exps.mapped.is_some()) else {
            return None;
        };
        let n = gm.place.borrow().iter().filter(|p| crate::model::in_host(p)).count();
        (n > 0).then_some(([gate_exps, up_exps, down_exps], n))
    }

    /// For shard `si`: the most experts one of its layers keeps in host
    /// memory and, per gate, up and down, the widest such expert (256-byte
    /// aligned). None without host-side experts, or with AIRUN_NO_SPAN_EXPERTS=1.
    fn span_need(&self, si: usize) -> Option<(usize, [usize; 3])> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| std::env::var("AIRUN_NO_SPAN_EXPERTS").is_ok_and(|v| v.trim() != "0")) {
            return None;
        }
        let (mut most, mut sub) = (0usize, [0usize; 3]);
        for &l in &self.states[si].layers {
            if let Some((tensors, n)) = self.host_experts_of(l) {
                most = most.max(n);
                for (ti, t) in tensors.iter().enumerate() {
                    sub[ti] = sub[ti].max(t.expert_stride.next_multiple_of(256));
                }
            }
        }
        (most > 0).then_some((most, sub))
    }

    /// The VRAM shard `si` has for a layer-by-layer pass over the tokens before
    /// `upto`: what is free less what a pass and a snapshot may still allocate,
    /// and the KV cache's rows past them.
    fn span_room(&self, si: usize, upto: usize) -> SpanRoom {
        let (most, sub) = self.span_need(si).unwrap_or_default();
        let free = airun_cuda::device::mem_info(self.states[si].device).map_or(0, |(f, _)| f as usize)
            + self.spare_bytes(si);
        let keep = if self.snap_dev.is_some() || self.snap_dev_off { 64 << 20 } else { 256 << 20 };
        SpanRoom { most, sub, free: free.saturating_sub(keep), kv: self.kv_unused(si, upto) }
    }

    /// Whether `take` tokens, up to position `upto`, are worth a layer-by-layer
    /// pass for host-side experts alone: some shard has the VRAM for areas that
    /// pay (see span_plan.rs), or the home of an expert pool for the rows its
    /// answers are added to later. With two areas the copies hide behind the
    /// kernels and one and a half batches are enough (Qwen4 Flash-Next, batches
    /// of 1024: below that level or slower, from there ~3-12% faster); a single
    /// one is on the path and takes three.
    fn span_pays(&self, take: usize, upto: usize) -> bool {
        let mb = self.max_batch;
        let batches = take.div_ceil(mb);
        if batches >= 2 && self.batches_in_vram(batches, upto) == Some(batches) {
            return true;
        }
        let mut pays = false;
        for si in 0..self.states.len() {
            let room = self.span_room(si, upto);
            let (one, two) = room.areas(0);
            let least = match crate::span_plan::fits(room.most, one, two) {
                (_, true) => (mb * 3).div_ceil(2),
                (true, false) => 3 * mb,
                _ => continue,
            };
            if take < least {
                return false;
            }
            pays |= crate::span_plan::choose(room.most, one, two, batches, &self.span_costs(si, &room.sub)).is_some();
        }
        pays
    }

    /// Notes how long a batch of a prompt that ran batch by batch took, per
    /// layer with host-side experts: `tokens` since `start`, nothing if they
    /// were fewer than a batch. The lowest so far stands, less the PLE reads
    /// (`ple_read` was `read0` at `start`): a span waits on those too, and
    /// one prompt over a cold table would have every later one copy its
    /// experts across a link too slow for them.
    pub(crate) fn note_plain_prefill(&self, tokens: usize, start: std::time::Instant, read0: std::time::Duration) {
        let layers = self.states.iter().flat_map(|st| &st.layers).filter(|&&l| self.host_experts_of(l).is_some()).count();
        if tokens >= self.max_batch && layers > 0 {
            let took = start.elapsed().saturating_sub(self.ple_read.get().saturating_sub(read0)).as_nanos() as f64;
            let ns = took * self.max_batch as f64 / tokens as f64 / layers as f64;
            self.plain_batch_ns.set(Some(self.plain_batch_ns.get().map_or(ns, |low| low.min(ns))));
        }
    }

    /// What the experts an area leaves out cost a batch of shard `si`'s layer
    /// with the most host-side experts.
    fn span_costs(&self, si: usize, sub: &[usize; 3]) -> crate::span_plan::SpanCosts {
        let st = &self.states[si];
        let (ne, k) = self.model.config.moe.as_ref().map_or((1, 1), |m| (m.n_experts, m.n_experts_used));
        let layer = st.layers.iter().copied().filter_map(|l| self.host_experts_of(l).map(|(_, n)| (n, l))).max();
        let mut shares = Vec::new();
        if let Some((_, l)) = layer {
            let all = self.span_shares(l).unwrap_or_else(|| vec![1.0 / ne as f32; ne]);
            if let Some(gm) = self.host_experts_of(l).and_then(|(t, _)| t[0].mapped.as_ref()) {
                shares = gm.host_experts().iter().map(|&(e, _)| all[e]).collect();
            }
        }
        shares.sort_by(|a, b| b.total_cmp(a));
        // An unmeasured link counts as a full PCIe 4.0 x16 one.
        let gbps = crate::loader::h2d_gbps(st.device).filter(|&g| g > 0.0).unwrap_or(25.0);
        crate::span_plan::SpanCosts {
            shares,
            pairs: (self.max_batch * k) as f64,
            cpu: layer.and_then(|(_, l)| st.moe.as_ref()?.cpu.as_ref()?.prompt_costs(l, self.max_batch)),
            link: sub.iter().sum::<usize>() as f64 / gbps,
            plain: self.plain_batch_ns.get(),
        }
    }

    /// Layer `layer`'s routing shares by the profile, which prompts feed too;
    /// the rebalance's scores only follow the decode.
    fn span_shares(&self, layer: usize) -> Option<Vec<f32>> {
        self.model.expert_profile.as_ref()?.borrow().shares(layer)
    }

    /// The expert areas of shard `si` for a layer-by-layer pass of `batches`,
    /// up to position `upto`, that saves `saved_bytes` of rows there, and
    /// whether those rows go in VRAM: they do when two areas still fit beside
    /// them, or in what the areas leave, or before any area when the pass
    /// `waits` for a pool's answers on them. How many areas and of what size:
    /// span_plan.rs.
    fn span_setup(&mut self, si: usize, saved_bytes: usize, batches: usize, waits: bool, upto: usize)
        -> Result<(Option<SpanExperts>, bool)> {
        let dev = self.states[si].device;
        let room = self.span_room(si, upto);
        let fits_saved = room.free >= saved_bytes;
        if room.most == 0 {
            return Ok((None, fits_saved));
        }
        let first = waits && fits_saved;
        let (one, mut two) = room.areas(if first { saved_bytes } else { 0 });
        let beside = room.areas(saved_bytes).1;
        if fits_saved && crate::span_plan::fits(room.most, 0, beside).1 {
            two = beside;
        }
        let Some((cap, wanted)) = crate::span_plan::choose(room.most, one, two, batches, &self.span_costs(si, &room.sub))
        else {
            return Ok((None, fits_saved));
        };
        // The KV cache's rows first, whose loans end here.
        let per: usize = room.sub.iter().sum();
        let mut slots = Vec::with_capacity(wanted * cap);
        if !room.kv.is_empty() {
            self.loan_guard(self.ctx, 0)?;
        }
        for &(at, bytes) in &room.kv {
            room.cut(at, bytes / per, wanted * cap, &mut slots);
        }
        let own = wanted * cap - slots.len();
        let saved_vram = room.free >= own * per + saved_bytes;
        device::set_device(dev)?;
        let own = if own == 0 { None } else {
            match DeviceBuffer::<u8>::new(dev, own * per + 256) {
                Ok(buf) => {
                    room.cut((buf.as_ptr() as u64).next_multiple_of(256), own, wanted * cap, &mut slots);
                    Some(buf)
                }
                Err(_) => {
                    // SAFETY: only reads and resets the runtime's last-error slot.
                    unsafe { airun_cuda::ffi::airun_clear_error() };
                    None
                }
            }
        };
        let cap = slots.len() / wanted;
        if cap * 4 < room.most {
            return Ok((None, fits_saved));
        }
        let areas = slots.chunks_exact(cap).map(|s| Ok(SpanArea { slots: s.to_vec(), ready: airun_cuda::Event::new()?,
            free: airun_cuda::Event::new()?, layer: None, applied: None, over: Default::default() }))
            .collect::<Result<Vec<_>>>()?;
        Ok((Some(SpanExperts { copy: Stream::new(dev)?, areas, _own: own }), saved_vram))
    }

    /// Queues the copies of layer `layer`'s host-side experts (the most routed
    /// ones, if the area holds fewer) into area `a` of shard `si`, on the copy
    /// stream once the area's last reader is done.
    fn span_fill(&self, sx: &mut SpanExperts, a: usize, si: usize, layer: usize) -> Result<()> {
        let Some((tensors, n_host)) = self.host_experts_of(layer) else { return Ok(()) };
        let gm = tensors[0].mapped.as_ref().expect("host_experts_of checked it");
        let ne = gm.place.borrow().len();
        let area = &mut sx.areas[a];
        let cap = area.slots.len();
        let mut chosen = vec![n_host <= cap; ne];
        if n_host > cap {
            let st = &self.states[si];
            let local = st.layers.iter().position(|&l| l == layer).unwrap_or(0);
            let shares = self.span_shares(layer).or_else(|| st.moe.as_ref()?.moves.as_ref()
                .map(|mv| mv.borrow().layer_scores(local, ne).to_vec())).unwrap_or_else(|| vec![0.0; ne]);
            let score = |e: usize| shares[e];
            let mut host = gm.host_experts();
            host.sort_by(|x, y| score(y.0).total_cmp(&score(x.0)));
            for &(e, _) in host.iter().take(cap) {
                chosen[e] = true;
            }
        }
        sx.copy.wait_for(&area.free)?;
        for (ti, t) in tensors.iter().enumerate() {
            let tm = t.mapped.as_ref().expect("host_experts_of checked it");
            let stride = t.expert_stride;
            let list: Vec<(usize, usize)> = tm.host_experts().into_iter().filter(|&(e, _)| chosen[e]).take(cap).collect();
            let to = |i: usize| area.slots[i][ti];
            // Experts next to each other in both places go in one copy.
            let mut i = 0;
            while i < list.len() {
                let mut r = i + 1;
                while r < list.len() && list[r].1 == list[r - 1].1 + 1 && to(r) == to(r - 1) + stride as u64 {
                    r += 1;
                }
                airun_cuda::copy_h2d(to(i) as *mut std::ffi::c_void, tm.host_copy(list[i].1, stride), (r - i) * stride,
                    &sx.copy)?;
                i = r;
            }
            area.over[ti] = list.iter().enumerate().map(|(i, &(e, _))| (e, area.slots[i][ti])).collect();
        }
        area.ready.record(&sx.copy)?;
        area.layer = Some(layer);
        Ok(())
    }

    /// Points layer `layer`'s expert tables at area `a`, in shard `si`'s
    /// stream order once the area's copies have landed.
    fn span_apply(&self, sx: &mut SpanExperts, a: usize, si: usize, layer: usize) -> Result<()> {
        let Some((tensors, _)) = self.host_experts_of(layer) else { return Ok(()) };
        let stream = &self.states[si].stream;
        let area = &mut sx.areas[a];
        stream.wait_for(&area.ready)?;
        for (ti, t) in tensors.iter().enumerate() {
            let tm = t.mapped.as_ref().expect("host_experts_of checked it");
            tm.publish_over(&t.data, t.expert_stride, &area.over[ti], stream)?;
        }
        area.applied = Some(layer);
        Ok(())
    }

    /// Puts layer `layer`'s expert tables back after its run and frees area
    /// `a` for the copies of a later layer.
    fn span_release(&self, sx: &mut SpanExperts, a: usize, si: usize, layer: usize) -> Result<()> {
        let stream = &self.states[si].stream;
        if let Some((tensors, _)) = self.host_experts_of(layer) {
            for t in tensors {
                let tm = t.mapped.as_ref().expect("host_experts_of checked it");
                tm.publish_over(&t.data, t.expert_stride, &[], stream)?;
            }
        }
        let area = &mut sx.areas[a];
        area.free.record(stream)?;
        area.applied = None;
        area.layer = None;
        Ok(())
    }

    /// One decode step through a captured graph.
    ///
    /// The first step records the whole forward pass -- kernel launches and
    /// the two host-to-device copies -- into a graph; later steps overwrite
    /// the pinned staging values and replay it. The capture stores pointers,
    /// which is why the token and position live in pinned buffers owned by
    /// the runtime: their addresses must outlive every replay.
    fn forward_decode_graphed(&mut self, token: u32) -> Result<()> {
        let mut dg = match self.decode_graph.take() {
            Some(dg) => dg,
            None => DecodeGraph {
                graphs: (0..self.states.len()).map(|_| Vec::new()).collect(),
                token: airun_cuda::PinnedBuffer::new(1)?,
                position: airun_cuda::PinnedBuffer::new(1)?,
            },
        };
        // The previous replay copies its token and position out of these
        // pinned slots when it runs, not when it is launched. Decode reads
        // each step's result before the next, but a batch-1 prefill queues
        // step after step: overwriting the slots first fed every queued
        // replay the latest token and position, and the prompt came out
        // garbled (`-b 1` answered "The capital of France is" with "a 2013
        // American comedy"). Wait for the previous replay to have run.
        if dg.graphs.iter().any(|g| !g.is_empty()) {
            for st in &self.states {
                device::set_device(st.device)?;
                st.stream.synchronize()?;
            }
        }
        dg.token.as_mut_slice()[0] = token as i32;
        dg.position.as_mut_slice()[0] = self.n_past as i32;

        let timing = host_timing().then(|| (std::time::Instant::now(), std::cell::Cell::new(0.0f64)));
        let mut result = self.pool_start(1, false, false);
        'shards: for si in 0..self.states.len() {
            if result.is_err() { break; }
            if si > 0 {
                result = self.handoff(si, 1);
                if result.is_err() { break; }
            }
            device::set_device(self.states[si].device)?;
            let built = !dg.graphs[si].is_empty();
            for (pi, piece) in self.decode_pieces(si).iter().enumerate() {
                if !built {
                    // SAFETY of the capture: everything queue_piece touches
                    // lives in `self` or in `dg`, both of which outlive the graph.
                    airun_cuda::Graph::begin_capture(&self.states[si].stream)?;
                    let queued = self.queue_piece(si, piece, dg.token.as_slice(), dg.position.as_slice());
                    let ended = airun_cuda::Graph::end_capture(&self.states[si].stream);
                    match queued.and_then(|_| Ok(ended?)) {
                        Ok(g) => dg.graphs[si].push(g),
                        Err(e) => {
                            dg.graphs[si].clear();
                            result = Err(e);
                            break 'shards;
                        }
                    }
                } else if piece.ple {
                    // The PLE rows are hashed and read on the host -- mostly
                    // random SSD reads -- while the pieces before this one run;
                    // the graph only copies them from the pinned staging.
                    let t = std::time::Instant::now();
                    result = self.ple_fill(dg.token.as_slice());
                    if let Some((_, ple)) = &timing { ple.set(t.elapsed().as_secs_f64() * 1000.0); }
                    if result.is_err() { break 'shards; }
                }
                if si == 0 && self.pool_rest_at(piece) {
                    result = self.pool_start(1, true, false);
                    if result.is_err() { break 'shards; }
                }
                result = dg.graphs[si][pi].launch(&self.states[si].stream).map_err(Into::into);
                if result.is_err() { break 'shards; }
            }
        }
        if let Some((t, ple)) = timing {
            eprintln!("host: decode step queued in {:.2} ms ({:.2} of them reading PLE rows), {} graphs",
                t.elapsed().as_secs_f64() * 1000.0, ple.get(), dg.graphs.iter().map(Vec::len).sum::<usize>());
        }
        self.decode_graph = Some(dg);
        result?;
        self.n_past += 1;
        self.history.push(token);
        Ok(())
    }

    /// How shard `si`'s decode step splits into graphs: a first piece up to
    /// the PLE layer (so the host reads the PLE rows while it runs), the PLE
    /// layer alone, then [`graph_piece_layers`] layers at a time.
    fn decode_pieces(&self, si: usize) -> Vec<DecodePiece> {
        let layers = &self.states[si].layers;
        let n = layers.len();
        let ple_at = self.model.config.ple.as_ref().and_then(|p| layers.iter().position(|&l| l == p.layer));
        let chunk = graph_piece_layers();
        let mut cuts = vec![0usize];
        if chunk > 0 {
            if let Some(p) = ple_at {
                if p > 0 {
                    cuts.push(p);
                }
                // The PLE layer alone: the GPU waits on its launch once the
                // rows are read, and one layer launches in a fraction of the
                // time eight do; the next piece is queued while it runs.
                if p + 1 < n {
                    cuts.push(p + 1);
                }
            }
            while cuts[cuts.len() - 1] + chunk < n {
                let at = cuts[cuts.len() - 1] + chunk;
                cuts.push(at);
            }
        }
        cuts.push(n);
        let last_shard = si + 1 == self.states.len();
        cuts.windows(2).map(|w| DecodePiece {
            layers: w[0]..w[1],
            input: w[0] == 0,
            ple: ple_at.is_some_and(|p| w[0] <= p && p < w[1]),
            output: last_shard && w[1] == n,
        }).collect()
    }

    /// Whether the second part of the pool's pass ([`Self::pool_start`]) goes
    /// out ahead of this piece of the first shard: the PLE layer's, or the
    /// first where there is none.
    fn pool_rest_at(&self, piece: &DecodePiece) -> bool {
        piece.ple || (piece.input && self.model.config.ple.is_none())
    }

    /// Queues one decode piece of shard `si` (see [`Self::decode_pieces`]):
    /// [`Self::queue_shard`]'s work for its layers.
    fn queue_piece(&mut self, si: usize, piece: &DecodePiece, token_ids: &[i32], positions: &[i32]) -> Result<()> {
        let cfg = self.model.config.clone();
        if piece.input {
            self.shard_input(si, token_ids, positions, true, false, false, false, &cfg)?;
        }
        if piece.ple {
            self.shard_ple(si, token_ids, true, false)?;
        }
        self.shard_layers(si, piece.layers.clone(), token_ids.len(), &cfg)?;
        if piece.output {
            self.shard_output(token_ids.len(), &cfg)?;
        }
        Ok(())
    }

    /// Queues the whole forward pass for `token_ids` at `positions` on the
    /// device streams, through the logits projection. Nothing synchronizes;
    /// the caller reads the logits back. Factored out of [`Self::forward`] so
    /// the decode path can record exactly this work into a CUDA graph.
    fn queue_forward(&mut self, token_ids: &[i32], positions: &[i32]) -> Result<()> {
        self.queue_forward_with(token_ids, positions, true)
    }

    /// [`Self::queue_forward`]; with `upload` false the tokens and positions are
    /// already in the device buffers, and the slices only give their count.
    fn queue_forward_with(&mut self, token_ids: &[i32], positions: &[i32], upload: bool) -> Result<()> {
        // Callers guard before any capture; this catches the rest.
        if upload {
            let upto = positions.iter().max().map_or(0, |&p| p.max(0) as usize + 1);
            self.loan_guard(upto, positions.len())?;
        }
        // The previous batch's PLE upload may still be queued behind a shard
        // that runs asynchronously (see handoff); its staging is refilled
        // below. (The decode graph path synchronizes every stream instead.)
        for st in &self.states {
            if let Some(ps) = st.hc.as_ref().and_then(|h| h.ple.as_ref()) {
                ps.uploaded.synchronize()?;
            }
        }
        // The pool waits only so long for a layer's rows, and reading the PLE
        // rows takes as long as the disk does: first, if it takes part.
        if upload && self.pool.is_some() && token_ids.len() < GROUPED_MIN {
            self.ple_fill(token_ids)?;
        }
        let verify = self.defer && self.mixed.is_none();
        self.pool_start(token_ids.len(), false, verify)?;
        self.pool_start(token_ids.len(), true, verify)?;
        for si in 0..self.states.len() {
            let t = host_timing().then(std::time::Instant::now);
            if si > 0 {
                self.handoff(si, token_ids.len())?;
                if let Some(t) = t {
                    eprintln!("host:   handoff to shard {si} in {:.2} ms", t.elapsed().as_secs_f64() * 1000.0);
                }
            }
            let t = host_timing().then(std::time::Instant::now);
            self.queue_shard(si, token_ids, positions, upload, true, true)?;
            if let Some(t) = t {
                eprintln!("host:   shard {si} queued in {:.2} ms", t.elapsed().as_secs_f64() * 1000.0);
            }
        }
        Ok(())
    }

    /// Whether a prompt chunk can go through [`Self::queue_forward_graphed`]:
    /// a split over GPUs, graphs on, and no shard streams experts from the
    /// file (that path waits on the router's picks from the host); the CPU
    /// expert requests of a prompt batch are decided and posted on the GPU,
    /// so they capture. On one
    /// GPU nothing overlaps, and capturing each chunk only costs (8B Q4_K,
    /// 10k tokens: 2.05 s against 2.01 s). A 27B split 8 + 56 layers over
    /// two GPUs comes out even; Qwen4-35B-A3B over three, +45-60%.
    fn prefill_graphable(&self) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var("AIRUN_NO_PREFILL_GRAPH").is_ok_and(|v| v.trim() != "0"));
        self.states.len() > 1 && !off && !self.prefill_graph_off && !graphs_disabled() && !self.defer && self.mixed.is_none()
            && self.pool.is_none()
            && !self.states.iter().any(|s| s.moe.as_ref().is_some_and(|m| m.upload.is_some()))
            && !self.model.layers.iter().any(|l| !l.ram_copies.is_empty())
    }

    /// [`Self::queue_forward`] for a prompt chunk, each shard's part captured
    /// into a CUDA graph and launched as one operation.
    ///
    /// Launched kernel by kernel, a 2048-token chunk is more operations than a
    /// stream holds pending (about 1020): ~1300 on the 19 layers one GPU had
    /// of Qwen4-35B-A3B. The host then blocked on that GPU's queue until it
    /// had nearly run its part, so the first GPU got the next chunk only once
    /// the others were done, and the GPUs took turns where the handoff lets
    /// them pipeline (three GPUs: each busy 17-50% of a prefill). The tokens,
    /// positions and PLE rows are queued ahead of the graph, from the host.
    /// A chunk whose capture fails is launched kernel by kernel.
    /// `pre`: the embedding and PLE rows of these tokens are already in the
    /// first GPU's EarlyInputs ([`Self::prefetch_inputs`]).
    fn queue_forward_graphed(&mut self, token_ids: &[i32], positions: &[i32], pre: (bool, bool)) -> Result<()> {
        let upto = positions.iter().max().map_or(0, |&p| p.max(0) as usize + 1);
        self.loan_guard(upto, positions.len())?;
        let next = self.next_chunk.take();
        // As in queue_forward_with: the previous batch's PLE upload must have
        // read the pinned rows refilled below (prefetched rows are not).
        for st in self.states.iter().filter(|_| !pre.1) {
            if let Some(ps) = st.hc.as_ref().and_then(|h| h.ple.as_ref()) {
                ps.uploaded.synchronize()?;
            }
        }
        let cfg = self.model.config.clone();
        let n = token_ids.len();
        if self.prefill_graphs.len() != self.states.len() {
            self.prefill_graphs = (0..self.states.len()).map(|_| Default::default()).collect();
        }
        for si in 0..self.states.len() {
            let t = host_timing().then(std::time::Instant::now);
            if si > 0 {
                self.handoff(si, n)?;
            }
            device::set_device(self.states[si].device)?;
            {
                let st = &self.states[si];
                if si == 0 {
                    st.tokens.copy_from_host_at(0, token_ids, &st.stream)?;
                }
                st.positions.copy_from_host_at(0, positions, &st.stream)?;
            }
            let up0 = if si == 0 { self.pipe_mark(self.states[0].device, &self.states[0].stream)? } else { None };
            if si == 0 {
                self.take_inputs(token_ids.len(), pre)?;
                if !pre.0 {
                    self.embed_stage(token_ids)?;
                }
            }
            if !(si == 0 && pre.1) {
                self.shard_ple(si, token_ids, true, true)?;
            }
            if si == 0 {
                let up1 = self.pipe_mark(self.states[0].device, &self.states[0].stream)?;
                self.pipe_span("upload", self.states[0].device, up0, up1);
            }
            let last = si + 1 == self.states.len();
            let mut graphed = !self.prefill_graph_off;
            if graphed {
                // SAFETY of the capture: everything the shard's work touches
                // lives in `self`, which outlives the graph.
                airun_cuda::Graph::begin_capture_once(&self.states[si].stream)?;
                let mut queued = self.shard_input(si, token_ids, positions, false, false, false, false, &cfg);
                if queued.is_ok() {
                    queued = self.shard_layers(si, 0..self.states[si].layers.len(), n, &cfg);
                }
                if queued.is_ok() && last {
                    queued = self.shard_output(n, &cfg);
                }
                // The newest graph of the shard takes this chunk's work when
                // it has the same shape, so a chunk usually has nothing to
                // instantiate or upload (see airun_capture_end_update).
                let ended = match self.prefill_graphs[si].back().filter(|_| graph_update_on()) {
                    Some((prev, _)) => airun_cuda::Graph::end_capture_into(&self.states[si].stream, prev),
                    None => airun_cuda::Graph::end_capture(&self.states[si].stream).map(Some),
                };
                match queued.and_then(|_| Ok(ended?)) {
                    Ok(fresh) => {
                        let st = &self.states[si];
                        if let (Some(g), Some(h)) = (fresh.as_ref(), st.hand.as_ref()) {
                            let u0 = self.pipe_mark(st.device, &h.graph_up)?;
                            g.upload(&h.graph_up)?;
                            let u1 = self.pipe_mark(st.device, &h.graph_up)?;
                            self.pipe_span("gup", st.device, u0, u1);
                        }
                        if let Some(g) = fresh {
                            self.prefill_graphs[si].push_back((g, airun_cuda::Event::new()?));
                        }
                        let (g, ran) = self.prefill_graphs[si].back().expect("pushed above or updated");
                        let a = self.pipe_mark(st.device, &st.stream)?;
                        g.launch(&st.stream)?;
                        let b = self.pipe_mark(st.device, &st.stream)?;
                        self.pipe_span("graph", st.device, a, b);
                        ran.record(&st.stream)?;
                        // A graph is destroyed once it has run; the host is
                        // rarely more than a chunk ahead of a GPU.
                        let kept = &mut self.prefill_graphs[si];
                        while kept.len() > 3 {
                            let (g, ran) = kept.pop_front().expect("longer than 3");
                            ran.synchronize()?;
                            drop(g);
                        }
                    }
                    Err(e) => {
                        // SAFETY: only reads and resets the runtime's last-error slot.
                        unsafe { airun_cuda::ffi::airun_clear_error() };
                        // Kernels grow their scratch the first time a batch needs
                        // more, which a capture cannot (delta_chunk refuses): this
                        // chunk runs uncaptured and grows it, the next captures.
                        self.prefill_graph_fails += 1;
                        if self.prefill_graph_fails >= PREFILL_GRAPH_TRIES {
                            eprintln!("note: prompt chunks failed to capture into CUDA graphs {} times (last: {e}); \
                                       they are queued kernel by kernel from now on, which overlaps the GPUs less \
                                       (AIRUN_NO_PREFILL_GRAPH=1 skips the attempts)", self.prefill_graph_fails);
                            self.prefill_graph_off = true;
                        }
                        graphed = false;
                    }
                }
            }
            if !graphed {
                self.shard_input(si, token_ids, positions, false, false, false, false, &cfg)?;
                self.shard_layers(si, 0..self.states[si].layers.len(), n, &cfg)?;
                if last {
                    self.shard_output(n, &cfg)?;
                }
            }
            if si == 0 {
                // Before this chunk's copy out is queued (handoff of shard 1).
                let fetched = match next.as_deref() {
                    Some(nx) if self.states.len() > 1 => self.prefetch_inputs(token_ids, nx)?,
                    _ => false,
                };
                self.dma_out.set(fetched);
            }
            if let Some(t) = t {
                eprintln!("host:   shard {si} queued in {:.2} ms (graph: {graphed})", t.elapsed().as_secs_f64() * 1000.0);
            }
        }
        Ok(())
    }

    /// Queues the next prompt chunk's embedding and PLE rows into the first
    /// GPU's EarlyInputs while it runs this chunk, ahead of this chunk's copy
    /// out: a GPU's copy engine takes copies in the order they were queued,
    /// and queued behind that copy (~83 ms over a PCIe x1 link) they held the
    /// next chunk back. Returns whether anything was staged; the next step
    /// takes the rows with [`Self::take_inputs`] when its tokens are `next`.
    fn prefetch_inputs(&mut self, this: &[i32], next: &[i32]) -> Result<bool> {
        let n = next.len();
        if n < HANDOFF_STAGE_MIN || n > self.max_batch || self.embeds_ready {
            return Ok(false);
        }
        let st = &self.states[0];
        let Some(e) = st.hand.as_ref().and_then(|h| h.early.as_ref()) else { return Ok(false) };
        let mut embed = false;
        if let (Some(es), Some(table), Some((buf, free))) = (&st.embed_stage, &self.model.token_embd_host, e.embed.as_ref()) {
            let (rb, rows) = (self.model.token_embd.row_bytes, self.model.token_embd.rows);
            // This chunk's rows have left the pinned buffer.
            es.uploaded.synchronize()?;
            {
                let mut host = es.host.borrow_mut();
                let (dst, src) = (host.as_mut_slice(), table.as_slice());
                for (i, &t) in next.iter().enumerate() {
                    // As the kernel: an id past the table reads row 0.
                    let t = if t < 0 || t as usize >= rows { 0 } else { t as usize };
                    dst[i * rb..(i + 1) * rb].copy_from_slice(&src[t * rb..(t + 1) * rb]);
                }
            }
            device::set_device(st.device)?;
            e.stream.wait_for(free)?;
            buf.copy_from_host_at(0, &es.host.borrow().as_slice()[..n * rb], &e.stream)?;
            es.uploaded.record(&e.stream)?;
            embed = true;
        }
        let mut ple = false;
        if let Some(pc) = self.model.config.ple.as_ref().filter(|p| st.layers.contains(&p.layer)) {
            if let (Some(ps), Some((buf, free))) = (st.hc.as_ref().and_then(|h| h.ple.as_ref()), e.ple.as_ref()) {
                ps.uploaded.synchronize()?;
                // The history does not have this chunk yet.
                let before: Vec<u32> = this.iter().map(|&t| t as u32).collect();
                self.ple_fill_after(&before, next)?;
                device::set_device(st.device)?;
                let floats = n * pc.n_heads() * pc.head_dim;
                e.stream.wait_for(free)?;
                buf.copy_from_host_at(0, &ps.emb_host.borrow().as_slice()[..floats], &e.stream)?;
                ps.uploaded.record(&e.stream)?;
                ple = true;
            }
        }
        if embed || ple {
            self.prefetched = Some((next.to_vec(), embed, ple, self.n_past + this.len()));
        }
        Ok(embed || ple)
    }

    /// The first GPU's stream takes the `n` rows [`Self::prefetch_inputs`]
    /// staged (embedding with `pre.0`, PLE with `pre.1`) into the buffers the
    /// chunk's work reads, as embed_stage and ple_upload do with theirs.
    fn take_inputs(&self, n: usize, pre: (bool, bool)) -> Result<()> {
        let st = &self.states[0];
        let Some(e) = st.hand.as_ref().and_then(|h| h.early.as_ref()) else { return Ok(()) };
        device::set_device(st.device)?;
        if let (true, Some(es), Some((buf, free))) = (pre.0, &st.embed_stage, e.embed.as_ref()) {
            st.stream.wait_for(&es.uploaded)?;
            airun_cuda::copy_d2d(es.dev.as_mut_ptr(), buf.as_ptr(), n * self.model.token_embd.row_bytes, &st.stream)?;
            free.record(&st.stream)?;
            es.staged.set(n);
        }
        if let (true, Some(pc), Some(ps), Some((buf, free))) =
            (pre.1, &self.model.config.ple, st.hc.as_ref().and_then(|h| h.ple.as_ref()), e.ple.as_ref()) {
            st.stream.wait_for(&ps.uploaded)?;
            let bytes = n * pc.n_heads() * pc.head_dim * std::mem::size_of::<f32>();
            airun_cuda::copy_d2d(ps.emb.as_mut_ptr(), buf.as_ptr(), bytes, &st.stream)?;
            free.record(&st.stream)?;
        }
        Ok(())
    }

    /// Hands the first `n` rows of the residual from shard `si - 1` to shard
    /// `si`, after the earlier shard's work, without blocking the host.
    ///
    /// The receiving stream waits on an event for the sender's rows, and the
    /// sender's stream waits for the copy before it can overwrite them with
    /// the next batch. So a prefill pipelines: the first GPU runs chunk c+1
    /// while the second runs chunk c. The handoff used to synchronize the
    /// sender from the host, which ran the GPUs strictly in turn: split over
    /// a 5070 Ti and a 5060 Ti (half the SMs), a 4k prompt fell from 3653 to
    /// 2501 tok/s where llama.cpp's pipelined split kept 3514.
    /// An AIRUN_PIPE_TRACE event on `stream` of `dev`, when tracing.
    fn pipe_mark(&self, dev: i32, stream: &Stream) -> Result<Option<airun_cuda::Event>> {
        if !pipe_trace_on() {
            return Ok(None);
        }
        device::set_device(dev)?;
        let mut pt = self.pipe.borrow_mut();
        if pt.origin.is_empty() {
            for st in &self.states {
                if let Some(h) = st.hand.as_ref() {
                    device::set_device(st.device)?;
                    let e = airun_cuda::Event::new()?;
                    e.record(&h.graph_up)?;
                    pt.origin.push((st.device, e));
                }
            }
            device::set_device(dev)?;
        }
        let e = airun_cuda::Event::new()?;
        e.record(stream)?;
        Ok(Some(e))
    }

    /// Keeps a traced span of the current chunk (see [`Self::pipe_mark`]).
    fn pipe_span(&self, what: &'static str, dev: i32, a: Option<airun_cuda::Event>, b: Option<airun_cuda::Event>) {
        if let (Some(a), Some(b)) = (a, b) {
            let mut pt = self.pipe.borrow_mut();
            let c = pt.chunk;
            pt.marks.push((c, what, dev, a, b));
        }
    }

    /// Prints and clears the trace once its spans have run.
    fn pipe_flush(&self) -> Result<()> {
        let mut pt = self.pipe.borrow_mut();
        if pt.marks.is_empty() {
            return Ok(());
        }
        let mut rows = Vec::new();
        for (c, what, dev, a, b) in &pt.marks {
            b.synchronize()?;
            let Some((_, o)) = pt.origin.iter().find(|(d, _)| d == dev) else { continue };
            let at = airun_cuda::Event::elapsed_ms(o, a)?;
            let len = airun_cuda::Event::elapsed_ms(a, b)?;
            rows.push((at, *c, *what, *dev, len));
        }
        rows.sort_by(|x, y| x.0.total_cmp(&y.0));
        eprintln!("pipe trace (ms from the first chunk):");
        for (at, c, what, dev, len) in rows {
            eprintln!("  {at:9.1}  chunk {c:3}  GPU {dev} {what:6} {len:8.1}");
        }
        *pt = PipeTrace::default();
        Ok(())
    }

    fn handoff(&self, si: usize, n: usize) -> Result<()> {
        if n >= HANDOFF_STAGE_MIN && self.handoff_staged(si, n)? {
            return Ok(());
        }
        let (src, dst) = (&self.states[si - 1], &self.states[si]);
        device::set_device(src.device)?;
        src.sent.record(&src.stream)?;
        device::set_device(dst.device)?;
        dst.stream.wait_for(&src.sent)?;
        let width = self.model.config.hc.map_or(1, |h| h.count) * self.model.config.n_embd;
        airun_cuda::copy_peer(dst.x.as_mut_ptr(), dst.device, src.x.as_ptr(), src.device,
            n * width * std::mem::size_of::<f32>(), &dst.stream)?;
        dst.copied.record(&dst.stream)?;
        device::set_device(src.device)?;
        src.stream.wait_for(&dst.copied)?;
        device::set_device(dst.device)?;
        Ok(())
    }

    /// [`Self::handoff`] for a prompt chunk, through [`Handoff`]: the sender
    /// copies its rows into `out` (once the copy of the chunk before has read
    /// them) and goes on; without peer access its `host` stream takes them to
    /// RAM. A GPU in the middle copies them into `inp` on a stream of its own,
    /// beside its work on the chunk before, then into x in stream order; the
    /// last GPU copies them straight into x. Whether it applied.
    fn handoff_staged(&self, si: usize, n: usize) -> Result<bool> {
        let (src, dst) = (&self.states[si - 1], &self.states[si]);
        let (Some(hs), Some(hd)) = (src.hand.as_ref(), dst.hand.as_ref()) else { return Ok(false) };
        let Some(out) = hs.out.as_ref() else { return Ok(false) };
        let width = self.model.config.hc.map_or(1, |h| h.count) * self.model.config.n_embd;
        if n * width > out.len() {
            return Ok(false);
        }
        let bytes = n * width * std::mem::size_of::<f32>();
        device::set_device(src.device)?;
        src.stream.wait_for(if hs.host.is_some() { &hs.in_host } else { &hd.landed })?;
        airun_cuda::copy_d2d(out.as_mut_ptr(), src.x.as_ptr(), bytes, &src.stream)?;
        hs.ready.record(&src.stream)?;
        if let Some((host, send)) = &hs.host {
            send.wait_for(&hs.ready)?;
            send.wait_for(&hd.landed)?;
            let a = self.pipe_mark(src.device, send)?;
            device::set_device(src.device)?;
            let dma = handoff_dma() || (si == 1 && self.dma_out.get());
            if dma {
                airun_cuda::copy_d2h(host.as_raw(), out.as_ptr(), bytes, send)?;
            } else {
                ops::copy_to_mapped(host.device_ptr(src.device)? as *mut std::ffi::c_void, out.as_ptr(), bytes, send)?;
            }
            let b = self.pipe_mark(src.device, send)?;
            self.pipe_span(if dma { "d2h dma" } else { "d2h" }, src.device, a, b);
            device::set_device(src.device)?;
            hs.in_host.record(send)?;
        }
        device::set_device(dst.device)?;
        // The rows' copy to bring in, and the event that says it is there.
        let avail = if hs.host.is_some() { &hs.in_host } else { &hs.ready };
        let bring = |to: *mut std::ffi::c_void, stream: &Stream| match &hs.host {
            Some((host, _)) => airun_cuda::copy_h2d(to, host.as_raw(), bytes, stream),
            None => airun_cuda::copy_peer(to, dst.device, out.as_ptr(), src.device, bytes, stream),
        };
        match &hd.inp {
            Some((inp, copy)) => {
                copy.wait_for(avail)?;
                copy.wait_for(&hd.taken)?;
                let a = self.pipe_mark(dst.device, copy)?;
                bring(inp.as_mut_ptr(), copy)?;
                let b = self.pipe_mark(dst.device, copy)?;
                self.pipe_span("h2d", dst.device, a, b);
                device::set_device(dst.device)?;
                hd.landed.record(copy)?;
                dst.stream.wait_for(&hd.landed)?;
                airun_cuda::copy_d2d(dst.x.as_mut_ptr(), inp.as_ptr(), bytes, &dst.stream)?;
                hd.taken.record(&dst.stream)?;
            }
            None => {
                dst.stream.wait_for(avail)?;
                let a = self.pipe_mark(dst.device, &dst.stream)?;
                bring(dst.x.as_mut_ptr(), &dst.stream)?;
                let b = self.pipe_mark(dst.device, &dst.stream)?;
                self.pipe_span("h2d", dst.device, a, b);
                device::set_device(dst.device)?;
                hd.landed.record(&dst.stream)?;
            }
        }
        Ok(true)
    }

    /// One shard's part of the forward pass on its stream: the embedding on
    /// the first, the layers, the final norm and logits on the last. With
    /// `fill_ple` the PLE rows are hashed and gathered here; a graph replay
    /// does that beforehand (see forward_decode_graphed).
    fn queue_shard(&mut self, si: usize, token_ids: &[i32], positions: &[i32], upload: bool, fill_ple: bool, record_ple_event: bool)
        -> Result<()> {
        let cfg = self.model.config.clone();
        let n = token_ids.len();
        self.shard_input(si, token_ids, positions, upload, true, fill_ple, record_ple_event, &cfg)?;
        self.shard_layers(si, 0..self.states[si].layers.len(), n, &cfg)?;
        if si + 1 < self.states.len() {
            return Ok(());
        }
        self.shard_output(n, &cfg)
    }

    /// The start of [`Self::queue_shard`]: the embedding on the first shard,
    /// the positions, and with `with_ple` the PLE rows ([`Self::shard_ple`]).
    #[allow(clippy::too_many_arguments)]
    fn shard_input(&mut self, si: usize, token_ids: &[i32], positions: &[i32], upload: bool, with_ple: bool,
                   fill_ple: bool, record_ple_event: bool, cfg: &Config) -> Result<()> {
        let n = token_ids.len();
        device::set_device(self.states[si].device)?;
        crate::cpu::set_pass(n);

        // --- embedding, on the shard that holds the table ---
        if si == 0 {
            if upload {
                let st = &self.states[0];
                st.tokens.copy_from_host_at(0, token_ids, &st.stream)?;
                st.positions.copy_from_host_at(0, positions, &st.stream)?;
                self.embed_stage(token_ids)?;
            }
            let st = &self.states[0];
            let embd = &self.model.token_embd;
            // With hyper-connections the embedding lands in xb and is copied
            // into every stream.
            let dst = if cfg.hc.is_some() { st.xb.as_mut_ptr() } else { st.x.as_mut_ptr() };
            // Rows staged for this chunk (embed_stage) are read as rows 0..n.
            let (table, ids) = match &st.embed_stage {
                Some(es) if es.staged.get() == n => {
                    es.staged.set(0);
                    (es.dev.as_ptr() as *const std::ffi::c_void, es.iota.as_ptr())
                }
                _ => (self.model.embedding_ptr(st.device)?, st.tokens.as_ptr()),
            };
            if !self.embeds_ready { ops::embed(
                embd.kernel_type(),
                dst,
                table,
                ids,
                n,
                cfg.n_embd,
                embd.row_bytes,
                embd.rows,
                &st.stream,
            )?;
            // An NVFP4 table with a global-scale sidecar: the gathered rows
            // are its stored magnitude until scaled.
            if embd.global_scale != 1.0 {
                ops::scale(dst, embd.global_scale, n * cfg.n_embd, &st.stream)?;
            } }
            if let Some(h) = &cfg.hc {
                hc::hc_expand(st.x.as_mut_ptr(), st.xb.as_ptr(), n, h.count, cfg.n_embd, &st.stream)?;
            }
        } else if upload {
            let st = &self.states[si];
            st.positions.copy_from_host_at(0, positions, &st.stream)?;
        }
        if with_ple {
            self.shard_ple(si, token_ids, fill_ple, record_ple_event)?;
        }
        Ok(())
    }

    /// For a prompt chunk on a model whose embedding table stays in RAM: its
    /// tokens' rows, gathered on the host into the staging buffer and queued
    /// for upload on the first shard's stream; the next embedding reads them
    /// (see [`EmbedStage`]). Not from inside a capture: a replayed graph
    /// would upload whatever the buffer holds then.
    fn embed_stage(&self, token_ids: &[i32]) -> Result<()> {
        let n = token_ids.len();
        let st = &self.states[0];
        let (Some(es), Some(table)) = (&st.embed_stage, &self.model.token_embd_host) else { return Ok(()) };
        if n < EMBED_STAGE_MIN || self.embeds_ready {
            return Ok(());
        }
        let (rb, rows) = (self.model.token_embd.row_bytes, self.model.token_embd.rows);
        // The previous chunk's upload has read the buffer.
        es.uploaded.synchronize()?;
        {
            let mut host = es.host.borrow_mut();
            let (dst, src) = (host.as_mut_slice(), table.as_slice());
            for (i, &t) in token_ids.iter().enumerate() {
                // As the kernel: an id past the table reads row 0.
                let t = if t < 0 || t as usize >= rows { 0 } else { t as usize };
                dst[i * rb..(i + 1) * rb].copy_from_slice(&src[t * rb..(t + 1) * rb]);
            }
        }
        device::set_device(st.device)?;
        match st.hand.as_ref().and_then(|h| h.early.as_ref()).and_then(|e| e.embed.as_ref().map(|b| (e, b))) {
            Some((e, (next, free))) if n >= HANDOFF_STAGE_MIN => {
                e.stream.wait_for(free)?;
                next.copy_from_host_at(0, &es.host.borrow().as_slice()[..n * rb], &e.stream)?;
                es.uploaded.record(&e.stream)?;
                st.stream.wait_for(&es.uploaded)?;
                airun_cuda::copy_d2d(es.dev.as_mut_ptr(), next.as_ptr(), n * rb, &st.stream)?;
                free.record(&st.stream)?;
            }
            _ => {
                es.dev.copy_from_host_at(0, &es.host.borrow().as_slice()[..n * rb], &st.stream)?;
                es.uploaded.record(&st.stream)?;
            }
        }
        es.staged.set(n);
        Ok(())
    }

    /// On the shard holding the PLE layer, the batch's PLE rows: hashed and
    /// gathered on the host with `fill_ple`, then queued for upload.
    fn shard_ple(&self, si: usize, token_ids: &[i32], fill_ple: bool, record_ple_event: bool) -> Result<()> {
        if self.model.config.ple.as_ref().is_some_and(|p| self.states[si].layers.contains(&p.layer)) {
            if fill_ple {
                self.ple_fill(token_ids)?;
            }
            if self.ple_shared() {
                return Ok(());
            }
            self.ple_upload(si, token_ids.len(), record_ple_event)?;
        }
        Ok(())
    }

    /// Shard `si`'s layers at positions `locals` of its list, over `n` rows.
    fn shard_layers(&mut self, si: usize, locals: std::ops::Range<usize>, n: usize, cfg: &Config) -> Result<()> {
        // The output's mix does the last layer's combine; whatever else comes
        // after these layers reads the streams as they are.
        let at_output = si + 1 == self.states.len() && locals.end == self.states[si].layers.len();
        if let Some(h) = self.states[si].hc.as_ref().filter(|_| locals.start == 0) {
            // Left by a pass that failed half way.
            h.pending.set(None);
        }
        for local in locals {
            let layer = self.states[si].layers[local];
            // A layer kept in RAM (--alloc): copy its weights into the staging
            // VRAM, in stream order, so they land after the previous such
            // layer is done with it. In a captured decode graph these are copy
            // nodes from the same pinned addresses.
            // A layer on disk (--disk-offload) is read from file pages: the
            // prefetcher brings in the next ones meanwhile, and its NVFP4
            // scales are sanitized once in VRAM.
            if let Some(d) = &self.model.disk {
                d.before(layer);
            }
            // With the RAM layers multiplied on the CPU (no graph holds these
            // copies), the staging VRAM keeps the last layer copied into it:
            // the next pass skips that copy, and a CPU pass runs that layer on
            // the GPU instead (one layer fewer read from DDR per token).
            let copies = &self.model.layers[layer].ram_copies;
            let keep = !copies.is_empty() && crate::cpu::in_use();
            let resident = keep && self.states[si].staged == Some(layer);
            crate::cpu::set_layer_resident(resident);
            if !copies.is_empty() && !resident && (!crate::cpu::pass_on_cpu() || (keep && self.states[si].staged.is_none())) {
                // A CPU pass with nothing staged yet stages this layer, once.
                crate::cpu::set_layer_resident(keep);
                for c in copies {
                    airun_cuda::copy_h2d(c.dev as *mut std::ffi::c_void, c.host as *const std::ffi::c_void, c.bytes,
                        &self.states[si].stream)?;
                    if c.nvfp4_blocks > 0 {
                        ops::nvfp4_sanitize(c.dev as *mut std::ffi::c_void, c.nvfp4_blocks, &self.states[si].stream)?;
                    }
                }
                self.states[si].staged = keep.then_some(layer);
            }
            let ran = self.run_layer(si, local, layer, n, cfg);
            crate::cpu::set_layer_resident(false);
            ran?;
        }
        if at_output { Ok(()) } else { self.hc_settle(si, cfg) }
    }

    /// The end of the last shard's part: the final norm and the logits of the
    /// last of `n` rows.
    fn shard_output(&mut self, n: usize, cfg: &Config) -> Result<()> {
        // --- final norm and projection, last token only ---
        let last = self.states.len() - 1;
        let st = &self.states[last];
        device::set_device(st.device)?;

        // The last layer's residual add already left this norm in xb; on a
        // hyper-connection model the final mix is the norm.
        if let Some(head) = &self.model.hc_head {
            self.hc_mix(last, head, false, n, &cfg)?;
        } else if fused_norms_disabled() || st.layers.is_empty() {
            ops::rmsnorm(
                st.xb.as_mut_ptr(),
                st.x.as_ptr(),
                self.model.output_norm.as_ptr(),
                cfg.n_embd,
                n,
                cfg.rms_eps,
                &st.stream,
            )?;
        }

        if self.skip_logits {
            return Ok(());
        }
        let out_w = self.model.output_tensor();
        let logits = st
            .logits
            .as_ref()
            .ok_or_else(|| CoreError::Other("output shard has no logits buffer".into()))?;

        // Only the final position matters for sampling, so project one row.
        // A single row is decode, and takes the decode kernels' choice (see
        // matvec_reuse): exact f32, but the integer kernel for the types that
        // prefer it -- Qwen4 Flash-Next's 521 MB Q6_K head took 1.9 ms a token
        // on the f32 kernel of an RTX 3060.
        if n == 1 && !on_cpu(out_w) {
            matvec(out_w, &st.xb, logits, 1, &st.q8act, &st.stream)?;
        } else {
            let last_row = st.xb.offset_ptr((n - 1) * cfg.n_embd);
            ops::matvec(
                out_w.kernel_type(),
                out_w.ptr(),
                last_row,
                logits.as_mut_ptr(),
                cfg.n_embd,
                cfg.vocab_size,
                1,
                out_w.row_bytes,
                &st.stream,
            )?;
            if out_w.global_scale != 1.0 {
                ops::scale(logits.as_mut_ptr(), out_w.global_scale, cfg.vocab_size, &st.stream)?;
            }
        }

        if std::env::var("AIRUN_TRACE_LAYERS").is_ok_and(|v| v.trim() == "sum") {
            let norm = st.xb.to_vec(&st.stream)?;
            let norm = &norm[(n - 1) * cfg.n_embd..n * cfg.n_embd];
            let l = logits.to_vec(&st.stream)?;
            let l = &l[..cfg.vocab_size];
            let best = (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap_or(0);
            eprintln!("  result_norm sum {:>12.6}  result_output sum {:>14.4}  [{:.4}, {:.4}, {:.4}]  argmax {best} ({:.4})",
                norm.iter().map(|&v| v as f64).sum::<f64>(), l.iter().map(|&v| v as f64).sum::<f64>(),
                l[0], l[1], l[2], l[best]);
        }

        Ok(())
    }

    /// How much of `tokens` the caches already hold and need not be replayed.
    ///
    /// A KV cache is addressed by position, so a dense model can drop back to
    /// any earlier point and let the next tokens overwrite from there. A
    /// delta-net layer cannot: its state is a running summary of everything it
    /// has seen, and there is no way to subtract a token back out of it. On a
    /// hybrid the caches are therefore reusable only when the new sequence
    /// extends the old one exactly -- anything else has to start over.
    ///
    /// One token is always left to replay, because the logits come out of a
    /// forward pass and a prompt entirely in cache would produce none.
    /// The RoPE parameters shard `si` runs with: the model's, positioned by
    /// the shard's shift and, during an image chunk, its 3D positions.
    fn rope_for(&self, si: usize, cfg: &Config) -> ops::RopeParams {
        let st = &self.states[si];
        cfg.rope.positioned(st.rope_shift.as_ptr() as u64, self.image_rows.map(|n| (st.mpos.as_ptr() as u64, n)))
    }

    fn set_rope_shift(&mut self, shift: i32) -> Result<()> {
        self.rope_shift = shift;
        for st in &mut self.states {
            device::set_device(st.device)?;
            st.rope_shift.copy_from_host(&[shift], &st.stream)?;
        }
        Ok(())
    }

    /// Whether this model can take image embeddings: its RoPE has the M-RoPE
    /// sections that place an image's rows and columns.
    pub fn takes_images(&self) -> bool {
        self.model.config.rope.sections.iter().any(|&s| s > 0)
    }

    /// Registers an image's embeddings (`nx * ny` rows of `n_embd`, row-major
    /// over the merged patch grid) and returns the sentinel ids a prompt
    /// carries in its place, between the model's vision start and end tokens.
    /// The ids come from the embeddings' hash, so the same image in the next
    /// turn of a chat is recognized in the cache and not run again.
    pub fn register_image(&mut self, embeds: Vec<f32>, nx: usize, ny: usize) -> Result<Vec<u32>> {
        let n_embd = self.model.config.n_embd;
        if embeds.len() != nx * ny * n_embd {
            return Err(CoreError::Other(format!(
                "image embeddings of {} floats do not make {nx} x {ny} rows of {n_embd}; the mmproj file does not \
                 belong to this model (its projection width must equal the model's)", embeds.len())));
        }
        if !self.takes_images() {
            return Err(CoreError::Other(format!(
                "{} has no M-RoPE sections (rope.dimension_sections), so it cannot place image tokens; use the \
                 vision model's own GGUF", self.model.config.arch_name)));
        }
        let mut h: u64 = 0xcbf29ce484222325;
        for v in &embeds {
            for b in v.to_bits().to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
            }
        }
        let ids: Vec<u32> = (0..(nx * ny) as u64)
            .map(|i| IMAGE_TOKEN_BASE | ((h ^ i.wrapping_mul(0x9E3779B97F4A7C15)) as u32 & !IMAGE_TOKEN_BASE))
            .collect();
        if !self.images.iter().any(|im| im.ids == ids) {
            self.images.push(std::sync::Arc::new(ImageInput { ids: ids.clone(), embeds, nx, ny }));
            // Keep the recent ones: a chat names the same few images turn after turn.
            if self.images.len() > 16 {
                self.images.remove(0);
            }
        }
        Ok(ids)
    }

    /// Whether the image these ids stand for is still registered.
    pub fn has_image(&self, ids: &[u32]) -> bool {
        self.images.iter().any(|im| im.ids == ids)
    }

    /// Runs `prompt[from..]` up to the end of its last image (text in chunks,
    /// images through [`Self::prefill_image`]) and returns where it stopped;
    /// `from` itself when the rest has no image.
    fn prefill_images(&mut self, prompt: &[u32], from: usize) -> Result<usize> {
        let Some(last) = prompt.iter().rposition(|&t| is_image_token(t)) else { return Ok(from) };
        let end = last + 1;
        let mut done = from;
        let start = std::time::Instant::now();
        while done < end {
            if is_image_token(prompt[done]) {
                let run = prompt[done..].iter().take_while(|&&t| is_image_token(t)).count();
                let ids = &prompt[done..done + run];
                let img = self.images.iter().find(|im| im.ids.as_slice() == ids).cloned().ok_or_else(||
                    CoreError::Other("the prompt names an image that is not registered (register_image)".into()))?;
                self.prefill_image(&img, false)?;
                done += run;
                self.prefill_report(done, prompt.len(), from, start);
            } else {
                let text = prompt[done..end].iter().take_while(|&&t| !is_image_token(t)).count();
                let mut i = 0;
                while i < text {
                    let take = (text - i).min(self.max_batch);
                    self.step(&prompt[done + i..done + i + take])?;
                    i += take;
                    self.prefill_report(done + i, prompt.len(), from, start);
                }
                done += text;
            }
        }
        Ok(done)
    }

    /// Where a cached prefix may end: not inside an image.
    pub(crate) fn image_safe_prefix(prompt: &[u32], cached: usize) -> usize {
        let mut c = cached;
        while c > 0 && c < prompt.len() && is_image_token(prompt[c]) && is_image_token(prompt[c - 1]) {
            c -= 1;
        }
        c
    }

    /// Runs an image's embeddings at the next cache slots. Its tokens rotate
    /// by (t, t + row, t + col), t the next text position, as Qwen-VL places
    /// them; the text after it continues at t + max(rows, cols). With `head`
    /// the MTP head takes the rows too (the image's embeddings standing for
    /// the token lookup), so its cache stays whole and the reply drafts.
    pub(crate) fn prefill_image(&mut self, img: &ImageInput, head: bool) -> Result<()> {
        let n = img.nx * img.ny;
        let n_embd = self.model.config.n_embd;
        if self.n_past + n > self.ctx {
            return Err(CoreError::Other(format!(
                "the image's {n} tokens do not fit: the conversation would reach {} of a {} context; raise \
                 --ctx-size or send a smaller image", self.n_past + n, self.ctx)));
        }
        if !head {
            if let Some(sp) = self.spec.as_mut() {
                sp.synced = false;
            }
        }
        let start_slot = self.n_past;
        let before = self.rope_shift;
        let t0 = self.n_past as i32 - self.rope_shift;
        let mut i0 = 0;
        while i0 < n {
            let len = (n - i0).min(self.max_batch);
            let mut mpos = vec![0i32; 3 * len];
            for i in 0..len {
                let g = i0 + i;
                mpos[i] = t0;
                mpos[len + i] = t0 + (g / img.nx) as i32;
                mpos[2 * len + i] = t0 + (g % img.nx) as i32;
            }
            for st in &self.states {
                device::set_device(st.device)?;
                st.mpos.copy_from_host_at(0, &mpos, &st.stream)?;
            }
            {
                let st = &self.states[0];
                device::set_device(st.device)?;
                let dst = if self.model.config.hc.is_some() { &st.xb } else { &st.x };
                dst.copy_from_host_at(0, &img.embeds[i0 * n_embd..(i0 + len) * n_embd], &st.stream)?;
            }
            let positions: Vec<i32> = (0..len).map(|i| (self.n_past + i) as i32).collect();
            let ids = vec![0i32; len];
            self.embeds_ready = true;
            self.image_rows = Some(len);
            let r = self.queue_forward(&ids, &positions);
            self.embeds_ready = false;
            self.image_rows = None;
            r?;
            if head {
                self.head_image_rows(&img.embeds[i0 * n_embd..(i0 + len) * n_embd], self.n_past, len)?;
            }
            self.n_past += len;
            self.history.extend_from_slice(&img.ids[i0..i0 + len]);
            self.prompt_pass = true;
            self.rebalance_experts()?;
            i0 += len;
        }
        self.image_spans.push((start_slot, n, before));
        self.set_rope_shift(before + n as i32 - img.nx.max(img.ny) as i32)
    }

    // --- slots: several conversations, each with its own caches ---------------

    /// Keeps `n` conversations' caches side by side (llama-server's
    /// --parallel). Each slot gets its own KV cache and recurrent state at the
    /// full context; the planner must have counted them (Config::slots).
    /// [`Self::decode_rows`] then advances several slots in one forward pass.
    /// Each slot keeps its own MTP head cache too (swapped in with its
    /// states), so a slot's head stays good across switches and batched steps
    /// draft as well (spec::verify_rows).
    pub fn set_slots(&mut self, n: usize) -> Result<()> {
        let n = n.max(1);
        if n > self.max_batch {
            return Err(CoreError::Other(format!(
                "--parallel {n} exceeds the prompt batch of {}; raise --batch-size", self.max_batch)));
        }
        if n > 1 {
            // Each slot's cache would need loans of its own.
            self.drop_kv_loans()?;
        }
        while self.slots.len() < n {
            let slot = self.slots.len();
            let mut sets = Vec::with_capacity(self.states.len());
            for si in 0..self.states.len() {
                sets.push(self.fresh_states(si, slot)?);
            }
            let mut ple_hist = None;
            for st in &self.states {
                if let Some(p) = st.hc.as_ref().and_then(|h| h.ple.as_ref()) {
                    device::set_device(st.device)?;
                    ple_hist = Some(DeviceBuffer::zeroed(st.device, p.hist.len(), &st.stream)?);
                    st.stream.synchronize()?;
                }
            }
            self.slots.push(SlotStore { states: sets, ple_hist, ..Default::default() });
        }
        self.slots.truncate(n);
        // Their graphs held the dropped or new slots' buffers.
        self.mixed_graphs = None;
        for st in &mut self.states {
            if n > 1 {
                device::set_device(st.device)?;
                let cfg = &self.model.config;
                st.rows_tab = Some(DeviceBuffer::zeroed(st.device, st.layers.len().max(1) * 2 * n, &st.stream)?);
                st.rows_partial = Some(DeviceBuffer::new(st.device,
                    n * cfg.n_head * ops::attention_splits(self.ctx) * (cfg.head_dim + 2))?);
            } else {
                st.rows_tab = None;
                st.rows_partial = None;
            }
        }
        Ok(())
    }

    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Whether [`Self::decode_rows`] can advance several slots in one pass.
    /// Not with hyper-connections, PLE or QSA (qwen4exp): their kernels run
    /// one sequence at a time, so its slots take turns (sched.rs).
    pub fn batches_rows(&self) -> bool {
        let cfg = &self.model.config;
        let per_sequence = cfg.indexer.is_some() || cfg.hc.is_some() || cfg.ple.is_some();
        !per_sequence || std::env::var_os("AIRUN_NO_HC_ROWS").is_none()
    }

    pub fn active_slot(&self) -> usize {
        self.active_slot
    }

    /// The tokens slot `s` holds.
    pub fn slot_history(&self, s: usize) -> &[u32] {
        if s == self.active_slot { &self.history } else { &self.slots[s].history }
    }

    /// Where slot `s`'s last turn starts: its last `<|im_start|>` (the
    /// header of the answer it generated). A prompt that reuses this much
    /// continues that conversation; one that reuses less would evict it.
    pub fn slot_turn_start(&self, s: usize) -> usize {
        let history = self.slot_history(s);
        match self.tokenizer.id_of("<|im_start|>") {
            Some(start) => history.iter().rposition(|&t| t == start).unwrap_or(history.len()),
            None => history.len(),
        }
    }

    /// How much of `tokens` slot `s` already holds (see [`Self::reusable_prefix`]).
    pub fn slot_prefix(&self, s: usize, tokens: &[u32]) -> usize {
        if s == self.active_slot {
            self.reusable_prefix(tokens)
        } else {
            self.prefix_of(&self.slots[s].history, self.slots[s].turn_snap.as_ref(), tokens)
        }
    }

    /// Zeroed layer states of slot `slot` for shard `si`, as the runtime
    /// allocates them (the plan says which slots' KV caches stay in RAM).
    fn fresh_states(&self, si: usize, slot: usize) -> Result<Vec<LayerState>> {
        let cfg = &self.model.config;
        let st = &self.states[si];
        device::set_device(st.device)?;
        let mut out = Vec::with_capacity(st.layers.len());
        for &l in &st.layers {
            out.push(match cfg.layer_kind(l) {
                LayerKind::Attention => {
                    let bytes = cfg.n_head_kv * self.ctx * cfg.kv_type.row_bytes(cfg.head_dim);
                    let in_ram = self.model.placement.kv_in_ram(l, slot);
                    LayerState::Kv {
                        k: kv_cache(st.device, bytes, in_ram, &st.stream)?,
                        v: kv_cache(st.device, bytes, in_ram, &st.stream)?,
                        qsa: QsaCache::zeroed(cfg, l, self.ctx, self.max_batch, st.device, &st.stream)?,
                    }
                }
                LayerKind::LinearAttention => {
                    let ssm = cfg.ssm.as_ref().ok_or_else(|| CoreError::Other("linear layer without an ssm config".into()))?;
                    LayerState::Delta {
                        state: DeviceBuffer::zeroed(st.device, ssm.state_elements(), &st.stream)?,
                        conv: DeviceBuffer::zeroed(st.device, ssm.conv_state_elements(), &st.stream)?,
                    }
                }
            });
        }
        st.stream.synchronize()?;
        Ok(out)
    }

    /// The layer state of slot `slot` for shard `si`'s `local`-th layer.
    fn slot_state(&self, slot: usize, si: usize, local: usize) -> &LayerState {
        if slot == self.active_slot { &self.states[si].states[local] } else { &self.slots[slot].states[si][local] }
    }

    /// Makes slot `s` the one single-sequence calls run on. Its states swap
    /// into the shards; captured decode graphs held the old ones' addresses.
    pub fn switch_slot(&mut self, s: usize) -> Result<()> {
        if s == self.active_slot {
            return Ok(());
        }
        if s >= self.slots.len() {
            return Err(CoreError::Other(format!("slot {s} does not exist ({} slots)", self.slots.len())));
        }
        self.late_settle()?;
        // Rows prefetched for the slot being left follow its history.
        self.prefetched = None;
        let a = self.active_slot;
        for si in 0..self.states.len() {
            let cur = std::mem::take(&mut self.states[si].states);
            self.slots[a].states.resize_with(self.states.len(), Vec::new);
            self.slots[a].states[si] = cur;
            self.states[si].states = std::mem::take(&mut self.slots[s].states[si]);
            if let Some(p) = self.states[si].hc.as_mut().and_then(|h| h.ple.as_mut()) {
                let incoming = self.slots[s].ple_hist.take().expect("set_slots gave every slot a PLE history");
                self.slots[a].ple_hist = Some(std::mem::replace(&mut p.hist, incoming));
            }
        }
        self.slots[a].n_past = self.n_past;
        self.slots[a].history = std::mem::take(&mut self.history);
        self.slots[a].rope_shift = self.rope_shift;
        self.slots[a].image_spans = std::mem::take(&mut self.image_spans);
        self.snapshot_to_host();
        self.slots[a].turn_snap = self.turn_snap.take();
        self.n_past = self.slots[s].n_past;
        self.history = std::mem::take(&mut self.slots[s].history);
        self.image_spans = std::mem::take(&mut self.slots[s].image_spans);
        self.turn_snap = self.slots[s].turn_snap.take();
        let shift = self.slots[s].rope_shift;
        self.active_slot = s;
        self.decode_graph = None;
        self.chain = None;
        if let Some(sp) = self.spec.as_mut() {
            // Each slot keeps its own head cache: swap it in with the states.
            let incoming = self.slots[s].head.take();
            self.slots[a].head = sp.swap_head(incoming);
            // These captured the old slot's delta-net, KV and head addresses.
            sp.vgraphs.clear();
            sp.agraphs.clear();
            sp.dgraphs.clear();
            sp.cgraphs.clear();
            sp.forget_head_graph();
        }
        self.set_rope_shift(shift)
    }

    /// Swaps the conversations of slots `a` and `b`: what one held, the other
    /// holds afterwards, with everything that goes with it (history, KV cells,
    /// recurrent and QSA state, PLE history, turn snapshot, MTP head). The
    /// slots keep where their KV caches live, so this moves a conversation
    /// from a slot whose cache is partly in RAM into one all in VRAM: the
    /// layers placed alike swap buffers, the others swap their filled cells
    /// through the shard's KV stage (~6 KB a token on Qwen4-35B-A3B).
    pub fn swap_slots(&mut self, a: usize, b: usize) -> Result<()> {
        if a == b {
            return Ok(());
        }
        if a.max(b) >= self.slots.len() {
            return Err(CoreError::Other(format!("slot {} does not exist ({} slots)", a.max(b), self.slots.len())));
        }
        // b's state in the shards, a's in its store; b's snapshot to RAM, as a's is.
        self.switch_slot(b)?;
        self.snapshot_to_host();
        let cells = self.n_past.max(self.slots[a].n_past).min(self.ctx);
        let row = self.model.config.kv_type.row_bytes(self.model.config.head_dim);
        let (heads, pitch) = (self.model.config.n_head_kv, self.ctx * row);
        for si in 0..self.states.len() {
            let st = &mut self.states[si];
            device::set_device(st.device)?;
            let stage = st.kv_stage.as_ref().map(|(k, v)| (k.as_mut_ptr(), v.as_mut_ptr()));
            let stored = self.slots[a].states.get_mut(si).ok_or_else(|| CoreError::Other(
                format!("slot {a} has no states for GPU {si}; this is a bug")))?;
            for (mine, theirs) in st.states.iter_mut().zip(stored.iter_mut()) {
                match (mine, theirs) {
                    (LayerState::Kv { k: kb, v: vb, qsa: qb }, LayerState::Kv { k: ka, v: va, qsa: qa }) => {
                        std::mem::swap(qa, qb);
                        if ka.is_in_ram() == kb.is_in_ram() {
                            std::mem::swap(ka, kb);
                            std::mem::swap(va, vb);
                            continue;
                        }
                        let (sk, sv) = stage.ok_or_else(|| CoreError::Other(
                            "a KV cache in RAM on a GPU without a stage; restart with --alloc gpu and report this".into()))?;
                        for (x, y, tmp) in [(&*ka, &*kb, sk), (&*va, &*vb, sv)] {
                            ops::copy_2d(tmp, pitch, x.as_ptr(), pitch, cells * row, heads, &st.stream)?;
                            ops::copy_2d(x.as_mut_ptr(), pitch, y.as_ptr(), pitch, cells * row, heads, &st.stream)?;
                            ops::copy_2d(y.as_mut_ptr(), pitch, tmp, pitch, cells * row, heads, &st.stream)?;
                        }
                    }
                    (x, y) => std::mem::swap(x, y),
                }
            }
            if let Some(p) = st.hc.as_mut().and_then(|h| h.ple.as_mut()) {
                let theirs = self.slots[a].ple_hist.as_mut().ok_or_else(|| CoreError::Other(
                    format!("slot {a} has no PLE history; this is a bug")))?;
                std::mem::swap(&mut p.hist, theirs);
            }
            st.stream.synchronize()?;
        }
        let other = &mut self.slots[a];
        std::mem::swap(&mut self.n_past, &mut other.n_past);
        std::mem::swap(&mut self.history, &mut other.history);
        std::mem::swap(&mut self.image_spans, &mut other.image_spans);
        std::mem::swap(&mut self.turn_snap, &mut other.turn_snap);
        let shift = std::mem::replace(&mut other.rope_shift, self.rope_shift);
        if let Some(sp) = self.spec.as_mut() {
            let incoming = self.slots[a].head.take();
            self.slots[a].head = sp.swap_head(incoming);
        }
        // Every captured graph held the swapped buffers.
        self.forget_slot_graphs();
        self.set_rope_shift(shift)
    }

    /// Drops the graphs that captured the active slot's or the rows' buffers.
    fn forget_slot_graphs(&mut self) {
        self.decode_graph = None;
        self.chain = None;
        self.mixed_graphs = None;
        if let Some(sp) = self.spec.as_mut() {
            sp.vgraphs.clear();
            sp.agraphs.clear();
            sp.dgraphs.clear();
            sp.cgraphs.clear();
            sp.forget_head_graph();
        }
    }

    /// Prefills slot `s` with `prompt`, reusing what it already holds, and
    /// returns the last token's logits and how many tokens came from cache.
    pub fn slot_begin(&mut self, s: usize, prompt: &[u32]) -> Result<(Vec<f32>, usize)> {
        if prompt.is_empty() {
            return Err(CoreError::Other("an empty prompt has nothing to continue".into()));
        }
        self.switch_slot(s)?;
        self.catch_up_heads(&[s])?;
        let mut cached = Self::image_safe_prefix(prompt, self.reusable_prefix(prompt));
        // With drafting on, the MTP head is fed as in generate, so the slot
        // drafts in batched steps (spec::verify_rows). A head that missed
        // part of the cached prefix makes a short one worth prefilling again;
        // a long one goes on without it. No head through images.
        let mut head = self.speculates() && !prompt.iter().any(|&t| is_image_token(t));
        if head && cached > 0 {
            let valid = if cached < self.history.len() { self.snapshot_has_head() } else { self.head_synced(s) };
            if !valid {
                if cached <= 256 { cached = 0 } else { head = false }
            }
        }
        self.rewind_to(cached);
        let cached = self.n_past.min(cached);
        self.set_head_synced(s, false);
        if head && cached == 0 {
            self.head_reset()?;
        }
        let start = std::time::Instant::now();
        let mut done = self.prefill_images(prompt, cached)?;
        let mut logits = Vec::new();
        // As generate: the state before the last header, for the next turn.
        let snap_at = self.snapshot_point(prompt, done);
        self.prefill_report(done, prompt.len(), cached, start);
        while done < prompt.len() {
            let mut take = (prompt.len() - done).min(self.max_batch);
            if let Some(p) = snap_at.filter(|&p| p > done) {
                take = take.min(p - done);
            }
            let chunk = &prompt[done..done + take];
            let pos0 = self.n_past;
            done += take;
            if done < prompt.len() {
                // The next chunk as this loop will cut it: a split over GPUs
                // stages its inputs while this one runs (prefetch_inputs).
                let mut next = (prompt.len() - done).min(self.max_batch);
                if let Some(p) = snap_at.filter(|&p| p > done) {
                    next = next.min(p - done);
                }
                self.next_chunk = Some(prompt[done..done + next].iter().map(|&t| t as i32).collect());
                let stepped = self.step(chunk);
                self.next_chunk = None;
                stepped?;
            } else {
                logits = self.forward_pinned(chunk)?.to_vec();
            }
            if head {
                self.head_prefill_chunk(chunk, pos0)?;
            }
            if snap_at == Some(done) {
                self.take_snapshot(head)?;
            }
            self.prefill_report(done, prompt.len(), cached, start);
        }
        self.set_head_synced(s, head);
        Ok((logits, cached))
    }

    /// One decode step for several conversations at once: row b feeds token
    /// `rows[b].1` to slot `rows[b].0` (distinct slots) and gets that slot's
    /// next-token logits, `vocab_size` floats a row. The matmuls read each
    /// weight once for all the rows -- what makes serving several requests
    /// faster than taking them in turn.
    pub fn decode_rows(&mut self, rows: &[(usize, u32)]) -> Result<&mut [f32]> {
        self.loan_guard(self.n_past + 1, rows.len())?;
        if rows.len() == 1 {
            self.switch_slot(rows[0].0)?;
            self.rows_last = 1;
            return self.forward_pinned(&[rows[0].1]);
        }
        self.decode_rows_queue(rows)?;
        let n = rows.len();
        let vocab = self.model.config.vocab_size;
        let st = self.states.last().expect("a runtime has at least one device");
        let (dev, host) = self.rows_logits.as_mut().expect("decode_rows_queue allocates them");
        dev.copy_to_host(&mut host.as_mut_slice()[..n * vocab], &st.stream)?;
        st.stream.synchronize()?;
        self.experts_ok()?;
        Ok(&mut self.rows_logits.as_mut().expect("read above").1.as_mut_slice()[..n * vocab])
    }

    /// [`Self::decode_rows`] for samplers that work from a row's best logits
    /// (`Sampler::sparse_rank`): the GPU keeps every row's logits and hands
    /// over its best SPARSE_CANDIDATES, row after row, as (token, logit) best
    /// first (padded with (vocab, -inf)). A row whose sampler refuses them
    /// reads its full row with [`Self::rows_logits_row`]. None when the top-k
    /// cannot take this vocabulary or AIRUN_NO_SPARSE_SAMPLING=1: the rows
    /// are then read whole with rows_logits_row.
    ///
    /// The whole rows were 1 MB each on a 248k vocabulary: three rows over
    /// the PCIe 3.0 x1 link of Qwen4-35B-A3B's output GPU took ~3.7 ms of a
    /// ~24 ms step, the GPU idle meanwhile.
    pub fn decode_rows_sparse(&mut self, rows: &[(usize, u32)]) -> Result<Option<Vec<(u32, f32)>>> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var("AIRUN_NO_SPARSE_SAMPLING").is_ok_and(|v| v.trim() != "0"));
        self.loan_guard(self.n_past + 1, rows.len())?;
        if rows.len() == 1 {
            self.switch_slot(rows[0].0)?;
            self.rows_last = 1;
            return self.forward_sparse(&[rows[0].1]);
        }
        let n = rows.len();
        let vocab = self.model.config.vocab_size;
        let k = crate::sample::SPARSE_CANDIDATES;
        let scratch = ops::topk_scratch(n, vocab, k).filter(|_| !off);
        self.decode_rows_queue(rows)?;
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        let Some(scratch) = scratch else {
            st.stream.synchronize()?;
            self.experts_ok()?;
            return Ok(None);
        };
        if self.rows_topk.as_ref().is_none_or(|(o, s, _)| o.len() < 2 * n * k || s.len() < scratch) {
            self.rows_topk = None;
            self.rows_topk = Some((DeviceBuffer::new(st.device, 2 * n * k)?, DeviceBuffer::new(st.device, scratch)?,
                airun_cuda::PinnedBuffer::new(2 * n * k)?));
        }
        let (dev, _) = self.rows_logits.as_ref().expect("decode_rows_queue allocates them");
        let (out, scratch, host) = self.rows_topk.as_mut().expect("allocated above");
        ops::topk_rows(dev.as_ptr(), n, vocab, k, out.as_mut_ptr(), scratch.as_mut_ptr(), &st.stream)?;
        out.copy_to_host(&mut host.as_mut_slice()[..2 * n * k], &st.stream)?;
        st.stream.synchronize()?;
        let h = host.as_slice();
        let cands = (0..n * k).map(|i| (h[n * k + i].to_bits(), h[i])).collect();
        self.experts_ok()?;
        Ok(Some(cands))
    }

    /// Row `b`'s full logits from the last [`Self::decode_rows_sparse`], to
    /// the host (a sampler that refused its candidates).
    pub fn rows_logits_row(&mut self, b: usize) -> Result<&mut [f32]> {
        if self.rows_last == 1 {
            return self.logits_to_host();
        }
        let vocab = self.model.config.vocab_size;
        if b >= self.rows_last {
            return Err(CoreError::Other(format!("row {b} of a {}-row step; this is a bug", self.rows_last)));
        }
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        let (dev, host) = self.rows_logits.as_mut().ok_or_else(|| CoreError::Other(
            "rows_logits_row before a batched decode step; this is a bug".into()))?;
        let row = &mut host.as_mut_slice()[b * vocab..(b + 1) * vocab];
        dev.copy_to_host_at(b * vocab, row, &st.stream)?;
        st.stream.synchronize()?;
        Ok(row)
    }

    /// decode_rows' pass: every row through the model and the head, the
    /// logits left in `rows_logits` on the output device (queued, not waited
    /// on). `rows` has at least two entries.
    fn decode_rows_queue(&mut self, rows: &[(usize, u32)]) -> Result<()> {
        let n = rows.len();
        self.rows_last = n;
        if !self.batches_rows() {
            return Err(CoreError::Other(format!(
                "{} cannot decode several slots in one pass; its slots take turns", self.model.config.arch_name)));
        }
        if n > self.max_batch {
            return Err(CoreError::Other(format!("{n} rows exceed the batch of {}", self.max_batch)));
        }
        let slots: Vec<usize> = rows.iter().map(|r| r.0).collect();
        let lags = self.heads_follow(&slots)?;
        self.kick_cpu_experts(n);
        let mut seen = std::collections::HashSet::new();
        let mut positions = Vec::with_capacity(n);
        let mut rope = vec![0i32; 3 * n];
        for (b, &(slot, _)) in rows.iter().enumerate() {
            if slot >= self.slots.len() || !seen.insert(slot) {
                return Err(CoreError::Other(format!("decode_rows needs distinct, existing slots (row {b})")));
            }
            let (past, shift) = if slot == self.active_slot { (self.n_past, self.rope_shift) }
                else { (self.slots[slot].n_past, self.slots[slot].rope_shift) };
            if past + 1 > self.ctx {
                return Err(CoreError::Other(format!(
                    "slot {slot} is at its {} context; raise --ctx-size or start a new conversation", self.ctx)));
            }
            positions.push(past as i32);
            for a in 0..3 {
                rope[a * n + b] = past as i32 - shift;
            }
        }
        for st in &self.states {
            device::set_device(st.device)?;
            st.mpos.copy_from_host_at(0, &rope, &st.stream)?;
        }
        // Out of sync until the pass is through.
        for &(slot, _) in rows {
            self.set_head_synced(slot, false);
        }
        let ids: Vec<i32> = rows.iter().map(|&(_, t)| t as i32).collect();
        self.fill_rows_tab(rows)?;
        self.mixed = Some(rows.iter().map(|&(s, _)| s).collect());
        self.image_rows = Some(n);
        self.skip_logits = true;
        let graphed = !graphs_disabled() && !mixed_graphs_disabled() && !self.mixed_graph_off && self.pool_captures(n)
            && !self.states.iter().any(|s| s.moe.as_ref().is_some_and(|m| m.upload.is_some()));
        let queued = if graphed {
            let mut launched = false;
            match self.queue_rows_graphed(&ids, &positions, &mut launched) {
                // Nothing ran: the first shard did not capture.
                Err(e) if !launched => {
                    eprintln!("note: batched decode runs without CUDA graphs: {e}");
                    self.mixed_graph_off = true;
                    self.queue_forward(&ids, &positions)
                }
                r => r,
            }
        } else {
            self.queue_forward(&ids, &positions)
        };
        self.mixed = None;
        self.image_rows = None;
        self.skip_logits = false;
        queued?;
        for &(slot, tok) in rows {
            if slot == self.active_slot {
                self.n_past += 1;
                self.history.push(tok);
            } else {
                self.slots[slot].n_past += 1;
                self.slots[slot].history.push(tok);
            }
        }
        self.heads_lag(&slots, &lags)?;
        self.rebalance_experts()?;

        let cfg = &self.model.config;
        let vocab = cfg.vocab_size;
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        let out_w = self.model.output_tensor();
        let need = n * vocab;
        if self.rows_logits.as_ref().is_none_or(|(_, h)| h.len() < need) {
            self.rows_logits = None;
            self.rows_logits = Some((DeviceBuffer::<f32>::new(st.device, need)?, airun_cuda::PinnedBuffer::new(need)?));
        }
        let (dev, _) = self.rows_logits.as_mut().expect("allocated above");
        // All the rows in one product, through the kernel the batch size picks
        // (each weight read once for them). The f32 matvec split a few rows into
        // one pass each: a Q8_0 248k-row head read 4 times took ~6 of a 4-row
        // step's ~35 ms on Qwen4-35B-A3B.
        matvec(out_w, &st.xb, dev, n, &st.q8act, &st.stream)?;
        Ok(())
    }

    /// Writes each shard's `rows_tab` for these rows (see the field). Queued on
    /// the shard's stream ahead of the step, which the previous step's
    /// logits read has already waited out.
    fn fill_rows_tab(&self, rows: &[(usize, u32)]) -> Result<()> {
        let n = rows.len();
        let stride = 2 * self.slots.len();
        for si in 0..self.states.len() {
            let st = &self.states[si];
            let Some(tab) = st.rows_tab.as_ref() else { continue };
            let mut host = vec![0u64; st.layers.len().max(1) * stride];
            for local in 0..st.layers.len() {
                for (b, &(slot, _)) in rows.iter().enumerate() {
                    let (a, c) = match self.slot_state(slot, si, local) {
                        LayerState::Kv { k, v, .. } => (k.as_ptr() as u64, v.as_ptr() as u64),
                        LayerState::Delta { state, conv } => (state.as_ptr() as u64, conv.as_ptr() as u64),
                    };
                    host[local * stride + b] = a;
                    host[local * stride + n + b] = c;
                }
            }
            device::set_device(st.device)?;
            tab.copy_from_host_at(0, &host, &st.stream)?;
        }
        Ok(())
    }

    /// Row `b`'s table entries for shard `si`'s `local`-th layer: the K /
    /// delta-state pointers of the n rows, then the V / conv ones.
    fn rows_tab_at(&self, si: usize, local: usize) -> Option<(*const std::ffi::c_void, *const std::ffi::c_void)> {
        if rows_batched_disabled() {
            return None;
        }
        let n = self.mixed.as_ref()?.len();
        let tab = self.states[si].rows_tab.as_ref()?;
        let base = local * 2 * self.slots.len();
        Some((tab.offset_ptr(base) as *const _, tab.offset_ptr(base + n) as *const _))
    }

    /// [`Self::queue_forward`] for decode_rows (`self.mixed` set) through a
    /// graph per shard captured for these slots. `launched` tells whether
    /// any work was queued (when not, an error can be retried uncaptured).
    fn queue_rows_graphed(&mut self, ids: &[i32], positions: &[i32], launched: &mut bool) -> Result<()> {
        // A batched verify (several tokens a row) is a graph of its own.
        let mut key = self.mixed.clone().expect("decode_rows sets the rows");
        if self.mixed_t > 1 {
            key.push(usize::MAX - self.mixed_t);
        }
        let n = ids.len();
        let mut mg = match self.mixed_graphs.take() {
            Some(mg) => mg,
            None => MixedGraphs {
                entries: Vec::new(),
                tokens: airun_cuda::PinnedBuffer::new(self.max_batch)?,
                positions: airun_cuda::PinnedBuffer::new(self.max_batch)?,
            },
        };
        // decode_rows waited for the previous replay (its logits), so the
        // staging it copied from is free.
        mg.tokens.as_mut_slice()[..n].copy_from_slice(ids);
        mg.positions.as_mut_slice()[..n].copy_from_slice(positions);
        let at = match mg.entries.iter().position(|(k, _)| *k == key) {
            Some(i) => i,
            None => {
                if mg.entries.len() >= MIXED_GRAPHS {
                    mg.entries.remove(0);
                }
                mg.entries.push((key, (0..self.states.len()).map(|_| None).collect()));
                mg.entries.len() - 1
            }
        };
        // The graphs only copy the PLE rows from the pinned staging: hash and
        // read them for these rows on every step (the previous replay that
        // copied them out is done, as above).
        if let Err(e) = self.ple_fill(ids) {
            self.mixed_graphs = Some(mg);
            return Err(e);
        }
        let mut result = self.pool_start(n, false, false).and_then(|_| self.pool_start(n, true, false));
        for si in 0..self.states.len() {
            if result.is_err() { break; }
            if si > 0 {
                result = self.handoff(si, n);
                if result.is_err() { break; }
            }
            device::set_device(self.states[si].device)?;
            if mg.entries[at].1[si].is_none() {
                // Everything queue_shard touches lives in `self` or `mg`.
                airun_cuda::Graph::begin_capture(&self.states[si].stream)?;
                let queued = self.queue_shard(si, &mg.tokens.as_slice()[..n], &mg.positions.as_slice()[..n],
                    true, false, false);
                let ended = airun_cuda::Graph::end_capture(&self.states[si].stream);
                match queued.and_then(|_| Ok(ended?)) {
                    Ok(g) => mg.entries[at].1[si] = Some(g),
                    Err(e) => {
                        mg.entries.remove(at);
                        self.mixed_graph_off = true;
                        result = Err(e);
                        break;
                    }
                }
            }
            *launched = true;
            result = mg.entries[at].1[si].as_ref().expect("graph was just built")
                .launch(&self.states[si].stream).map_err(Into::into);
            if result.is_err() { break; }
        }
        self.mixed_graphs = Some(mg);
        result
    }

    pub fn reusable_prefix(&self, tokens: &[u32]) -> usize {
        self.prefix_of(&self.history, self.turn_snap.as_ref(), tokens)
    }

    /// How much of `tokens` a sequence holding `history` (and `snap`) reuses.
    fn prefix_of(&self, history: &[u32], snap: Option<&TurnSnapshot>, tokens: &[u32]) -> usize {
        let limit = tokens.len().saturating_sub(1);
        let common = history
            .iter()
            .zip(tokens)
            .take_while(|(a, b)| a == b)
            .count()
            .min(limit);

        if self.model.config.is_hybrid() && common < history.len() {
            // The recurrent state is the whole history's; it can only go back
            // to the turn snapshot, when the prompt still agrees up to it.
            return snap
                .filter(|s| s.tokens.len() <= common && history[..s.tokens.len()] == s.tokens[..])
                .map_or(0, |s| s.tokens.len());
        }
        common
    }

    /// Empties slot `s` after a pass through it failed: its caches may hold
    /// part of that pass, so the request sent again starts from its prompt.
    pub fn forget_slot(&mut self, s: usize) {
        if s == self.active_slot {
            self.reset();
        } else if let Some(slot) = self.slots.get_mut(s) {
            slot.n_past = 0;
            slot.history.clear();
            slot.turn_snap = None;
            slot.image_spans.clear();
        }
        self.set_head_synced(s, false);
    }

    /// Drops the cache cursor back to `n`, discarding what came after.
    ///
    /// Only ever called with a value [`reusable_prefix`] returned, which is what
    /// makes it safe on hybrids: there it is the full history, the turn
    /// snapshot's point (whose recurrent state is put back here) or zero.
    fn rewind_to(&mut self, n: usize) {
        // What a pass that failed halfway left behind is not this sequence's
        // error; a GPU that fails here fails its next pass.
        let _ = self.experts_forget();
        if n == 0 {
            self.reset();
            return;
        }
        if self.model.config.is_hybrid() && n < self.history.len() {
            if let Err(e) = self.restore_snapshot(n) {
                eprintln!("warning: could not restore the turn snapshot ({e}); reprocessing the prompt");
                self.reset();
                return;
            }
        }
        // An image is all or nothing: a cut inside one drops it whole.
        let mut n = n;
        while let Some(&(start, len, before)) = self.image_spans.last() {
            if start + len <= n {
                break;
            }
            n = n.min(start);
            self.image_spans.pop();
            let _ = self.set_rope_shift(before);
        }
        if n == 0 {
            self.reset();
            return;
        }
        self.n_past = n;
        self.history.truncate(n);
    }

    /// Where a prefill of `prompt` from `from` stops to take the turn
    /// snapshot: just before the last `<|im_start|>`, if it lies ahead.
    pub(crate) fn snapshot_point(&self, prompt: &[u32], from: usize) -> Option<usize> {
        // Images are fine: the point is a text token after them, a rewind
        // there keeps their spans and rotation (rewind_to), and their KV rows
        // stay. Without it every turn of a chat with an image ran the whole
        // conversation, image included, again.
        if !self.model.config.is_hybrid() || snapshot_disabled() {
            return None;
        }
        let start = self.tokenizer.id_of("<|im_start|>")?;
        let p = prompt.iter().rposition(|&t| t == start)?;
        (p > from).then_some(p)
    }

    /// Saves the recurrent state the caches hold now (n_past tokens), and the
    /// MTP head's `pending` row when `with_head`.
    ///
    /// The snapshot only saves work, so failing to take one never fails the
    /// generation: the next turn then reprocesses its prompt.
    pub(crate) fn take_snapshot(&mut self, with_head: bool) -> Result<()> {
        if let Err(e) = self.try_take_snapshot(with_head) {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| eprintln!(
                "note: no chat-turn snapshot ({e}); each turn reprocesses the conversation. Pinned RAM is \
                 scarce: a smaller -c or --parallel, or --alloc gpu, pins less KV cache"));
            // SAFETY: only reads and resets the runtime's last-error slot.
            unsafe { airun_cuda::ffi::airun_clear_error() };
            self.turn_snap = None;
        }
        Ok(())
    }

    fn try_take_snapshot(&mut self, with_head: bool) -> Result<()> {
        let with_head = with_head && self.spec.is_some();
        let prev = self.turn_snap.take();
        let mut snap = TurnSnapshot {
            tokens: self.history[..self.n_past].to_vec(),
            on_device: self.snap_dev_ready()?,
            host: prev.and_then(|s| s.host),
            pending: with_head,
        };
        if !snap.on_device {
            let need = self.snap_sizes()?.iter().sum::<usize>() + self.pending_bytes();
            if snap.host.as_ref().is_none_or(|h| h.len() < need) {
                snap.host = Some(SnapBytes::new(need));
            }
        }
        if let Err(e) = self.snap_copy(&mut snap, true) {
            // Copies queued before the failure may still be writing the
            // buffers; let them land before they are freed.
            for st in &self.states {
                let _ = device::set_device(st.device).map(|_| st.stream.synchronize());
            }
            return Err(e);
        }
        self.turn_snap = Some(snap);
        Ok(())
    }

    /// Bytes of recurrent state on each shard (walk_state without KV rows).
    fn snap_sizes(&self) -> Result<Vec<usize>> {
        let mut sizes = vec![0usize; self.states.len()];
        self.walk_state_at(false, |si, buf, offset, len, _| { sizes[si] += buf.raw(offset, len).1; Ok(()) })?;
        Ok(sizes)
    }

    fn pending_bytes(&self) -> usize {
        self.model.config.head_width() * std::mem::size_of::<f32>()
    }

    /// Whether the snapshot can live in VRAM, allocating its buffers the
    /// first time.
    fn snap_dev_ready(&mut self) -> Result<bool> {
        if self.snap_dev.is_some() || self.snap_dev_off {
            return Ok(self.snap_dev.is_some());
        }
        let sizes = self.snap_sizes()?;
        let last = sizes.len() - 1;
        let mut bufs = Vec::with_capacity(sizes.len());
        for (si, &n) in sizes.iter().enumerate() {
            let n = n + if si == last { self.pending_bytes() } else { 0 };
            match DeviceBuffer::<u8>::new(self.states[si].device, n.max(1)) {
                Ok(b) => bufs.push(b),
                Err(e) => {
                    eprintln!("note: the chat-turn snapshot stays in RAM ({e}); each turn copies the recurrent \
                               state there and back, which a GPU on a narrow PCIe link takes a while to do");
                    // SAFETY: only reads and resets the runtime's last-error slot.
                    unsafe { airun_cuda::ffi::airun_clear_error() };
                    self.snap_dev_off = true;
                    return Ok(false);
                }
            }
        }
        self.snap_dev = Some(bufs);
        Ok(true)
    }

    /// Queues the copies between the live state and `snap` (`save`: into
    /// it), on each shard's stream in order with the prefill. The head's
    /// `pending` row goes last, when the snapshot carries it.
    fn snap_copy(&self, snap: &mut TurnSnapshot, save: bool) -> Result<()> {
        let n_shards = self.states.len();
        let mut at = vec![0usize; n_shards];
        let host = match (&mut snap.host, snap.on_device) {
            (Some(h), false) => h.as_raw(),
            (_, true) => std::ptr::null_mut(),
            (None, false) => return Err(CoreError::Other("turn snapshot without a buffer; this is a bug".into())),
        };
        let dev = if snap.on_device {
            Some(self.snap_dev.as_ref().ok_or_else(|| CoreError::Other(
                "turn snapshot in VRAM without its buffers; this is a bug".into()))?)
        } else {
            None
        };
        // Host bytes run shard after shard; each device buffer from zero.
        let mut host_at = 0usize;
        let mut copy = |si: usize, live: *mut std::ffi::c_void, n: usize, stream: &Stream| -> Result<()> {
            let other = match dev {
                Some(d) => d[si].offset_ptr(at[si]),
                None => host.wrapping_byte_add(host_at),
            };
            match (dev.is_some(), save) {
                (true, _) => airun_cuda::copy_d2d(if save { other } else { live },
                                                   if save { live } else { other }, n, stream)?,
                (false, true) => airun_cuda::copy_d2h(other, live, n, stream)?,
                (false, false) => airun_cuda::copy_h2d(live, other, n, stream)?,
            }
            at[si] += n;
            host_at += n;
            Ok(())
        };
        self.walk_state_at(false, |si, buf, offset, len, stream| {
            let (live, n) = buf.raw(offset, len);
            copy(si, live, n, stream)
        })?;
        if snap.pending && self.spec.is_some() {
            let st = self.states.last().expect("a runtime has at least one device");
            device::set_device(st.device)?;
            let sp = self.spec.as_ref().expect("checked above");
            copy(n_shards - 1, sp.pending.as_mut_ptr(), self.pending_bytes(), &st.stream)?;
        }
        Ok(())
    }

    /// Moves the active slot's snapshot out of VRAM, before another slot
    /// takes the buffers. Queued like any copy, so it lands before a later
    /// snapshot overwrites them; dropped if it cannot be kept.
    fn snapshot_to_host(&mut self) {
        let Some(mut snap) = self.turn_snap.take() else { return };
        if !snap.on_device {
            self.turn_snap = Some(snap);
            return;
        }
        let moved = self.snap_sizes().and_then(|sizes| {
            let need = sizes.iter().sum::<usize>() + self.pending_bytes();
            if snap.host.as_ref().is_none_or(|h| h.len() < need) {
                snap.host = Some(SnapBytes::new(need));
            }
            self.snap_dev_to_host(&mut snap)
        });
        match moved {
            Ok(()) => {
                snap.on_device = false;
                self.turn_snap = Some(snap);
            }
            Err(e) => {
                eprintln!("warning: could not move the turn snapshot to RAM ({e}); that chat's next turn                            reprocesses its prompt");
                // SAFETY: only reads and resets the runtime's last-error slot.
                unsafe { airun_cuda::ffi::airun_clear_error() };
            }
        }
    }

    /// Copies the VRAM snapshot into `out`'s host buffer, in the layout
    /// [`snap_copy`] reads it from.
    fn snap_dev_to_host(&self, out: &mut TurnSnapshot) -> Result<()> {
        let dev = self.snap_dev.as_ref().ok_or_else(|| CoreError::Other(
            "turn snapshot in VRAM without its buffers; this is a bug".into()))?;
        let host = out.host.as_mut().expect("set by the caller").as_raw();
        let mut at = vec![0usize; self.states.len()];
        let mut host_at = 0usize;
        let mut copy = |si: usize, n: usize, stream: &Stream| -> Result<()> {
            airun_cuda::copy_d2h(host.wrapping_byte_add(host_at), dev[si].offset_ptr(at[si]), n, stream)?;
            at[si] += n;
            host_at += n;
            Ok(())
        };
        self.walk_state_at(false, |si, buf, offset, len, stream| copy(si, buf.raw(offset, len).1, stream))?;
        if out.pending {
            let st = self.states.last().expect("a runtime has at least one device");
            device::set_device(st.device)?;
            copy(self.states.len() - 1, self.pending_bytes(), &st.stream)?;
        }
        Ok(())
    }

    /// Puts back the snapshot's recurrent state, `n` being its length. The
    /// copies are queued on each shard's stream, ahead of the prefill that
    /// follows.
    fn restore_snapshot(&mut self, n: usize) -> Result<()> {
        let mut snap = self.turn_snap.take().filter(|s| s.tokens.len() == n).ok_or_else(|| CoreError::Other(
            "no turn snapshot at that point; this is a bug".into()))?;
        // A snapshot taken without the head keeps its old pending row out.
        let head = snap.pending && self.spec.is_some();
        let loaded = self.snap_copy(&mut snap, false);
        if let Some(sp) = self.spec.as_mut() {
            // The head's cache rows before n were written with these tokens.
            sp.synced = head;
            sp.lag = 0;
        }
        self.turn_snap = Some(snap);
        loaded
    }

    /// Where a prefill chunk of `take` tokens from `from` can take the turn
    /// snapshot inside itself: `snap_at`, when it falls strictly within the
    /// chunk and the state is only delta-net layers (no QSA ring, no PLE
    /// history) with the snapshot in VRAM.
    pub(crate) fn mid_snapshot(&mut self, snap_at: Option<usize>, from: usize, take: usize) -> Option<usize> {
        let p = snap_at.filter(|&p| p > from && p < from + take)?;
        let cfg = &self.model.config;
        if cfg.indexer.is_some() || cfg.hc.is_some() || std::env::var("AIRUN_NO_MID_SNAPSHOT").is_ok() {
            return None;
        }
        self.snap_dev_ready().ok()?.then_some(p)
    }

    /// Runs `chunk` (from history position `from`) taking the turn snapshot
    /// at `p` inside it, and the head's `pending` row from xb when
    /// `with_head`. The caller saw [`mid_snapshot`] return `p`.
    pub(crate) fn step_with_snapshot(&mut self, chunk: &[u32], from: usize, p: usize, with_head: bool)
        -> Result<()> {
        self.with_mid_snapshot(from, p, with_head, |rt| rt.step(chunk))
    }

    /// [`step_with_snapshot`] around any pass over the chunk from `from`.
    pub(crate) fn with_mid_snapshot<T>(&mut self, from: usize, p: usize, with_head: bool,
                                       pass: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.snap_mid.set(Some(p - from));
        let ran = pass(self);
        self.snap_mid.set(None);
        let out = ran?;
        let with_head = with_head && self.spec.is_some();
        let prev = self.turn_snap.take();
        if with_head {
            let sizes = self.snap_sizes()?;
            let last = sizes.len() - 1;
            let st = self.states.last().expect("a runtime has at least one device");
            device::set_device(st.device)?;
            let dev = self.snap_dev.as_ref().expect("mid_snapshot checked it");
            let row = self.pending_bytes();
            airun_cuda::copy_d2d(dev[last].offset_ptr(sizes[last]), st.xb.offset_ptr((p - from - 1) * (row / 4)),
                row, &st.stream)?;
        }
        self.turn_snap = Some(TurnSnapshot {
            tokens: self.history[..p].to_vec(),
            on_device: true,
            host: prev.and_then(|s| s.host),
            pending: with_head,
        });
        Ok(out)
    }

    /// Where layer state `delta` of shard `si` sits in the VRAM snapshot:
    /// its state's and its convolution history's addresses. None for a
    /// state the shard does not hold (another slot's).
    fn snap_dest(&self, si: usize, delta: &LayerState) -> Option<(*mut std::ffi::c_void, *mut std::ffi::c_void)> {
        let dev = self.snap_dev.as_ref()?;
        let mut at = 0usize;
        for state in &self.states[si].states {
            if let LayerState::Delta { state: s, conv: c } = state {
                if std::ptr::eq(state, delta) {
                    return Some((dev[si].offset_ptr(at), dev[si].offset_ptr(at + s.bytes())));
                }
                at += s.bytes() + c.bytes();
            }
        }
        None
    }

    /// Whether the turn snapshot carries the MTP head's state.
    pub(crate) fn snapshot_has_head(&self) -> bool {
        self.turn_snap.as_ref().is_some_and(|s| s.pending)
    }

    /// Layer `layer`'s split feed-forward (plan::split_ffn) into xb2: `gpu`,
    /// its columns in VRAM, and `c`, the ones in RAM. A pass on the CPU
    /// queues the GPU part behind the download of xb and multiplies `c` on
    /// the CPU meanwhile; a prompt chunk stages `c` (on the copy stream,
    /// started a layer ahead) and runs both parts on the GPU.
    fn split_ffn(&self, st: &DeviceState, layer: usize, gpu: (&GpuTensor, &GpuTensor, &GpuTensor),
                 c: &crate::model::FfnCpu, n: usize, cfg: &Config) -> Result<()> {
        let fc = st.ffn_cpu.as_ref().ok_or_else(|| CoreError::Other(
            "split feed-forward without its device state; this is a bug".into()))?;
        let stream = &st.stream;
        let (gate, up, down) = gpu;
        let ny = n * cfg.n_embd;
        if crate::cpu::pass_on_cpu() {
            let nx = n * c.gate.k;
            let grow = |slot: &std::cell::RefCell<Option<airun_cuda::PinnedBuffer<f32>>>, len: usize| -> Result<()> {
                if slot.borrow().as_ref().is_none_or(|b| b.len() < len) {
                    *slot.borrow_mut() = Some(airun_cuda::PinnedBuffer::new(len)?);
                }
                Ok(())
            };
            grow(&st.q8act.host_x, nx)?;
            grow(&st.q8act.host_y, ny)?;
            let mut hx = st.q8act.host_x.borrow_mut();
            let hx = hx.as_mut().expect("grown above");
            st.xb.copy_to_host_at(0, &mut hx.as_mut_slice()[..nx], stream)?;
            fc.input.record(stream)?;
            // host_x holds the FFN input now, not what an earlier matvec cached.
            st.q8act.host_valid.set(false);
            dense_ffn(st, gate, up, down, &st.xb2, n, stream)?;
            // The download is done once the event is; the GPU part runs on.
            // (The previous layer's upload out of host_y was queued before it.)
            fc.input.synchronize()?;
            let mut hy = st.q8act.host_y.borrow_mut();
            let hy = hy.as_mut().expect("grown above");
            cpu_ffn_part(c, &hx.as_slice()[..nx], n, &st.q8act, &mut hy.as_mut_slice()[..ny])?;
            fc.out.copy_from_host_at(0, &hy.as_slice()[..ny], stream)?;
        } else {
            let model = &self.model;
            let issue = |l: usize| -> Result<()> {
                let Some(p) = model.layers[l].ffn_cpu.as_ref() else { return Ok(()) };
                if fc.slot[p.slot].get() == Some(l) {
                    return Ok(());
                }
                // After the last read of the slot by the layer two back.
                fc.copy.wait_for(&fc.used[p.slot])?;
                for cp in &p.copies {
                    airun_cuda::copy_h2d(cp.dev as *mut std::ffi::c_void, cp.host as *const std::ffi::c_void,
                        cp.bytes, &fc.copy)?;
                }
                fc.copied[p.slot].record(&fc.copy)?;
                fc.slot[p.slot].set(Some(l));
                Ok(())
            };
            issue(layer)?;
            // The next layer's columns copy while this one computes.
            if let Some(&next) = st.layers.iter().position(|&x| x == layer).and_then(|i| st.layers.get(i + 1)) {
                issue(next)?;
            }
            dense_ffn(st, gate, up, down, &st.xb2, n, stream)?;
            stream.wait_for(&fc.copied[c.slot])?;
            dense_ffn(st, &c.gate, &c.up, &c.down, &fc.out, n, stream)?;
            fc.used[c.slot].record(stream)?;
        }
        ops::add(st.xb2.as_mut_ptr(), fc.out.as_ptr(), ny, stream)?;
        Ok(())
    }

    fn run_layer(
        &mut self,
        si: usize,
        local: usize,
        layer: usize,
        n: usize,
        cfg: &Config,
    ) -> Result<()> {
        // The previous layer on this device already left this norm in xb (see
        // the end of run_block).
        let norm_first = !(local > 0 && !fused_norms_disabled());
        let next = self.next_norm(si, local);
        let stash = self.states[si].stash.get(local).and_then(|s| s.as_ref()).filter(|_| self.defer);
        if cfg.hc.is_some() {
            return self.run_block_hc(si, &self.model.layers[layer], &self.states[si].states[local], stash, Rows::All,
                layer, n, cfg);
        }
        self.run_block(si, &self.model.layers[layer], &self.states[si].states[local], stash, Rows::All, layer,
            n, cfg, norm_first, next)
    }

    /// One block: token mixing then feed-forward, each with its residual add.
    /// `next` is the norm whose output the final residual add leaves in xb
    /// (the following block's, or the output norm); `None` leaves only x.
    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        si: usize,
        w: &crate::model::LayerWeights,
        state: &LayerState,
        stash: Option<&DeltaStash>,
        rows: Rows,
        layer: usize,
        n: usize,
        cfg: &Config,
        norm_first: bool,
        next: Option<*const std::ffi::c_void>,
    ) -> Result<()> {
        let st = &self.states[si];
        let stream = &st.stream;

        // --- token mixing ---
        if norm_first {
            ops::rmsnorm(
                st.xb.as_mut_ptr(),
                st.x.as_ptr(),
                w.attn_norm.as_ptr(),
                cfg.n_embd,
                n,
                cfg.rms_eps,
                stream,
            )?;
        }

        self.moe_prefetch(si, w, layer, n, cfg)?;

        let kind = match &w.block {
            Block::Attention(_) => "attn",
            Block::Linear(_) => "ssm",
        };
        if ablated(kind) {
            st.xb2.fill_zero(stream)?;
        } else {
            match &w.block {
                Block::Attention(a) => self.run_attention(si, state, layer, a, rows, n, cfg)?,
                Block::Linear(l) => self.run_linear_attention(si, state, stash, layer, l, n, cfg)?,
            }
        }
        let n = match rows {
            Rows::All => n,
            Rows::Last => {
                last_row_first(&st.x, n, cfg.n_embd, stream)?;
                1
            }
            Rows::None => return Ok(()),
        };
        trace_block(st, layer, kind, n, cfg)?;

        // --- feed-forward ---

        if fused_norms_disabled() {
            ops::add(st.x.as_mut_ptr(), st.xb2.as_ptr(), n * cfg.n_embd, stream)?;
            ops::rmsnorm(
                st.xb.as_mut_ptr(),
                st.x.as_ptr(),
                w.ffn_norm.as_ptr(),
                cfg.n_embd,
                n,
                cfg.rms_eps,
                stream,
            )?;
        } else {
            ops::add_rmsnorm(st.xb.as_mut_ptr(), st.x.as_mut_ptr(), st.xb2.as_ptr(),
                w.ffn_norm.as_ptr(), cfg.n_embd, n, cfg.rms_eps, stream)?;
        }

        if ablated("ffn") {
            st.xb2.fill_zero(stream)?;
        } else {
            match &w.ffn {
                FfnWeights::Dense { gate, up, down } if on_cpu(gate) && on_cpu(up) && on_cpu(down)
                    && gate.k == up.k && gate.rows == up.rows && down.k == gate.rows => {
                    cpu_ffn(gate, up, down, &st.xb, &st.xb2, n, &st.q8act, stream)?;
                }
                FfnWeights::Dense { gate, up, down } => match &w.ffn_cpu {
                    None => dense_ffn(st, gate, up, down, &st.xb2, n, stream)?,
                    Some(c) => self.split_ffn(st, layer, (gate, up, down), c, n, cfg)?,
                },
                FfnWeights::Moe {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared,
                } => self
                    .run_moe(si, layer, router, gate_exps, up_exps, down_exps, shared.as_ref(), n, cfg)?,
            }
        }
        trace_block(st, layer, "ffn", n, cfg)?;
        // The residual add, fused with whichever norm reads x next: the next
        // layer's on this device, or the output norm after the last layer.
        // Across devices x moves first, so the add stays plain.
        match next {
            Some(norm) if !fused_norms_disabled() => ops::add_rmsnorm(st.xb.as_mut_ptr(),
                st.x.as_mut_ptr(), st.xb2.as_ptr(), norm, cfg.n_embd, n, cfg.rms_eps, stream)?,
            _ => ops::add(st.x.as_mut_ptr(), st.xb2.as_ptr(), n * cfg.n_embd, stream)?,
        }

        Ok(())
    }

    /// One block of a hyper-connection model: PLE where the layer has it, then
    /// mix -> token mixer -> combine, mix -> feed-forward -> combine. The
    /// mixers read xb and write xb2 as in [`Self::run_block`].
    #[allow(clippy::too_many_arguments)]
    fn run_block_hc(
        &self,
        si: usize,
        w: &crate::model::LayerWeights,
        state: &LayerState,
        stash: Option<&DeltaStash>,
        rows: Rows,
        layer: usize,
        n: usize,
        cfg: &Config,
    ) -> Result<()> {
        let st = &self.states[si];
        let streams = cfg.hc.as_ref().map_or(1, |h| h.count);
        let h = st.hc.as_ref().ok_or_else(|| CoreError::Other("hyper-connection model without its scratch".into()))?;
        let (mix_attn, mix_ffn) = w.hc.as_ref().ok_or_else(|| CoreError::Other(format!(
            "layer {layer} has no hyper-connection weights; the file is incomplete")))?;

        if let Some(p) = &w.ple {
            self.hc_settle(si, cfg)?;
            self.run_ple(si, p, n, cfg)?;
        }

        let mixed = self.hc_mix(si, mix_attn, false, n, cfg)?;
        match &w.block {
            Block::Attention(a) => self.run_attention(si, state, layer, a, rows, n, cfg)?,
            Block::Linear(l) => self.run_linear_attention(si, state, stash, layer, l, n, cfg)?,
        }
        let n = match rows {
            Rows::All => n,
            Rows::Last => {
                last_row_first(&st.x, n, streams * cfg.n_embd, &st.stream)?;
                last_row_first(&h.inject, n, if mixed == Mixed::Whole { streams } else { streams * streams }, &st.stream)?;
                1
            }
            Rows::None => return Ok(()),
        };
        trace_block(st, layer, "mixer", n, cfg)?;
        self.hc_combine(si, mixed, [std::ptr::null(); 3], n, cfg)?;

        let mixed = self.hc_mix(si, mix_ffn, true, n, cfg)?;
        let mut more = [std::ptr::null(); 3];
        match &w.ffn {
            // The combine adds what the CPU and another GPU answered.
            FfnWeights::Moe { router, gate_exps, up_exps, down_exps, shared }
                if mixed != Mixed::Whole && self.takes_few(si, layer, n) && std::env::var_os("AIRUN_TRACE_LAYERS").is_none() =>
                more = self.run_moe_few(si, layer, router, [gate_exps, up_exps, down_exps], shared.as_ref(), n, cfg)?,
            FfnWeights::Moe { router, gate_exps, up_exps, down_exps, shared } =>
                self.run_moe(si, layer, router, gate_exps, up_exps, down_exps, shared.as_ref(), n, cfg)?,
            FfnWeights::Dense { .. } => return Err(CoreError::Other(
                "a hyper-connection model with a dense feed-forward is not supported yet".into())),
        }
        trace_block(st, layer, "ffn", n, cfg)?;
        self.hc_combine(si, mixed, more, n, cfg)
    }

    /// The combine after a block: its output in xb2, and `more` rows of it
    /// unless the weights are whole, added into every stream of x under the
    /// weights the mix before the block left. A mix of a few tokens leaves it
    /// to the next one: [`Self::hc_settle`] before anything else reads x.
    fn hc_combine(&self, si: usize, mixed: Mixed, more: moe_few::More, n: usize, cfg: &Config) -> Result<()> {
        let st = &self.states[si];
        let h = st.hc.as_ref().ok_or_else(|| CoreError::Other("hyper-connection model without its scratch".into()))?;
        let (streams, d) = (cfg.hc.as_ref().map_or(1, |h| h.count), cfg.n_embd);
        match mixed {
            Mixed::Whole => hc::hc_post(st.x.as_mut_ptr(), st.xb2.as_ptr(), h.inject.as_ptr(), n, streams, d, &st.stream)?,
            Mixed::Shares => hc::hc_post_parts(st.x.as_mut_ptr(), st.xb2.as_ptr(), h.inject.as_ptr(), n, streams, d, more,
                &st.stream)?,
            Mixed::Few { ffn } => h.pending.set(Some(Pending { n, more, ffn })),
        }
        Ok(())
    }

    /// The combine left to the next mix, if any, now.
    fn hc_settle(&self, si: usize, cfg: &Config) -> Result<()> {
        let st = &self.states[si];
        let Some(h) = &st.hc else { return Ok(()) };
        if let Some(p) = h.pending.take() {
            hc::hc_post_parts(st.x.as_mut_ptr(), st.xb2.as_ptr(), h.shares(p.ffn).as_ptr(), p.n,
                cfg.hc.as_ref().map_or(1, |h| h.count), cfg.n_embd, p.more, &st.stream)?;
        }
        Ok(())
    }

    /// Whether `n` tokens go through `mix` in the three launches of
    /// kernels/hc_mix.cu.
    fn hc_mix_few(&self, mix: &crate::model::HcMix, n: usize, cfg: &Config) -> bool {
        let Some(h) = cfg.hc.as_ref().filter(|h| h.count == 4 && n <= HC_MIX_MAX && !hc_fused_disabled()) else {
            return false;
        };
        let q8_0 = |w: &GpuTensor, rows: usize, k: usize| w.kernel_type().0 == 8 && w.rows == rows && w.k == k
            && w.row_bytes == k / 32 * 34 && w.global_scale == 1.0 && w.n_experts <= 1 && !on_cpu(w);
        let wide = h.count * cfg.n_embd;
        !matvec_f32_forced() && q8_0(&mix.down, h.low_rank, wide) && q8_0(&mix.up, wide, h.low_rank)
            && mix.inject.as_ref().is_none_or(|w| w.kernel_type().0 == 30 && w.rows == h.count && w.k == wide
                && w.global_scale == 1.0 && w.n_experts <= 1 && !on_cpu(w))
            && hc::mix_takes(cfg.n_embd, h.low_rank, n,
                [mix.norm.as_ptr(), mix.inject.as_ref().map_or(std::ptr::null(), |w| w.ptr())])
    }

    /// A hyper-connection mix of the streams in x into xb and, when the mix
    /// has them, the stream weights for the combine after the next block
    /// (`ffn`: a feed-forward). First the combine the block before left.
    fn hc_mix(&self, si: usize, mix: &crate::model::HcMix, ffn: bool, n: usize, cfg: &Config) -> Result<Mixed> {
        let st = &self.states[si];
        let stream = &st.stream;
        let hcfg = cfg.hc.ok_or_else(|| CoreError::Other("hyper-connection mix without a config".into()))?;
        let h = st.hc.as_ref().ok_or_else(|| CoreError::Other("hyper-connection model without its scratch".into()))?;
        let d = cfg.n_embd;
        let count = hcfg.count;
        if self.hc_mix_few(mix, n, cfg) && h.pending.get().is_none_or(|p| p.n == n && p.ffn != ffn) {
            let null = std::ptr::null::<std::ffi::c_void>();
            let (b, more, was) = h.pending.take().map_or((null, [null; 3], null),
                |p| (st.xb2.as_ptr(), p.more, h.shares(p.ffn).as_ptr()));
            st.q8act.forget();
            hc::mix(&hc::Mix {
                x: st.x.as_mut_ptr(), b, more, was,
                parts: if mix.inject.is_some() { h.shares(ffn).as_mut_ptr() } else { std::ptr::null_mut() },
                xn: h.xn.as_mut_ptr(), lo: h.lo.as_mut_ptr(), q8: st.q8act.buf.as_mut_ptr().cast(), out: st.xb.as_mut_ptr(),
                gamma: mix.norm.as_ptr(), inject: mix.inject.as_ref().map_or(null, |w| w.ptr()),
                down: mix.down.ptr(), up: mix.up.ptr(),
            }, d, hcfg.low_rank, n, cfg.rms_eps, stream)?;
            st.q8act.valid.set(true);
            st.q8act.mixed.set(true);
            return Ok(Mixed::Few { ffn });
        }
        self.hc_settle(si, cfg)?;
        // A few tokens (decode, verify): the norm also writes the down's
        // quantized input and each stream's share of the inject, and the scale
        // the up's (see rmsnorm_grouped_fused_kernel). Prompts keep the
        // separate launches, where one inject matvec over all the tokens reads
        // its weights once.
        let inject_ok = mix.inject.as_ref().is_none_or(|w| w.kernel_type().0 == 30 && w.rows == count
            && w.k == count * d && w.n_experts <= 1 && !on_cpu(w));
        let inject_ptr = mix.inject.as_ref().map_or(std::ptr::null(), |w| w.ptr());
        if n <= HC_FUSED_MAX && inject_ok && !hc_fused_disabled() && !on_cpu(&mix.down) && !on_cpu(&mix.up)
            && hc::rmsnorm_grouped_fused_takes(d, count, h.xn.as_ptr(), st.x.as_ptr(), mix.norm.as_ptr(), inject_ptr) {
            let q8 = &st.q8act;
            q8.forget();
            let down_q8 = takes_q8(&mix.down, n) && !fp4_prefill(&mix.down, n, q8);
            let parts = if mix.inject.is_some() { h.inject.as_mut_ptr() } else { std::ptr::null_mut() };
            hc::rmsnorm_grouped_fused(h.xn.as_mut_ptr(), if down_q8 { q8.buf.as_mut_ptr() } else { std::ptr::null_mut() },
                parts, st.x.as_ptr(), mix.norm.as_ptr(), inject_ptr, d, n * count, count, cfg.rms_eps, stream)?;
            q8.valid.set(down_q8);
            matvec_reuse(&mix.down, &h.xn, &h.lo, n, q8, stream)?;
            let lo = n * hcfg.low_rank;
            let up_q8 = lo % 32 == 0 && takes_q8(&mix.up, n) && !fp4_prefill(&mix.up, n, q8);
            hc::silu_scale_q8(h.lo.as_mut_ptr(), if up_q8 { q8.buf.as_mut_ptr() } else { std::ptr::null_mut() }, lo,
                1.0 / count as f32, stream)?;
            q8.valid.set(up_q8);
            q8.fp4_valid.set(false);
            q8.host_valid.set(false);
            matvec_reuse(&mix.up, &h.lo, &h.gate, n, q8, stream)?;
            hc::hc_pre(st.xb.as_mut_ptr(), h.xn.as_ptr(), h.gate.as_ptr(), n, count, d, stream)?;
            return Ok(if mix.inject.is_some() { Mixed::Shares } else { Mixed::Whole });
        }
        hc::rmsnorm_grouped(h.xn.as_mut_ptr(), st.x.as_ptr(), mix.norm.as_ptr(), d, n * hcfg.count, hcfg.count,
            cfg.rms_eps, stream)?;
        // inject reads the same xn: before `up` overwrites the quantized
        // activations, so a prompt quantizes the widest input once, not twice
        // (it was ~a fifth of a Qwen4 prefill's quantize launches); with a few
        // tokens the two go in one launch.
        match &mix.inject {
            Some(inject) => matvec_group(&[(&mix.down, &h.lo), (inject, &h.inject)], &h.xn, n, &st.q8act, stream)?,
            None => matvec(&mix.down, &h.xn, &h.lo, n, &st.q8act, stream)?,
        }
        hc::silu_scale(h.lo.as_mut_ptr(), n * hcfg.low_rank, 1.0 / hcfg.count as f32, stream)?;
        matvec(&mix.up, &h.lo, &h.gate, n, &st.q8act, stream)?;
        hc::hc_pre(st.xb.as_mut_ptr(), h.xn.as_ptr(), h.gate.as_ptr(), n, hcfg.count, d, stream)?;
        Ok(Mixed::Whole)
    }

    /// The per-layer n-gram embedding block, in place on x. Its inputs were
    /// staged by [`Self::ple_fill`].
    fn run_ple(&self, si: usize, p: &crate::model::PleWeights, n: usize, cfg: &Config) -> Result<()> {
        let st = &self.states[si];
        let stream = &st.stream;
        let (hcfg, pc) = match (&cfg.hc, &cfg.ple) {
            (Some(h), Some(p)) => (h, p),
            _ => return Err(CoreError::Other("PLE weights without the hc and ple configs".into())),
        };
        let h = st.hc.as_ref().ok_or_else(|| CoreError::Other("hyper-connection model without its scratch".into()))?;
        let ps = h.ple.as_ref().ok_or_else(|| CoreError::Other("the PLE layer's GPU has no PLE scratch".into()))?;
        let (d, nh) = (cfg.n_embd, hcfg.count);
        let value = if self.ple_shared() {
            self.ple_take(ps, n, stream)?;
            ps.key.offset_ptr(n * nh * d)
        } else {
            matvec_group(&[(&p.key, &ps.key), (&p.value, &ps.value)], &ps.emb, n, &st.q8act, stream)?;
            hc::rmsnorm_grouped(ps.key.as_mut_ptr(), ps.key.as_ptr(), p.norm_key.as_ptr(), d, n * nh, nh, cfg.rms_eps, stream)?;
            ps.value.as_ptr()
        };
        hc::rmsnorm_grouped(h.xn.as_mut_ptr(), st.x.as_ptr(), p.norm_query.as_ptr(), d, n * nh, nh, cfg.rms_eps, stream)?;
        hc::ple_gate(ps.gated.as_mut_ptr(), ps.key.as_ptr(), h.xn.as_ptr(), value, n, nh, d, stream)?;
        hc::rmsnorm_grouped(h.gate.as_mut_ptr(), ps.gated.as_ptr(), p.norm_conv.as_ptr(), d, n * nh, nh, cfg.rms_eps, stream)?;
        match self.mixed.as_deref() {
            // Rows of different slots: each convolves over its own slot's history.
            // A batched verify (`t` tokens a row) leaves each history for
            // commit_rows, which advances it over the row's accepted tokens.
            Some(rows) => {
                if self.mixed_head {
                    return Err(CoreError::Other(
                        "the MTP head has no PLE layer; this is a bug".into()));
                }
                let (ch, t) = (nh * d, self.mixed_t);
                for (b, &slot) in rows.iter().enumerate() {
                    let hist = if slot == self.active_slot { ps.hist.as_mut_ptr() } else {
                        self.slots[slot].ple_hist.as_ref()
                            .ok_or_else(|| CoreError::Other(format!("slot {slot} has no PLE history")))?.as_mut_ptr()
                    };
                    let at = b * t * ch;
                    hc::ple_conv(st.x.offset_ptr(at), ps.gated.offset_ptr(at), h.gate.offset_ptr(at),
                        hist, ps.hist_scratch.as_mut_ptr(), p.conv.as_ptr(), t, ch, pc.conv_kernel, pc.ngram,
                        !self.defer, stream)?;
                }
                if self.defer {
                    let stash = self.spec.as_ref().and_then(|s| s.ple_stash.as_ref()).ok_or_else(|| CoreError::Other(
                        "a speculative verify without the PLE stash; this is a bug".into()))?;
                    copy_rows(stash, &h.gate, n * ch, stream)?;
                }
            }
            // A speculative verify leaves the history for the commit, which
            // advances it over the accepted rows (spec::commit_device).
            None => {
                hc::ple_conv(st.x.as_mut_ptr(), ps.gated.as_ptr(), h.gate.as_ptr(), ps.hist.as_mut_ptr(),
                    ps.hist_scratch.as_mut_ptr(), p.conv.as_ptr(), n, nh * d, pc.conv_kernel, pc.ngram, !self.defer,
                    stream)?;
                if self.defer {
                    let stash = self.spec.as_ref().and_then(|s| s.ple_stash.as_ref()).ok_or_else(|| CoreError::Other(
                        "a speculative verify without the PLE stash; this is a bug".into()))?;
                    copy_rows(stash, &h.gate, n * nh * d, stream)?;
                }
            }
        }
        Ok(())
    }

    /// Hashes each token of the batch with its predecessors (from the batch
    /// and the history) into PLE table rows and decodes them on the host into
    /// the PLE layer's pinned staging.
    fn ple_fill(&self, token_ids: &[i32]) -> Result<()> {
        self.ple_fill_after(&[], token_ids)
    }

    /// [`Self::ple_fill`] for a batch that `before`, tokens of the active
    /// slot not yet in its history, precede: a layer-by-layer pass fills each
    /// batch's rows before the history has the batches ahead of it.
    fn ple_fill_after(&self, before: &[u32], token_ids: &[i32]) -> Result<()> {
        let (Some(pc), Some(table)) = (&self.model.config.ple, &self.model.ple_table) else { return Ok(()) };
        let Some(st) = self.states.iter().find(|s| s.layers.contains(&pc.layer)) else { return Ok(()) };
        let ps = st.hc.as_ref().and_then(|h| h.ple.as_ref())
            .ok_or_else(|| CoreError::Other("the PLE layer's GPU has no PLE scratch".into()))?;
        let rows = self.ple_rows(pc, before, token_ids);
        let mut host = ps.emb_host.borrow_mut();
        let mut staged = ps.staged.borrow_mut();
        let (nh, hd) = (pc.n_heads(), pc.head_dim);
        // Tokens whose rows the staging does not already hold.
        let fresh: Vec<usize> = (0..rows.len() / nh)
            .filter(|&i| staged.get(i * nh..(i + 1) * nh) != Some(&rows[i * nh..(i + 1) * nh]))
            .collect();
        let t = std::time::Instant::now();
        if fresh.len() == rows.len() / nh {
            // Written in place: until it succeeds the staging holds no known rows.
            staged.clear();
            table.gather(&rows, &mut host.as_mut_slice()[..rows.len() * hd])?;
        } else if !fresh.is_empty() {
            let want: Vec<u64> = fresh.iter().flat_map(|&i| rows[i * nh..(i + 1) * nh].iter().copied()).collect();
            let mut got = vec![0f32; want.len() * hd];
            table.gather(&want, &mut got)?;
            let per = nh * hd;
            for (j, &i) in fresh.iter().enumerate() {
                host.as_mut_slice()[i * per..(i + 1) * per].copy_from_slice(&got[j * per..(j + 1) * per]);
            }
        }
        if staged.len() < rows.len() {
            staged.resize(rows.len(), u64::MAX);
        }
        staged[..rows.len()].copy_from_slice(&rows);
        self.ple_read.set(self.ple_read.get() + t.elapsed());
        if std::env::var("AIRUN_PLE_TIMING").is_ok() && (rows.len() > 64 || !fresh.is_empty()) {
            eprintln!("PLE gather: {} of {} rows in {:.2} ms", fresh.len() * nh, rows.len(),
                t.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
    }

    /// The PLE table's rows for `token_ids` after `before` ([`Self::ple_fill_after`]),
    /// `n_heads` a token.
    fn ple_rows(&self, pc: &crate::config::PleConfig, before: &[u32], token_ids: &[i32]) -> Vec<u64> {
        let keep = pc.ngram - 1;
        let mut rows = Vec::with_capacity(token_ids.len() * pc.n_heads());
        // decode_rows: row b continues slot rows[b]'s history, not the active one's.
        let owners: Vec<usize> = match self.mixed.as_deref() {
            Some(slots) if !self.mixed_head => slots.to_vec(),
            _ => vec![self.active_slot],
        };
        let per = token_ids.len() / owners.len();
        for (b, &slot) in owners.iter().enumerate() {
            let history = self.slot_history(slot);
            // The last `keep` tokens before the batch: of `before`, and of the
            // history for what `before` lacks.
            let own = before.len().min(keep);
            let mut seq: Vec<u32> = history[history.len().saturating_sub(keep - own)..].to_vec();
            seq.extend_from_slice(&before[before.len() - own..]);
            let prefix = seq.len();
            seq.extend(token_ids[b * per..(b + 1) * per].iter().map(|&t| t as u32));
            for i in 0..per {
                pc.rows(&seq[..prefix + i + 1], &mut rows);
            }
        }
        rows
    }

    /// Has the drive start on the PLE rows of `token_ids[from..]`, which
    /// [`Self::ple_fill_after`] will want.
    fn ple_ask(&self, before: &[u32], token_ids: &[i32], from: usize) {
        if let (Some(pc), Some(table)) = (&self.model.config.ple, &self.model.ple_table) {
            table.read_ahead(&self.ple_rows(pc, before, token_ids)[from * pc.n_heads()..]);
        }
    }

    /// Queues the upload of `n` staged PLE rows on shard `si`.
    fn ple_upload(&self, si: usize, n: usize, record_event: bool) -> Result<()> {
        let (Some(pc), st) = (&self.model.config.ple, &self.states[si]) else { return Ok(()) };
        let ps = st.hc.as_ref().and_then(|h| h.ple.as_ref())
            .ok_or_else(|| CoreError::Other("the PLE layer's GPU has no PLE scratch".into()))?;
        let host = ps.emb_host.borrow();
        let floats = n * pc.n_heads() * pc.head_dim;
        // A prompt chunk's rows through EarlyInputs, guarded by `uploaded` too.
        if let Some((e, (next, free))) = st.hand.as_ref().and_then(|h| h.early.as_ref())
            .and_then(|e| e.ple.as_ref().map(|b| (e, b))).filter(|_| record_event && n >= HANDOFF_STAGE_MIN) {
            e.stream.wait_for(free)?;
            next.copy_from_host_at(0, &host.as_slice()[..floats], &e.stream)?;
            ps.uploaded.record(&e.stream)?;
            st.stream.wait_for(&ps.uploaded)?;
            airun_cuda::copy_d2d(ps.emb.as_mut_ptr(), next.as_ptr(), floats * std::mem::size_of::<f32>(), &st.stream)?;
            free.record(&st.stream)?;
            return Ok(());
        }
        ps.emb.copy_from_host_at(0, &host.as_slice()[..floats], &st.stream)?;
        // The staging guard is a CUDA event the batch path host-synchronizes
        // on before refilling the pinned rows. Recording it inside the decode
        // graph capture leaves the event graph-owned, and the next batch
        // prefill's cudaEventSynchronize on it faults the whole context (a
        // sticky cudaErrorInvalidValue that kills every later request). The
        // graph path guards the pinned buffer with a full stream sync instead,
        // so it skips the record.
        if record_event {
            ps.uploaded.record(&st.stream)?;
        }
        Ok(())
    }

    /// The norm applied to x right after layer `local` of shard `si`, when it
    /// runs on the same device: the next layer's attention norm, or the output
    /// norm after the model's last layer.
    fn next_norm(&self, si: usize, local: usize) -> Option<*const std::ffi::c_void> {
        let layers = &self.states[si].layers;
        if local + 1 < layers.len() {
            Some(self.model.layers[layers[local + 1]].attn_norm.as_ptr())
        } else if si + 1 == self.states.len() {
            Some(self.model.output_norm.as_ptr())
        } else {
            None
        }
    }

    /// The indexer keys of xb's `n` rows into their layer's cache. Raw keys
    /// wait in the ring; blocks they complete are pooled, normed and rotated
    /// -- the order llama.cpp applies them in.
    #[allow(clippy::too_many_arguments)]
    fn qsa_store(&self, st: &DeviceState, qc: &QsaCache, iw: &crate::model::IndexerWeights, qs: &QsaScratch,
        ix: &crate::config::IndexerConfig, n: usize, cfg: &Config, stream: &Stream) -> Result<()> {
        let pos = st.positions.as_ptr();
        matvec_reuse(&iw.k, &st.xb, &qs.k, n, &st.q8act, stream)?;
        qsa::store(qc.ring.as_mut_ptr(), qs.k.as_ptr(), pos, n, ix.dim, qc.ring_len, stream)?;
        Ok(qsa::pool(qc.pooled.as_mut_ptr(), qc.ring.as_ptr(), iw.k_norm.as_ptr(), pos, n, ix.dim, qc.ratio,
            qc.ring_len, self.ctx / qc.ratio, cfg.rms_eps, cfg.rope_dim, cfg.rope, stream)?)
    }

    /// The keys and values of xb's `n` rows into the cache `kv`, and the
    /// indexer's keys of a sparse layer: what an attention block leaves behind
    /// for later tokens, without its output.
    fn store_keys(&self, si: usize, kv: &LayerState, a: &crate::model::AttentionWeights, n: usize, cfg: &Config)
        -> Result<()> {
        let st = &self.states[si];
        let (stream, pos) = (&st.stream, st.positions.as_ptr());
        let LayerState::Kv { k: kc, v: vc, qsa } = kv else {
            return Err(CoreError::Other("an attention layer was given a recurrent state".into()));
        };
        matvec_group(&[(&a.k, &st.k), (&a.v, &st.v)], &st.xb, n, &st.q8act, stream)?;
        let rope_dim = if std::env::var("AIRUN_ROPE_FULL").is_ok() { cfg.head_dim } else { cfg.rope_dim };
        let rope = std::env::var("AIRUN_ROPE_OFF").is_err()
            .then(|| (rope_dim, self.rope_for(si, cfg), std::env::var("AIRUN_ROPE_INTERLEAVED").is_ok()));
        let (kp, vp) = self.kv_stage_in(st, kc, vc, pos, n)?;
        let null = std::ptr::null::<std::ffi::c_void>();
        ops::qk_norm_rope_store(std::ptr::null_mut(), None, st.k.as_ptr(), st.v.as_ptr(), null,
            a.k_norm.as_ref().map_or(null, |w| w.as_ptr()), kp, vp, pos, n, 0, cfg.n_head_kv, cfg.head_dim, self.ctx,
            cfg.rms_eps, rope, cfg.kv_type, stream)?;
        self.kv_stage_out(st, kc, vc, pos, n)?;
        if let (Some(qc), Some(iw), Some(qs), Some(ix)) = (qsa, &a.indexer, &st.qsa, &cfg.indexer) {
            self.qsa_store(st, qc, iw, qs, ix, n, cfg, stream)?;
        }
        Ok(())
    }

    /// [`Self::qsa_store`], unless `stored`, and [`Self::qsa_select`] for a few
    /// tokens: what the index takes from their rows in one launch, where that
    /// kernel takes them.
    #[allow(clippy::too_many_arguments)]
    fn qsa_find(&self, st: &DeviceState, qc: &QsaCache, iw: &crate::model::IndexerWeights, qs: &QsaScratch,
        ix: &crate::config::IndexerConfig, layer: usize, n: usize, cfg: &Config, lists: bool, stored: bool,
        stream: &Stream) -> Result<()> {
        let bf16 = |w: &GpuTensor| w.ty == airun_gguf::GgmlType::BF16 && !on_cpu(w) && w.global_scale == 1.0
            && w.row_bytes == 2 * w.k && w.k == iw.q.k && w.data.device() == stream.device();
        let share = self.index_shared(layer, n).filter(|_| lists && self.defer && self.mixed.is_none());
        if !(bf16(&iw.q) && bf16(&iw.k) && qsa::Inputs::takes(n, ix.heads, ix.dim, iw.q.k, qc.ratio, qc.ring_len, cfg.rope_dim)
            && (share.is_none() || !stored)) {
            if !stored {
                self.qsa_store(st, qc, iw, qs, ix, n, cfg, stream)?;
            }
            return self.qsa_select(st, qc, iw, qs, ix, layer, n, cfg.rope_dim, cfg, lists, stream);
        }
        let ask = share.map(|(p, ixs, _)| p.index_area(ixs, stream.device())).transpose()?;
        qsa::Inputs {
            wq: iw.q.ptr(),
            wk: if stored { std::ptr::null() } else { iw.k.ptr() },
            q_norm: iw.q_norm.as_ptr(),
            k_norm: iw.k_norm.as_ptr(),
            x: st.xb.as_ptr(),
            pos: st.positions.as_ptr(),
            q: if ask.is_some() { std::ptr::null_mut() } else { qs.q.as_mut_ptr() },
            ring: qc.ring.as_mut_ptr(),
            pooled: qc.pooled.as_mut_ptr(),
            counts: share.map_or(&qs.counts, |(_, ixs, _)| ixs.counted()).as_mut_ptr(),
            ask: ask.unwrap_or(std::ptr::null_mut()),
            n: n as i32,
            heads: ix.heads as i32,
            k: iw.q.k as i32,
            ratio: qc.ratio as i32,
            ring_len: qc.ring_len as i32,
            max_blocks: (self.ctx / qc.ratio) as i32,
            rope_dim: cfg.rope_dim as i32,
            eps: cfg.rms_eps,
            rope: cfg.rope,
        }.run(stream)?;
        match share {
            Some(share) => self.index_told(share, qs, st.positions.as_ptr(), n, stream),
            None => self.qsa_pick(st, qc, qs, ix, n, lists, stream),
        }
    }

    /// The QSA indexer of one sparse attention layer for the batch's n tokens:
    /// updates the layer's key cache, then selects the cells every query sees
    /// into `qs.list` (one token) or the rows of `qs.mask`: bits, or with
    /// `lists` each query's cell list.
    #[allow(clippy::too_many_arguments)]
    fn qsa_select(
        &self,
        st: &DeviceState,
        qc: &QsaCache,
        iw: &crate::model::IndexerWeights,
        qs: &QsaScratch,
        ix: &crate::config::IndexerConfig,
        layer: usize,
        n: usize,
        rope_dim: usize,
        cfg: &Config,
        lists: bool,
        stream: &Stream,
    ) -> Result<()> {
        let pos = st.positions.as_ptr();
        // The indexer reads the same normalized input as q, k and v.
        matvec_reuse(&iw.q, &st.xb, &qs.q, n, &st.q8act, stream)?;
        ops::rmsnorm(qs.q.as_mut_ptr(), qs.q.as_ptr(), iw.q_norm.as_ptr(), ix.dim, n * ix.heads, cfg.rms_eps,
            stream)?;
        ops::rope(qs.q.as_mut_ptr(), pos, n, ix.heads, ix.dim, rope_dim, cfg.rope, false, stream)?;
        if let Some(share) = self.index_shared(layer, n).filter(|_| lists && self.defer && self.mixed.is_none()) {
            return self.index_ask(share, qc, qs, pos, n, stream);
        }
        self.qsa_pick(st, qc, qs, ix, n, lists, stream)
    }

    /// [`Self::qsa_select`] once the queries are in `qs.q`.
    #[allow(clippy::too_many_arguments)]
    fn qsa_pick(&self, st: &DeviceState, qc: &QsaCache, qs: &QsaScratch, ix: &crate::config::IndexerConfig, n: usize,
        lists: bool, stream: &Stream) -> Result<()> {
        let (pos, width) = (st.positions.as_ptr(), ix.width(qc.ratio));
        let max_blocks = self.ctx / qc.ratio;
        for t0 in (0..n).step_by(QSA_GROUP) {
            let g = QSA_GROUP.min(n - t0);
            qsa::score(qs.scores.as_mut_ptr(), qs.stride, qs.q.as_ptr(), qc.pooled.as_ptr(), pos, t0, g,
                ix.heads, ix.dim, qc.ratio, width, max_blocks, false, stream)?;
            let (list, list_stride, mask) = if n == 1 {
                (qs.list.as_mut_ptr(), 0, std::ptr::null_mut())
            } else if lists {
                (qs.mask.offset_ptr(t0 * qs.words), qs.words, std::ptr::null_mut())
            } else {
                (std::ptr::null_mut(), 0, qs.mask.as_mut_ptr())
            };
            qsa::select(qs.scores.as_ptr(), qs.stride, pos, t0, g, qc.ratio, width, list, list_stride, mask,
                qs.words, stream)?;
        }
        Ok(())
    }

    /// Softmax attention, optionally with a per-head sigmoid output gate.
    /// For a layer whose KV cache stays in RAM: copies the cells this pass
    /// reads into the shard's stage and returns the stage's (K, V), which the
    /// cache write and the attention then use. A cache in VRAM is returned
    /// as it is.
    fn kv_stage_in(&self, st: &DeviceState, kc: &DeviceBuffer<u8>, vc: &DeviceBuffer<u8>,
                   positions: *const std::ffi::c_void, n: usize)
        -> Result<(*mut std::ffi::c_void, *mut std::ffi::c_void)> {
        if !kc.is_in_ram() {
            return Ok((kc.as_mut_ptr(), vc.as_mut_ptr()));
        }
        let cfg = &self.model.config;
        let (sk, sv) = st.kv_stage.as_ref().ok_or_else(|| CoreError::Other(
            "a KV cache in RAM on a GPU without a stage; restart with --alloc gpu and report this".into()))?;
        let row = cfg.kv_type.row_bytes(cfg.head_dim);
        for (stage, cache) in [(sk, kc), (sv, vc)] {
            ops::kv_stage(stage.as_mut_ptr(), cache.as_ptr(), positions, n, cfg.n_head_kv, self.ctx, row,
                true, &st.stream)?;
        }
        Ok((sk.as_mut_ptr(), sv.as_mut_ptr()))
    }

    /// Writes the cells this pass stored in the stage back to a KV cache in
    /// RAM (see [`Self::kv_stage_in`]); nothing for one in VRAM.
    fn kv_stage_out(&self, st: &DeviceState, kc: &DeviceBuffer<u8>, vc: &DeviceBuffer<u8>,
                    positions: *const std::ffi::c_void, n: usize) -> Result<()> {
        let Some((sk, sv)) = st.kv_stage.as_ref().filter(|_| kc.is_in_ram()) else { return Ok(()) };
        let cfg = &self.model.config;
        let row = cfg.kv_type.row_bytes(cfg.head_dim);
        for (stage, cache) in [(sk, kc), (sv, vc)] {
            ops::kv_stage(cache.as_mut_ptr(), stage.as_ptr(), positions, n, cfg.n_head_kv, self.ctx, row,
                false, &st.stream)?;
        }
        Ok(())
    }

    fn run_attention(
        &self,
        si: usize,
        kv_state: &LayerState,
        layer: usize,
        a: &crate::model::AttentionWeights,
        rows: Rows,
        n: usize,
        cfg: &Config,
    ) -> Result<()> {
        let st = &self.states[si];
        let stream = &st.stream;

        // The keys and values of every token first, then the last one's query
        // alone, if anything.
        let stored = rows != Rows::All;
        if stored {
            self.store_keys(si, kv_state, a, n, cfg)?;
            if rows == Rows::None {
                return Ok(());
            }
            last_row_first(&st.xb, n, cfg.n_embd, stream)?;
            last_row_first(&st.positions, n, 1, stream)?;
        }
        let n = if stored { 1 } else { n };

        // Decode runs q, k and v as one launch (same f32 kernel, same result).
        // matvec3 writes q, k and v with no epilogue, so a global scale
        // (NVFP4 sidecar) sends them through matvec, which applies it.
        let fused_qkv = n == 1 && !stored && !cfg.attn_output_gate && !on_cpu(&a.q) && same_shape(&[&a.q, &a.k, &a.v])
            && !q8_decode(&a.q) && [&a.q, &a.k, &a.v].iter().all(|t| t.global_scale == 1.0);
        let window = attention_window(cfg);
        // QSA: the cells each query attends to, as a list for decode and for
        // qsa::attention, else a mask; None attends densely. Batches take
        // lists below QSA_LIST_MIN_TOKENS, and from it once the context before
        // them outgrows the budget.
        let index = match (kv_state, &a.indexer, &st.qsa, &cfg.indexer) {
            (LayerState::Kv { qsa: Some(qc), .. }, Some(iw), Some(qs), Some(ix)) if self.mixed.is_none() =>
                Some((qc, iw, qs, ix, n > 1 && (n < QSA_LIST_MIN_TOKENS || self.n_past >= 2 * ix.width(qc.ratio))
                    && window == 0 && qsa::attention_ok(cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.kv_type))),
            _ => None,
        };
        // For a few tokens it is found beside the queries' product, which is
        // as long: the context's index keys, 15 MB 231k tokens in, take ~60 us
        // to score and rank on an RTX 5060 Ti.
        let float = |w: &GpuTensor| !on_cpu(w) && !takes_q8(w, n);
        let beside = index.as_ref().is_some_and(|(_, iw, qs, ..)| n <= 8 && n <= qs.rows
            && float(&iw.q) && (stored || float(&iw.k)));
        if let (true, Some((qc, iw, qs, ix, lists))) = (beside, &index) {
            st.fork.record(stream)?;
            st.ahead.wait_for(&st.fork)?;
            self.qsa_find(st, qc, iw, qs, ix, layer, n, cfg, *lists, stored, &st.ahead)?;
            st.join.record(&st.ahead)?;
        }
        // The q projection's own layout, each head's gate behind its query,
        // when the kernels after it read them from there: (query, gate).
        let mut wide: Option<(*const std::ffi::c_void, *const std::ffi::c_void)> = None;
        if cfg.attn_output_gate {
            // The q projection packs a gate next to each head's queries; they
            // interleave per head rather than sitting in two blocks.
            let h = st.hybrid.as_ref().ok_or_else(|| {
                CoreError::Other("gated attention needs the hybrid scratch buffers".into())
            })?;
            st.q8act.start_block();
            if !stored && gated_queries(a, n, &st.q8act) {
                // One launch for the queries, k, v and the gate.
                let run = cfg.head_dim;
                let rows = a.q.rows / 2;
                // SAFETY: the gate's first run, inside the matrix.
                let gate = unsafe { a.q.ptr().cast::<u8>().add(run * a.q.row_bytes) };
                let mats = [wide_mat(&a.q, a.q.ptr(), st.q.as_mut_ptr().cast(), rows, run),
                    wide_mat(&a.k, a.k.ptr(), st.k.as_mut_ptr().cast(), a.k.rows, 0),
                    wide_mat(&a.v, a.v.ptr(), st.v.as_mut_ptr().cast(), a.v.rows, 0),
                    wide_mat(&a.q, gate.cast(), h.attn_gate.as_mut_ptr().cast(), rows, run)];
                launch_group(&[&a.q, &a.k, &a.v, &a.q], &mats, &st.xb, n, &st.q8act, stream)?;
            } else {
                // k and v read the same xb: one launch where the types allow.
                let qkv = [(&a.q, &h.q_wide), (&a.k, &st.k), (&a.v, &st.v)];
                matvec_group_reuse(if stored { &qkv[..1] } else { &qkv }, &st.xb, n, &st.q8act, stream)?;
                // AIRUN_ATTN_GATE_BLOCKED=1 selects the [all q][all gate] layout,
                // for files whose converter reordered the projection.
                let interleaved = std::env::var("AIRUN_ATTN_GATE_BLOCKED").is_err();
                // Which half of each head's slice is the query and which is the
                // gate is pure convention -- both halves are head_dim wide, so a
                // converter that emitted them the other way round looks identical.
                // AIRUN_ATTN_GATE_FIRST=1 reads the gate out of the first half.
                let gate_first = std::env::var("AIRUN_ATTN_GATE_FIRST").is_ok();
                let (q_dst, gate_dst) = if gate_first {
                    (h.attn_gate.as_mut_ptr(), st.q.as_mut_ptr())
                } else {
                    (st.q.as_mut_ptr(), h.attn_gate.as_mut_ptr())
                };
                if interleaved && !gate_first && !stored && self.mixed.is_none() && !fused_prologue_disabled()
                    && gated_q8(a, n, cfg, &st.q8act) {
                    wide = Some((h.q_wide.as_ptr(), h.q_wide.offset_ptr(cfg.head_dim)));
                } else {
                    hybrid::split_head_gate(
                        h.q_wide.as_ptr(),
                        q_dst,
                        gate_dst,
                        n,
                        cfg.n_head,
                        cfg.head_dim,
                        interleaved,
                        stream,
                    )?;
                }
            }
        } else if fused_qkv {
            // Decode: q, k and v in one launch. k and v alone are grids too
            // small to keep DRAM busy (see matvec3_kernel).
            ops::matvec3(
                a.q.kernel_type(),
                [a.q.ptr(), a.k.ptr(), a.v.ptr()],
                st.xb.as_ptr(),
                [st.q.as_mut_ptr(), st.k.as_mut_ptr(), st.v.as_mut_ptr()],
                a.q.k,
                [a.q.rows, a.k.rows, a.v.rows],
                a.q.row_bytes,
                stream,
            )?;
        } else {
            let qkv = [(&a.q, &st.q), (&a.k, &st.k), (&a.v, &st.v)];
            matvec_group(if stored { &qkv[..1] } else { &qkv }, &st.xb, n, &st.q8act, stream)?;
        }

        // Partial rotary: `rope_dim` may be a fraction of `head_dim`, leaving the
        // tail of each head unrotated. AIRUN_ROPE_FULL=1 rotates the whole head
        // instead, for files whose metadata understates the rotary width.
        let rope_dim = if std::env::var("AIRUN_ROPE_FULL").is_ok() {
            cfg.head_dim
        } else {
            cfg.rope_dim
        };
        // AIRUN_ROPE_INTERLEAVED=1 pairs (2i, 2i+1) instead of (i, i + dim/2).
        let rope_interleaved = std::env::var("AIRUN_ROPE_INTERLEAVED").is_ok();
        // AIRUN_ROPE_OFF=1 removes position entirely. Its cost measures how much
        // the attention layers actually use position: a model that barely
        // notices is not attending the way it was trained to.
        let rope_off = std::env::var("AIRUN_ROPE_OFF").is_ok();

        let LayerState::Kv { k: kc, v: vc, qsa: qsa_cache } = kv_state else {
            return Err(CoreError::Other(
                "an attention layer was given a recurrent state".into(),
            ));
        };

        if let Some(rows) = self.mixed.as_deref() {
            // Rows of `t` tokens, one row per conversation: each row's cache
            // write and attention against its own slot's cache (or, for the
            // head's rows, its slot's head cache), the projections around them
            // batched.
            let t = self.mixed_t;
            let local = if self.mixed_head { 0 } else {
                self.states[si].layers.iter().position(|&l| l == layer)
                    .ok_or_else(|| CoreError::Other("a mixed decode reached a layer its shard does not hold".into()))?
            };
            let null = std::ptr::null::<std::ffi::c_void>();
            let (qw, kw) = (cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim);
            let window = std::env::var("AIRUN_ATTN_WINDOW").ok()
                .and_then(|v| v.parse().ok()).unwrap_or(cfg.sliding_window);
            // QSA (qwen4exp): each row's indexer keys go to its own slot's
            // cache and select that row's cells, so the attention runs row by
            // row from the cell list. The projections are batched here, while
            // the activations quantized for q, k and v are still in q8act.
            let mut any = false;
            for &s in rows.iter() {
                let state = if self.mixed_head { self.head_kv(s)? } else { self.slot_state(s, si, local) };
                any |= matches!(state, LayerState::Kv { qsa: Some(_), .. });
            }
            let indexer = match (&a.indexer, &st.qsa, &cfg.indexer) {
                (Some(iw), Some(qs), Some(ix)) if any && rows.len() * t <= qs.rows => Some((iw, qs, ix)),
                _ => None,
            };
            if let Some((iw, qs, ix)) = indexer {
                let n = rows.len() * t;
                matvec_reuse(&iw.q, &st.xb, &qs.q, n, &st.q8act, stream)?;
                matvec_reuse(&iw.k, &st.xb, &qs.k, n, &st.q8act, stream)?;
                ops::rmsnorm(qs.q.as_mut_ptr(), qs.q.as_ptr(), iw.q_norm.as_ptr(), ix.dim, n * ix.heads,
                    cfg.rms_eps, stream)?;
                ops::rope(qs.q.as_mut_ptr(), st.positions.as_ptr(), n, ix.heads, ix.dim, cfg.rope_dim, cfg.rope,
                    false, stream)?;
            }
            // Every row's attention in one launch when the kernel takes the shape
            // (and the caches are in VRAM: one in RAM goes through the stage).
            let batched = self.rows_tab_at(si, local)
                .filter(|_| indexer.is_none())
                .filter(|_| t == 1 && !self.mixed_head)
                .filter(|_| ops::attention_split_rows_ok(cfg.n_head, cfg.n_head_kv, cfg.head_dim))
                .filter(|_| rows.iter().all(|&slot| !matches!(self.slot_state(slot, si, local),
                    LayerState::Kv { k, .. } if k.is_in_ram())))
                .zip(st.rows_partial.as_ref());
            for (b, &slot) in rows.iter().enumerate() {
                let state = if self.mixed_head { self.head_kv(slot)? } else { self.slot_state(slot, si, local) };
                let LayerState::Kv { k: kc, v: vc, qsa: row_qsa } = state else {
                    return Err(CoreError::Other("an attention layer was given a recurrent state".into()));
                };
                let at = b * t;
                let pos = st.positions.offset_ptr(at);
                let (kp, vp) = self.kv_stage_in(st, kc, vc, pos, t)?;
                // The rotation position comes from this row of mpos (all three
                // axes equal: text), so each slot keeps its own image shift.
                let rope = cfg.rope.positioned(0, Some((st.mpos.as_ptr() as u64 + 4 * at as u64, rows.len() * t)));
                ops::qk_norm_rope_store(
                    st.q.offset_ptr(at * qw), None, st.k.offset_ptr(at * kw), st.v.offset_ptr(at * kw),
                    a.q_norm.as_ref().map_or(null, |w| w.as_ptr()),
                    a.k_norm.as_ref().map_or(null, |w| w.as_ptr()),
                    kp, vp, pos,
                    t, cfg.n_head, cfg.n_head_kv, cfg.head_dim, self.ctx, cfg.rms_eps,
                    (!rope_off).then_some((rope_dim, rope, rope_interleaved)),
                    cfg.kv_type, stream,
                )?;
                self.kv_stage_out(st, kc, vc, pos, t)?;
                // This row's QSA cells, as in qsa_select: a list for one
                // token, a list a query (or mask rows) at the row's queries for
                // a verify's t. Keys of drafts the verify rejects sit in the
                // ring until the accepted tokens' keys overwrite them, as in a
                // lone verify.
                let list = match (indexer, row_qsa) {
                    (Some((iw, qs, ix)), Some(qc)) => {
                        let width = ix.width(qc.ratio);
                        qsa::store(qc.ring.as_mut_ptr(), qs.k.offset_ptr(at * ix.dim), pos, t, ix.dim, qc.ring_len,
                            stream)?;
                        qsa::pool(qc.pooled.as_mut_ptr(), qc.ring.as_ptr(), iw.k_norm.as_ptr(), pos, t, ix.dim,
                            qc.ratio, qc.ring_len, self.ctx / qc.ratio, cfg.rms_eps, cfg.rope_dim, cfg.rope, stream)?;
                        qsa::score(qs.scores.as_mut_ptr(), qs.stride, qs.q.as_ptr(), qc.pooled.as_ptr(),
                            st.positions.as_ptr(), at, t, ix.heads, ix.dim, qc.ratio, width, self.ctx / qc.ratio,
                            false, stream)?;
                        let sparse_ok = window == 0
                            && qsa::attention_ok(cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.kv_type);
                        if t == 1 {
                            qsa::select(qs.scores.as_ptr(), qs.stride, st.positions.as_ptr(), at, 1, qc.ratio,
                                width, qs.list.as_mut_ptr(), 0, std::ptr::null_mut(), qs.words, stream)?;
                            if sparse_ok {
                                qsa::attention(st.attn.offset_ptr(at * qw), st.q.offset_ptr(at * qw), kp, vp,
                                    qs.list.as_ptr(), qs.list.len(), 1, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                                    self.ctx, cfg.attn_scale(), cfg.kv_type, Some(&st.attn_partial), stream)?;
                                continue;
                            }
                            qs.list.as_ptr()
                        } else if sparse_ok {
                            let lists = qs.mask.offset_ptr(at * qs.words);
                            qsa::select(qs.scores.as_ptr(), qs.stride, st.positions.as_ptr(), at, t, qc.ratio,
                                width, lists, qs.words, std::ptr::null_mut(), qs.words, stream)?;
                            qsa::attention(st.attn.offset_ptr(at * qw), st.q.offset_ptr(at * qw), kp, vp, lists,
                                qs.words, t, cfg.n_head, cfg.n_head_kv, cfg.head_dim, self.ctx, cfg.attn_scale(),
                                cfg.kv_type, Some(&st.attn_partial), stream)?;
                            continue;
                        } else {
                            qsa::select(qs.scores.as_ptr(), qs.stride, st.positions.as_ptr(), at, t, qc.ratio,
                                width, std::ptr::null_mut(), 0, qs.mask.as_mut_ptr(), qs.words, stream)?;
                            ops::attention_masked(st.attn.offset_ptr(at * qw), st.q.offset_ptr(at * qw), kp, vp, pos,
                                t, cfg.n_head, cfg.n_head_kv, cfg.head_dim, self.ctx, cfg.attn_scale(), window,
                                cfg.kv_type, Some((qs.mask.offset_ptr(at * qs.words) as *const _, qs.words)),
                                self.ctx, stream)?;
                            continue;
                        }
                    }
                    _ => std::ptr::null(),
                };
                if !list.is_null() {
                    ops::attention_split_sel(st.attn.offset_ptr(at * qw), &st.attn_partial,
                        st.q.offset_ptr(at * qw), kp, vp, pos,
                        cfg.n_head, cfg.n_head_kv, cfg.head_dim, self.ctx, cfg.attn_scale(),
                        window, ops::attention_splits(self.ctx), cfg.kv_type, list, stream)?;
                } else if let Some(partial) = split_verify(st, t, cfg, self.ctx, window) {
                    ops::attention_split_multi(st.attn.offset_ptr(at * qw), partial, st.q.offset_ptr(at * qw), kp, vp,
                        pos, cfg.n_head, cfg.n_head_kv, cfg.head_dim, self.ctx, cfg.attn_scale(), window,
                        ops::attention_splits(self.ctx), cfg.kv_type, t, stream)?;
                } else if t > 1 {
                    // The cells come from `positions` on the device; `keys` only
                    // picks a long-context variant, and a constant keeps a
                    // captured verify valid at every position.
                    let keys = if self.mixed_head { self.mixed_past.get(b).copied().unwrap_or(0) + t } else { self.ctx };
                    ops::attention_masked(st.attn.offset_ptr(at * qw), st.q.offset_ptr(at * qw), kp, vp, pos,
                        t, cfg.n_head, cfg.n_head_kv, cfg.head_dim, self.ctx, cfg.attn_scale(), window,
                        cfg.kv_type, None, keys, stream)?;
                } else if batched.is_none() {
                    ops::attention_split_sel(st.attn.offset_ptr(at * qw), &st.attn_partial,
                        st.q.offset_ptr(at * qw), kp, vp, pos,
                        cfg.n_head, cfg.n_head_kv, cfg.head_dim, self.ctx, cfg.attn_scale(),
                        window, ops::attention_splits(self.ctx), cfg.kv_type, std::ptr::null(), stream)?;
                }
            }
            if let Some(((kv, _), partial)) = batched {
                ops::attention_split_rows(st.attn.as_mut_ptr(), partial, st.q.as_ptr(), kv, st.positions.as_ptr(),
                    cfg.n_head, cfg.n_head_kv, cfg.head_dim, self.ctx, cfg.attn_scale(), window,
                    ops::attention_splits(self.ctx), cfg.kv_type, rows.len(), stream)?;
            }
        } else {
            let (kp, vp) = self.kv_stage_in(st, kc, vc, st.positions.as_ptr(), n)?;
            if !fused_prologue_disabled() || stored {
                // q/k norms, RoPE and the cache write in one launch (see
                // qk_norm_rope_store_kernel); the same arithmetic as the steps below.
                let null = std::ptr::null::<std::ffi::c_void>();
                ops::qk_norm_rope_store(
                    st.q.as_mut_ptr(), wide.map(|(q, _)| (q, 2 * cfg.head_dim)), st.k.as_ptr(), st.v.as_ptr(),
                    a.q_norm.as_ref().map_or(null, |w| w.as_ptr()),
                    a.k_norm.as_ref().map_or(null, |w| w.as_ptr()),
                    kp, vp, st.positions.as_ptr(),
                    n, cfg.n_head, if stored { 0 } else { cfg.n_head_kv }, cfg.head_dim, self.ctx, cfg.rms_eps,
                    (!rope_off).then_some((rope_dim, self.rope_for(si, cfg), rope_interleaved)),
                    cfg.kv_type, stream,
                )?;
            } else {
                // Per-head RMSNorm before RoPE. Rows are contiguous head_dim slices, so
                // this is one call over n * heads rows.
                if let Some(qn) = &a.q_norm {
                    ops::rmsnorm(
                        st.q.as_mut_ptr(),
                        st.q.as_ptr(),
                        qn.as_ptr(),
                        cfg.head_dim,
                        n * cfg.n_head,
                        cfg.rms_eps,
                        stream,
                    )?;
                }
                if let Some(kn) = &a.k_norm {
                    ops::rmsnorm(
                        st.k.as_mut_ptr(),
                        st.k.as_ptr(),
                        kn.as_ptr(),
                        cfg.head_dim,
                        n * cfg.n_head_kv,
                        cfg.rms_eps,
                        stream,
                    )?;
                }

                if !rope_off {
                    ops::rope(
                        st.q.as_mut_ptr(),
                        st.positions.as_ptr(),
                        n,
                        cfg.n_head,
                        cfg.head_dim,
                        rope_dim,
                        self.rope_for(si, cfg),
                        rope_interleaved,
                        stream,
                    )?;
                    ops::rope(
                        st.k.as_mut_ptr(),
                        st.positions.as_ptr(),
                        n,
                        cfg.n_head_kv,
                        cfg.head_dim,
                        rope_dim,
                        self.rope_for(si, cfg),
                        rope_interleaved,
                        stream,
                    )?;
                }

                ops::kv_store(
                    kp,
                    vp,
                    st.k.as_ptr(),
                    st.v.as_ptr(),
                    st.positions.as_ptr(),
                    n,
                    cfg.n_head_kv,
                    cfg.head_dim,
                    self.ctx,
                    cfg.kv_type,
                    stream,
                )?;
            }

            if !stored {
                self.kv_stage_out(st, kc, vc, st.positions.as_ptr(), n)?;
            }

            let sparse = match index {
                Some((_, _, qs, _, lists)) if beside => {
                    stream.wait_for(&st.join)?;
                    Some((qs, lists))
                }
                Some((qc, iw, qs, ix, lists)) => {
                    if !stored {
                        self.qsa_store(st, qc, iw, qs, ix, n, cfg, stream)?;
                    }
                    if n <= qs.rows {
                        self.qsa_select(st, qc, iw, qs, ix, layer, n, cfg.rope_dim, cfg, lists, stream)?;
                        Some((qs, lists))
                    } else {
                        None
                    }
                }
                None => None,
            };
            let one_sparse = sparse.filter(|_| n == 1 && window == 0
                && qsa::attention_ok(cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.kv_type));
            if let Some((qs, _)) = one_sparse {
                // One token's cells on the tensor cores, shared among warps;
                // attention_split_sel's gathered rows go the scalar way.
                qsa::attention(st.attn.as_mut_ptr(), st.q.as_ptr(), kp, vp, qs.list.as_ptr(), qs.list.len(), 1,
                    cfg.n_head, cfg.n_head_kv, cfg.head_dim, self.ctx, cfg.attn_scale(), cfg.kv_type,
                    Some(&st.attn_partial), stream)?;
            } else if n == 1 && std::env::var("AIRUN_NO_SPLIT_ATTN").is_err() {
                ops::attention_split_sel(st.attn.as_mut_ptr(), &st.attn_partial,
                    st.q.as_ptr(), kp, vp, st.positions.as_ptr(),
                    cfg.n_head, cfg.n_head_kv, cfg.head_dim, self.ctx, cfg.attn_scale(),
                    window, ops::attention_splits(self.ctx), cfg.kv_type,
                    sparse.map_or(std::ptr::null(), |(qs, _)| qs.list.as_ptr()), stream)?;
            } else if let Some((qs, true)) = sparse {
                qsa::attention(st.attn.as_mut_ptr(), st.q.as_ptr(), kp, vp, qs.mask.as_ptr(), qs.words, n,
                    cfg.n_head, cfg.n_head_kv, cfg.head_dim, self.ctx, cfg.attn_scale(), cfg.kv_type,
                    Some(&st.attn_partial), stream)?;
            } else if let Some(partial) = split_verify(st, n, cfg, self.ctx, window).filter(|_| sparse.is_none()) {
                ops::attention_split_multi(st.attn.as_mut_ptr(), partial, st.q.as_ptr(), kp, vp,
                    st.positions.as_ptr(), cfg.n_head, cfg.n_head_kv, cfg.head_dim, self.ctx, cfg.attn_scale(),
                    window, ops::attention_splits(self.ctx), cfg.kv_type, n, stream)?;
            } else {
                // A single query without the split kernel reads the mask too.
                if n == 1 {
                    if let (Some((qs, _)), Some(qc)) = (sparse, qsa_cache) {
                        qsa::select(qs.scores.as_ptr(), qs.stride, st.positions.as_ptr(), 0, 1, qc.ratio,
                            cfg.indexer.as_ref().map_or(0, |ix| ix.width(qc.ratio)), std::ptr::null_mut(), 0,
                            qs.mask.as_mut_ptr(), qs.words, stream)?;
                    }
                }
                ops::attention_masked(st.attn.as_mut_ptr(), st.q.as_ptr(), kp, vp,
                    st.positions.as_ptr(), n, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                    self.ctx, cfg.attn_scale(), window, cfg.kv_type,
                    sparse.map(|(qs, _)| (qs.mask.as_ptr(), qs.words)), self.n_past + n, stream)?;
            }
        }
        // AIRUN_ATTN_NO_GATE=1 drops the gate entirely, which says whether the
        // gate is the thing going wrong or merely riding along.
        if gated_q8(a, n, cfg, &st.q8act) {
            // The output projection's quantized input in the gate's launch.
            let h = st.hybrid.as_ref().expect("a gated attention has it");
            let (gate, step) = wide.map_or((h.attn_gate.as_ptr(), cfg.head_dim), |(_, g)| (g, 2 * cfg.head_dim));
            st.q8act.forget();
            hybrid::sigmoid_gate_q8(st.attn.as_ptr(), gate, st.q8act.buf.as_mut_ptr().cast(), cfg.head_dim, step,
                n * cfg.n_head, stream)?;
            st.q8act.valid.set(true);
            return matvec_reuse(&a.output, &st.attn, &st.xb2, n, &st.q8act, stream);
        }
        if cfg.attn_output_gate && std::env::var("AIRUN_ATTN_NO_GATE").is_err() {
            let h = st.hybrid.as_ref().unwrap();
            hybrid::sigmoid_gate(
                st.attn.as_mut_ptr(),
                h.attn_gate.as_ptr(),
                n * cfg.q_dim(),
                stream,
            )?;
        }

        matvec(&a.output, &st.attn, &st.xb2, n, &st.q8act, stream)?;
        Ok(())
    }

    /// Whether a verify of `n` tokens of one conversation takes
    /// [`Self::run_linear_verify`] in delta-net layer `layer`.
    fn linear_verify(&self, layer: usize, n: usize) -> bool {
        n > 1 && delta_fused() && !trace_ssm(layer)
            && self.model.config.ssm.as_ref().is_some_and(|s| s.head_k_dim() == s.head_v_dim()
                && s.head_k_dim() % 32 == 0 && s.head_k_dim() <= 1024)
    }

    /// [`Self::run_linear_attention`] for the few tokens of a speculative
    /// verify of one conversation, whose recurrence leaves the state as it was.
    ///
    /// The recurrence's inputs go straight into the stash, in one launch, and
    /// they and the recurrence run beside the gate's product: only the norm
    /// after them needs it, and it leaves slots of the GPU free. One after
    /// the other, the ~20 launches of these small steps took ~30 us of a
    /// Qwen4 Flash-Next layer's 170 on an RTX 5060 Ti.
    #[allow(clippy::too_many_arguments)]
    fn run_linear_verify(&self, si: usize, layer: usize, ssm: &crate::config::SsmConfig, h: &HybridScratch,
        state: &DeviceBuffer<f32>, conv: &DeviceBuffer<f32>, sh: &DeltaStash,
        l: &crate::model::LinearAttentionWeights, n: usize, cfg: &Config) -> Result<()> {
        let st = &self.states[si];
        let (stream, ahead, q8) = (&st.stream, &st.ahead, &st.q8act);
        // Products of the queries' type go in their launch. The coefficients'
        // small ones on floats run beside it; what is left of the quantized
        // ones reads the activations it quantized.
        let float = |w: &GpuTensor| !on_cpu(w) && !takes_q8(w, n) && !fp4_prefill(w, n, q8);
        let (mut joint, mut beside, mut after) = (vec![(&l.qkv, &sh.raw)], Vec::new(), Vec::new());
        let with_qkv = |w: &GpuTensor| w.kernel_type() == l.qkv.kernel_type() || one_launch(&[&l.qkv, w], n, q8);
        for (w, out) in [(&l.alpha, &h.a), (&l.beta, &h.b)] {
            if with_qkv(w) { joint.push((w, out)) }
            else if float(w) { beside.push((w, out)) }
            else { after.push((w, out)) }
        }
        let gate_joint = with_qkv(&l.gate);
        if gate_joint {
            joint.push((&l.gate, &h.z));
        }
        let early = beside.len() == 2;
        let gates = || hybrid::delta_gates(h.a.as_ptr(), h.b.as_ptr(), l.a_log.as_ptr(), l.dt_bias.as_ptr(),
            sh.decay.as_mut_ptr(), sh.beta.as_mut_ptr(), n, ssm.n_v_heads, ahead);
        q8.start_block();
        st.fork.record(stream)?;
        ahead.wait_for(&st.fork)?;
        for (w, out) in beside {
            // Never quantizes: `float` checked it.
            matvec_reuse(w, &st.xb, out, n, q8, ahead)?;
        }
        if early {
            gates()?;
        }
        matvec_group_reuse(&joint, &st.xb, n, q8, stream)?;
        for (w, out) in after {
            matvec_reuse(w, &st.xb, out, n, q8, stream)?;
        }
        st.fork.record(stream)?;
        ahead.wait_for(&st.fork)?;
        if !early {
            gates()?;
        }
        let (at, q_scale) = (qkv_offsets(ssm)?, 1.0 / (ssm.head_k_dim() as f32).sqrt());
        if hybrid::delta_verify_takes(n, ssm.n_k_heads, ssm.n_v_heads, ssm.head_k_dim(), ssm.head_v_dim(), ssm.conv_kernel) {
            hybrid::delta_verify(state.as_ptr(), sh.raw.as_ptr(), l.conv1d.as_ptr(), conv.as_ptr(),
                [sh.decay.as_ptr(), sh.beta.as_ptr()], [&sh.q, &sh.k, &sh.v].map(|b| b.as_mut_ptr()), st.attn.as_mut_ptr(),
                self.late(si, layer).as_ref(), at, n, ssm.n_k_heads, ssm.n_v_heads, 1e-6, q_scale, ahead)?;
        } else {
            hybrid::delta_inputs(sh.raw.as_ptr(), l.conv1d.as_ptr(), conv.as_ptr(), sh.q.as_mut_ptr(), sh.k.as_mut_ptr(),
                sh.v.as_mut_ptr(), at, n, ssm.n_k_heads, ssm.n_v_heads, ssm.head_k_dim(), ssm.conv_kernel, 1e-6, q_scale,
                ahead)?;
            hybrid::delta_rule_ex(state.as_mut_ptr(), sh.q.as_ptr(), sh.k.as_ptr(), sh.v.as_ptr(), sh.decay.as_ptr(),
                sh.beta.as_ptr(), st.attn.as_mut_ptr(), n, ssm.n_k_heads, ssm.n_v_heads, ssm.head_k_dim(),
                ssm.head_v_dim(), false, ahead)?;
        }
        st.join.record(ahead)?;
        if !gate_joint {
            matvec_reuse(&l.gate, &st.xb, &h.z, n, q8, stream)?;
        }
        stream.wait_for(&st.join)?;
        // The norm's kernel takes these widths (linear_verify).
        q8.forget();
        let quantized = takes_q8(&l.out, n) && !fp4_prefill(&l.out, n, q8);
        if quantized {
            hybrid::rmsnorm_gated_q8(st.attn.as_mut_ptr(), q8.buf.as_mut_ptr().cast(), l.norm.as_ptr(), h.z.as_ptr(),
                ssm.head_v_dim(), n * ssm.n_v_heads, cfg.rms_eps, cfg.ssm_gate_sigmoid, stream)?;
            q8.valid.set(true);
        } else {
            hybrid::rmsnorm_gated(st.attn.as_mut_ptr(), l.norm.as_ptr(), h.z.as_ptr(), ssm.head_v_dim(),
                n * ssm.n_v_heads, cfg.rms_eps, false, cfg.ssm_gate_sigmoid, stream)?;
        }
        matvec_reuse(&l.out, &st.attn, &st.xb2, n, q8, stream)
    }

    /// Gated delta-net linear attention.
    fn run_linear_attention(
        &self,
        si: usize,
        delta_state: &LayerState,
        stash: Option<&DeltaStash>,
        layer: usize,
        l: &crate::model::LinearAttentionWeights,
        n: usize,
        cfg: &Config,
    ) -> Result<()> {
        let st = &self.states[si];
        let stream = &st.stream;
        let ssm = cfg
            .ssm
            .as_ref()
            .ok_or_else(|| CoreError::Other("linear layer without an ssm config".into()))?;
        let h = st
            .hybrid
            .as_ref()
            .ok_or_else(|| CoreError::Other("linear layer without hybrid scratch".into()))?;

        let LayerState::Delta { state, conv } = delta_state else {
            return Err(CoreError::Other(
                "a linear-attention layer was given a KV cache".into(),
            ));
        };
        // A turn snapshot inside this batch (snap_mid): the row, and where
        // this layer's state and convolution history go.
        let mid = match self.snap_mid.get() {
            Some(p) if p > 0 && p < n && stash.is_none() && self.mixed.is_none() && n > 1 =>
                self.snap_dest(si, delta_state).map(|d| (p, d)),
            _ => None,
        };

        if let Some(sh) = stash.filter(|_| self.mixed.is_none() && self.linear_verify(layer, n)) {
            return self.run_linear_verify(si, layer, ssm, h, state, conv, sh, l, n, cfg);
        }

        // Projections.
        // `ssm_alpha` feeds the decay and `ssm_beta` the update strength. The
        // upstream reference splits this projection as (b, a) in that order, so
        // a converter naming the halves positionally could swap them.
        // AIRUN_SSM_SWAP_AB=1 exchanges the two.
        let (a_dst, b_dst) = if std::env::var("AIRUN_SSM_SWAP_AB").is_ok() {
            (&h.b, &h.a)
        } else {
            (&h.a, &h.b)
        };
        // Same-type projections in one launch where they can (Qwen4: qkv, gate
        // and beta Q6_K, alpha F32).
        let (mut joint, mut alone): (Vec<_>, Vec<_>) = (Vec::with_capacity(4), Vec::new());
        joint.push((&l.qkv, &h.qkv));
        for (w, out) in [(&l.gate, &h.z), (&l.alpha, a_dst), (&l.beta, b_dst)] {
            if w.kernel_type() == l.qkv.kernel_type() { joint.push((w, out)) } else { alone.push((w, out)) }
        }
        st.q8act.start_block();
        matvec_group_reuse(&joint, &st.xb, n, &st.q8act, stream)?;
        for (w, out) in alone {
            matvec_reuse(w, &st.xb, out, n, &st.q8act, stream)?;
        }

        // decay = exp(-exp(A) * softplus(a + dt_bias)), beta = sigmoid(b).
        hybrid::delta_gates(
            h.a.as_ptr(),
            h.b.as_ptr(),
            l.a_log.as_ptr(),
            l.dt_bias.as_ptr(),
            h.decay.as_mut_ptr(),
            h.beta.as_mut_ptr(),
            n,
            ssm.n_v_heads,
            stream,
        )?;

        // Short causal convolution over the packed q/k/v, with SiLU.
        // AIRUN_SSM_CONV_REVERSE=1 flips the tap order.
        // A speculative verify leaves the recurrent state as it was and keeps
        // what it needs to advance it later by however many tokens are
        // accepted (see spec.rs).
        if let Some(sh) = stash {
            copy_rows(&sh.raw, &h.qkv, n * ssm.qkv_dim(), stream)?;
        }
        // A batch convolves out of place, in parallel over its tokens, into
        // conv_out; one token stays in place.
        let silu = std::env::var("AIRUN_SSM_NO_CONV_SILU").is_err();
        let reverse = std::env::var("AIRUN_SSM_CONV_REVERSE").is_ok();
        let conv_rows = if let Some(rows) = self.mixed.as_deref().filter(|_| self.mixed_t > 1) {
            // Several tokens per conversation (a batched verify): each row
            // convolves out of place against its own slot's history, which
            // moves only when no stash defers it.
            let (t, qd) = (self.mixed_t, ssm.qkv_dim());
            let local = self.states[si].layers.iter().position(|&x| x == layer)
                .ok_or_else(|| CoreError::Other("a mixed decode reached a layer its shard does not hold".into()))?;
            for (b, &slot) in rows.iter().enumerate() {
                let LayerState::Delta { conv: c, .. } = self.slot_state(slot, si, local) else {
                    return Err(CoreError::Other("a linear layer was given a KV cache".into()));
                };
                hybrid::causal_conv1d_oop(h.qkv.offset_ptr(b * t * qd), h.conv_out.offset_ptr(b * t * qd),
                    l.conv1d.as_ptr(), c.as_mut_ptr(), t, qd, ssm.conv_kernel, silu, reverse, stash.is_none(), stream)?;
            }
            &h.conv_out
        } else if let Some(rows) = self.mixed.as_deref() {
            // One token per conversation: each row convolves in place against
            // its own slot's history.
            let local = self.states[si].layers.iter().position(|&x| x == layer)
                .ok_or_else(|| CoreError::Other("a mixed decode reached a layer its shard does not hold".into()))?;
            if let Some((_, convs)) = self.rows_tab_at(si, local) {
                hybrid::causal_conv1d_rows(h.qkv.as_mut_ptr(), l.conv1d.as_ptr(), convs, rows.len(),
                    ssm.qkv_dim(), ssm.conv_kernel, silu, reverse, stream)?;
            } else {
                for (b, &slot) in rows.iter().enumerate() {
                    let LayerState::Delta { conv: c, .. } = self.slot_state(slot, si, local) else {
                        return Err(CoreError::Other("a linear layer was given a KV cache".into()));
                    };
                    hybrid::causal_conv1d_ex(h.qkv.offset_ptr(b * ssm.qkv_dim()), l.conv1d.as_ptr(), c.as_mut_ptr(), 1,
                        ssm.qkv_dim(), ssm.conv_kernel, silu, reverse, true, stream)?;
                }
            }
            &h.qkv
        } else if let Some((p, (_, conv_dst))) = mid {
            // The turn snapshot's point falls inside this batch: convolve up
            // to it, keep the history there, then the rest.
            let qd = ssm.qkv_dim();
            hybrid::causal_conv1d_oop(h.qkv.as_ptr(), h.conv_out.as_mut_ptr(), l.conv1d.as_ptr(),
                conv.as_mut_ptr(), p, qd, ssm.conv_kernel, silu, reverse, true, stream)?;
            airun_cuda::copy_d2d(conv_dst, conv.as_ptr(), conv.bytes(), stream)?;
            hybrid::causal_conv1d_oop(h.qkv.offset_ptr(p * qd), h.conv_out.offset_ptr(p * qd), l.conv1d.as_ptr(),
                conv.as_mut_ptr(), n - p, qd, ssm.conv_kernel, silu, reverse, true, stream)?;
            &h.conv_out
        } else if n > 1 {
            hybrid::causal_conv1d_oop(h.qkv.as_ptr(), h.conv_out.as_mut_ptr(), l.conv1d.as_ptr(),
                conv.as_mut_ptr(), n, ssm.qkv_dim(), ssm.conv_kernel, silu, reverse, stash.is_none(), stream)?;
            &h.conv_out
        } else {
            hybrid::causal_conv1d_ex(h.qkv.as_mut_ptr(), l.conv1d.as_ptr(), conv.as_mut_ptr(), n, ssm.qkv_dim(),
                ssm.conv_kernel, silu, reverse, stash.is_none(), stream)?;
            &h.qkv
        };

        if trace_ssm(layer) {
            stat(
                "qkv (post-conv, pre-split)",
                conv_rows,
                (n - 1) * ssm.qkv_dim(),
                ssm.qkv_dim(),
                stream,
            )?;
        }

        // Split the convolved projection. Reusing q/k/v here is safe: this layer
        // has no softmax attention to clobber.
        //
        // This projection *is* three contiguous blocks, unlike the attention
        // q/gate projection which keeps HuggingFace's per-head interleave. The
        // difference is not arbitrary: extracting the delta-net gate into its
        // own tensor forces the converter to deinterleave, while the attention
        // gate rides along in one tensor and is left alone. Both layouts were
        // confirmed by running the model each way.
        //
        // AIRUN_SSM_QKV_GROUPED=1 selects the per-key-head layout instead.
        let k_dim = ssm.k_dim();
        if std::env::var("AIRUN_SSM_QKV_GROUPED").is_err() {
            let [q_at, k_at, v_at] = qkv_offsets(ssm)?;
            hybrid::slice_columns(conv_rows.as_ptr(), st.q.as_mut_ptr(), n, ssm.qkv_dim(), q_at, k_dim, stream)?;
            hybrid::slice_columns(conv_rows.as_ptr(), st.k.as_mut_ptr(), n, ssm.qkv_dim(), k_at, k_dim, stream)?;
            hybrid::slice_columns(
                conv_rows.as_ptr(),
                h.core.as_mut_ptr(),
                n,
                ssm.qkv_dim(),
                v_at,
                ssm.v_dim(),
                stream,
            )?;
        } else {
            hybrid::split_qkv_grouped(
                conv_rows.as_ptr(),
                st.q.as_mut_ptr(),
                st.k.as_mut_ptr(),
                h.core.as_mut_ptr(),
                n,
                ssm.n_k_heads,
                ssm.head_k_dim(),
                ssm.head_v_dim(),
                ssm.n_v_heads / ssm.n_k_heads,
                stream,
            )?;
        }

        // Queries and keys are unit vectors; the 1/sqrt(d) scale then plays the
        // same role it does in softmax attention.
        // AIRUN_SSM_NO_L2NORM=1 and AIRUN_SSM_NO_QSCALE=1 drop either step.
        if std::env::var("AIRUN_SSM_NO_L2NORM").is_err() {
            hybrid::l2norm(st.q.as_mut_ptr(), n * ssm.n_k_heads, ssm.head_k_dim(), 1e-6, stream)?;
            hybrid::l2norm(st.k.as_mut_ptr(), n * ssm.n_k_heads, ssm.head_k_dim(), 1e-6, stream)?;
        }
        if std::env::var("AIRUN_SSM_NO_QSCALE").is_err() {
            ops::scale(
                st.q.as_mut_ptr(),
                1.0 / (ssm.head_k_dim() as f32).sqrt(),
                n * k_dim,
                stream,
            )?;
        }

        if let Some(sh) = stash {
            copy_rows(&sh.q, &st.q, n * k_dim, stream)?;
            copy_rows(&sh.k, &st.k, n * k_dim, stream)?;
            copy_rows(&sh.v, &h.core, n * ssm.v_dim(), stream)?;
            copy_rows(&sh.decay, &h.decay, n * ssm.n_v_heads, stream)?;
            copy_rows(&sh.beta, &h.beta, n * ssm.n_v_heads, stream)?;
        }

        // The recurrence writes over the value slice, which is no longer needed.
        if let Some(rows) = self.mixed.as_deref().filter(|_| self.mixed_t > 1) {
            let t = self.mixed_t;
            let local = self.states[si].layers.iter().position(|&x| x == layer)
                .ok_or_else(|| CoreError::Other("a mixed decode reached a layer its shard does not hold".into()))?;
            for (b, &slot) in rows.iter().enumerate() {
                let LayerState::Delta { state: sl, .. } = self.slot_state(slot, si, local) else {
                    return Err(CoreError::Other("a linear layer was given a KV cache".into()));
                };
                let r = b * t;
                hybrid::delta_rule_ex(sl.as_mut_ptr(), st.q.offset_ptr(r * k_dim), st.k.offset_ptr(r * k_dim),
                    h.core.offset_ptr(r * ssm.v_dim()), h.decay.offset_ptr(r * ssm.n_v_heads),
                    h.beta.offset_ptr(r * ssm.n_v_heads), st.attn.offset_ptr(r * ssm.v_dim()), t,
                    ssm.n_k_heads, ssm.n_v_heads, ssm.head_k_dim(), ssm.head_v_dim(), stash.is_none(), stream)?;
            }
        } else if let Some(rows) = self.mixed.as_deref() {
            let local = self.states[si].layers.iter().position(|&x| x == layer)
                .ok_or_else(|| CoreError::Other("a mixed decode reached a layer its shard does not hold".into()))?;
            let batched = self.rows_tab_at(si, local).filter(|_|
                hybrid::delta_rule_rows_ok(ssm.n_k_heads, ssm.n_v_heads, ssm.head_k_dim(), ssm.head_v_dim()));
            if let Some((states, _)) = batched {
                hybrid::delta_rule_rows(states, st.q.as_ptr(), st.k.as_ptr(), h.core.as_ptr(), h.decay.as_ptr(),
                    h.beta.as_ptr(), st.attn.as_mut_ptr(), rows.len(), ssm.n_k_heads, ssm.n_v_heads,
                    ssm.head_k_dim(), ssm.head_v_dim(), stream)?;
            }
            for (b, &slot) in rows.iter().enumerate() {
                if batched.is_some() {
                    break;
                }
                let LayerState::Delta { state: sl, .. } = self.slot_state(slot, si, local) else {
                    return Err(CoreError::Other("a linear layer was given a KV cache".into()));
                };
                hybrid::delta_rule_ex(sl.as_mut_ptr(), st.q.offset_ptr(b * k_dim), st.k.offset_ptr(b * k_dim),
                    h.core.offset_ptr(b * ssm.v_dim()), h.decay.offset_ptr(b * ssm.n_v_heads),
                    h.beta.offset_ptr(b * ssm.n_v_heads), st.attn.offset_ptr(b * ssm.v_dim()), 1,
                    ssm.n_k_heads, ssm.n_v_heads, ssm.head_k_dim(), ssm.head_v_dim(), true, stream)?;
            }
        } else if let Some((p, (state_dst, _))) = mid {
            let (vd, vh) = (ssm.v_dim(), ssm.n_v_heads);
            hybrid::delta_rule_ex(state.as_mut_ptr(), st.q.as_ptr(), st.k.as_ptr(), h.core.as_ptr(),
                h.decay.as_ptr(), h.beta.as_ptr(), st.attn.as_mut_ptr(), p, ssm.n_k_heads, vh,
                ssm.head_k_dim(), ssm.head_v_dim(), true, stream)?;
            airun_cuda::copy_d2d(state_dst, state.as_ptr(), state.bytes(), stream)?;
            hybrid::delta_rule_ex(state.as_mut_ptr(), st.q.offset_ptr(p * k_dim), st.k.offset_ptr(p * k_dim),
                h.core.offset_ptr(p * vd), h.decay.offset_ptr(p * vh), h.beta.offset_ptr(p * vh),
                st.attn.offset_ptr(p * vd), n - p, ssm.n_k_heads, vh, ssm.head_k_dim(), ssm.head_v_dim(),
                true, stream)?;
        } else {
        hybrid::delta_rule_ex(
            state.as_mut_ptr(),
            st.q.as_ptr(),
            st.k.as_ptr(),
            h.core.as_ptr(),
            h.decay.as_ptr(),
            h.beta.as_ptr(),
            st.attn.as_mut_ptr(),
            n,
            ssm.n_k_heads,
            ssm.n_v_heads,
            ssm.head_k_dim(),
            ssm.head_v_dim(),
            stash.is_none(),
            stream,
        )?;
        }

        // Normalize, scale by the learned weight, then gate -- the order of
        // Qwen3-Next's RMSNormGated and of llama.cpp's build_norm_gated.
        //
        // The gate-first order once scored better (4.40 against 4.89 nats), but
        // only while the delta rule paired V heads with the wrong K heads. With
        // the K-head broadcast fixed the 35B scores 1.43 gate-last against 5.12
        // gate-first. Two layout bugs can hide each other: re-measure old A/B
        // decisions after fixing one.
        //
        // AIRUN_SSM_GATE_BEFORE_NORM=1 restores the other order.
        hybrid::rmsnorm_gated(
            st.attn.as_mut_ptr(),
            l.norm.as_ptr(),
            h.z.as_ptr(),
            ssm.head_v_dim(),
            n * ssm.n_v_heads,
            cfg.rms_eps,
            std::env::var("AIRUN_SSM_GATE_BEFORE_NORM").is_ok(),
            cfg.ssm_gate_sigmoid || std::env::var("AIRUN_SSM_GATE_SIGMOID").is_ok(),
            stream,
        )?;

        if trace_ssm(layer) {
            let row = n - 1;
            eprintln!("  -- delta-net layer {layer}, token {row} --");
            stat("q (l2-normed, scaled)", &st.q, row * k_dim, k_dim, stream)?;
            stat("k (l2-normed)", &st.k, row * k_dim, k_dim, stream)?;
            stat("v (post-conv)", &h.core, row * ssm.v_dim(), ssm.v_dim(), stream)?;
            stat("z (gate)", &h.z, row * ssm.inner_size, ssm.inner_size, stream)?;
            stat("decay", &h.decay, row * ssm.n_v_heads, ssm.n_v_heads, stream)?;
            stat("beta", &h.beta, row * ssm.n_v_heads, ssm.n_v_heads, stream)?;
            stat("state", state, 0, ssm.state_elements(), stream)?;
            stat("out (post gated norm)", &st.attn, row * ssm.v_dim(), ssm.v_dim(), stream)?;
        }

        matvec(&l.out, &st.attn, &st.xb2, n, &st.q8act, stream)?;
        Ok(())
    }

    /// Sparse feed-forward: route each token to a few experts, plus the shared
    /// expert every token passes through.
    #[allow(clippy::too_many_arguments)]
    /// Predicts the experts layer `layer`'s feed-forward will route the `n`
    /// rows to and starts copying the host-side ones into the staging area,
    /// on the side stream (see [`Prefetch`]). Runs as the layer starts, with
    /// the residual entering it in x.
    fn moe_prefetch(&self, si: usize, w: &crate::model::LayerWeights, layer: usize, n: usize, cfg: &Config)
        -> Result<()> {
        let st = &self.states[si];
        let Some(m) = st.moe.as_ref() else { return Ok(()) };
        let Some(p) = m.pre.as_ref() else { return Ok(()) };
        p.armed.set(None);
        let FfnWeights::Moe { router, gate_exps, up_exps, down_exps, .. } = &w.ffn else { return Ok(()) };
        let (Some(gm), Some(moe), Some((areas, ..))) = (&gate_exps.mapped, cfg.moe.as_ref(), m.stage.as_ref()) else {
            return Ok(());
        };
        if n > PRE_MAX || !moe_overlap() || m.upload.is_some()
            || up_exps.mapped.is_none() || down_exps.mapped.is_none() || ablated("ffn") {
            return Ok(());
        }
        let stream = &st.stream;
        let k = moe.n_experts_used;
        ops::rmsnorm(p.x.as_mut_ptr(), st.x.as_ptr(), w.ffn_norm.as_ptr(), cfg.n_embd, n, cfg.rms_eps, stream)?;
        matvec(router, &p.x, &p.logits, n, &st.q8act, stream)?;
        // The token mixing quantizes xb afresh, not this.
        st.q8act.forget();
        hybrid::moe_router(p.logits.as_ptr(), p.ids.as_mut_ptr(), p.weights.as_mut_ptr(), n, moe.n_experts, k,
            moe.norm_topk, stream)?;
        hybrid::moe_stage_plan(p.ids.as_ptr(), n * k, gm.resident.as_ptr(), moe.n_experts, p.sidx.as_mut_ptr(),
            p.list.as_mut_ptr(), p.n_list.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), stream)?;
        // The area's last reader, the previous layer's feed-forward, is
        // already queued on this stream.
        st.fork.record(stream)?;
        st.side.wait_for(&st.fork)?;
        let cap = n * k;
        for (t, area) in [gate_exps, up_exps, down_exps].iter().zip(areas) {
            let tm = t.mapped.as_ref().expect("checked above");
            hybrid::moe_stage_copy(tm.table.as_ptr(), p.list.as_ptr(), p.n_list.as_ptr(), std::ptr::null(),
                area.as_mut_ptr(), t.expert_stride, cap, &st.side)?;
        }
        p.armed.set(Some(layer));
        Ok(())
    }

    /// Prefetched experts the feed-forward used, the ones the prediction
    /// missed, and prefetched ones it did not route to, since load.
    pub fn expert_prefetch_stats(&self) -> Option<(u64, u64, u64)> {
        let mut out = None;
        for st in &self.states {
            let Some(p) = st.moe.as_ref().and_then(|m| m.pre.as_ref()) else { continue };
            if device::set_device(st.device).is_err() {
                continue;
            }
            let Ok(v) = p.stats.to_vec(&st.stream) else { continue };
            let (a, b, c) = out.unwrap_or((0, 0, 0));
            out = Some((a + u64::from(v[0]), b + u64::from(v[1]), c + u64::from(v[2])));
        }
        out
    }

    fn run_moe(
        &self,
        si: usize,
        layer: usize,
        router: &GpuTensor,
        gate_exps: &GpuTensor,
        up_exps: &GpuTensor,
        down_exps: &GpuTensor,
        shared: Option<&crate::model::SharedExpert>,
        n: usize,
        cfg: &Config,
    ) -> Result<()> {
        if self.takes_few(si, layer, n) {
            let more = self.run_moe_few(si, layer, router, [gate_exps, up_exps, down_exps], shared, n, cfg)?;
            let st = &self.states[si];
            return Ok(hybrid::moe_sum(st.xb2.as_mut_ptr(), more, n * cfg.n_embd, &st.stream)?);
        }
        let st = &self.states[si];
        let stream = &st.stream;
        let moe = cfg
            .moe
            .as_ref()
            .ok_or_else(|| CoreError::Other("MoE layer without a MoE config".into()))?;
        let m = st
            .moe
            .as_ref()
            .ok_or_else(|| CoreError::Other("MoE layer without MoE scratch".into()))?;

        matvec(router, &st.xb, &m.logits, n, &st.q8act, stream)?;
        hybrid::moe_router(
            m.logits.as_ptr(),
            m.ids.as_mut_ptr(),
            m.weights.as_mut_ptr(),
            n,
            moe.n_experts,
            moe.n_experts_used,
            moe.norm_topk,
            stream,
        )?;
        // An NVFP4 down stack's global scale is linear in the output: it rides
        // on the routing weights, which every path below combines with. The
        // gate's and up's go into the expert kernels, before the SwiGLU.
        if down_exps.global_scale != 1.0 {
            ops::scale(m.weights.as_mut_ptr(), down_exps.global_scale, n * moe.n_experts_used, stream)?;
        }
        // Per-expert scales (ModelOpt exports): up's and down's are linear in
        // the expert's output too, so they ride on its routing weight; the
        // gate's goes into the expert kernels with the ids.
        if up_exps.expert_scale.is_some() || down_exps.expert_scale.is_some() {
            hybrid::moe_expert_scale(m.weights.as_mut_ptr(), m.ids.as_ptr(), up_exps.escale_ptr(),
                down_exps.escale_ptr(), n * moe.n_experts_used, stream)?;
        }

        // A batch goes expert-major: each expert's weights are read once for
        // all the tokens routed to it, wherever they live.
        let ew = |t: &GpuTensor| hybrid::ExpertWeights {
            ty: t.kernel_type(),
            tab: t.mapped.as_ref().map_or(std::ptr::null(), |mp| mp.table.as_ptr()),
            base: t.ptr(),
            stride: t.expert_stride,
            row_bytes: t.row_bytes,
            resident: t.mapped.as_ref().map_or(std::ptr::null(), |mp| mp.resident.as_ptr()),
            scale: t.global_scale,
            escale: t.escale_ptr(),
        };
        // Experts in VRAM of a type the integer kernels take go expert-major
        // (hybrid::moe_mmq) from MOE_MMQ_MIN tokens, or MOE_MMQ_MIN_OVER_Q8
        // where the kernels per pair are integer too; the others from
        // GROUPED_MIN, as before.
        // Scaled stacks too: the gate's scales and up's global one go into
        // the kernels as with the fp16 ones, the rest is on the routing
        // weights above.
        let (g, u, d) = (ew(gate_exps), ew(up_exps), ew(down_exps));
        let pair_q8 = |w: &hybrid::ExpertWeights| hybrid::moe_q8_takes(w.ty, MOE_MMQ_MIN);
        let mmq_min = if pair_q8(&g) && pair_q8(&d) { MOE_MMQ_MIN_OVER_Q8 } else { MOE_MMQ_MIN };
        let mmq = n >= mmq_min && m.mmq_hq.is_some()
            && hybrid::moe_mmq_supported(&g, &u, &d, cfg.n_embd, moe.expert_ff);
        let grouped = m.grouped.is_some() && (n >= GROUPED_MIN || mmq) && m.upload.is_none();

        // A pass of a few tokens (a decode step, a speculative verify, a
        // step of batched rows) whose host-side experts the CPU multiplies
        // (moe_cpu.rs): they are handed over here, before the shared expert,
        // so the CPU starts as early as it can. A GPU share stays within the
        // staging area.
        let k = moe.n_experts_used;
        // The part of the layer another GPU computes meanwhile: its rows and
        // routing leave here, as early as they can (expert_pool.rs). From then
        // on `q8` holds the rows as the first launch of the integer kernels
        // would quantize them.
        let pooled = if gate_exps.mapped.is_some() { self.pooled(si, layer) } else { None };
        let quantized = std::cell::Cell::new(false);
        if let Some((p, pl)) = pooled {
            if grouped {
                let Some((_, offsets, perm, ypair, xh)) = &m.grouped else { unreachable!("grouped needs them") };
                hybrid::moe_grouped_phase(g, u, d, st.xb.as_ptr(), perm.as_ptr(), offsets.as_ptr(), m.weights.as_ptr(),
                    m.h.as_mut_ptr(), ypair.as_mut_ptr(), st.xb2.as_mut_ptr(), cfg.n_embd, moe.expert_ff, n, k,
                    moe.n_experts, xh.as_mut_ptr(), None, hybrid::GROUPED_PREPARE, stream)?;
                self.pool_send(p, pl, si, layer, n)?;
            } else {
                hybrid::moe_quantize_rows(st.xb.as_ptr(), m.q8.as_mut_ptr().cast(), n, cfg.n_embd, stream)?;
                self.pool_post(p, st, m, n, k, cfg.n_embd)?;
                quantized.set(true);
            }
        }
        // The layer's routing counts, and the moves its plan may find landed.
        let local = if gate_exps.mapped.is_some() { st.layers.iter().position(|&l| l == layer) } else { None };
        let counts = local.and_then(|i| m.counts.as_ref().map(|c| c.offset_ptr(i * moe.n_experts)));
        let moves = local.and_then(|i| m.moves.as_ref().map(|mv| mv.borrow().layer_ptr(i)))
            .unwrap_or(std::ptr::null_mut());
        let cpu_cx = match (&gate_exps.mapped, m.cpu.as_ref(), m.stage.as_ref()) {
            (Some(gm), Some(cx), Some((_, sidx, list, n_list))) if !grouped
                && crate::moe_cpu::CpuExperts::takes(n, k) && (cx.keep == 0 || n * k <= STAGE_CAP)
                && cx.serves(layer) => {
                let (Some(um), Some(dm)) = (&up_exps.mapped, &down_exps.mapped) else {
                    return Err(CoreError::Other(
                        "a layer's expert tensors disagree on where their experts live; reload the model".into()));
                };
                hybrid::moe_stage_plan(m.ids.as_ptr(), n * k, gm.resident.as_ptr(), moe.n_experts,
                    sidx.as_mut_ptr(), list.as_mut_ptr(), n_list.as_mut_ptr(), moves,
                    counts.unwrap_or(std::ptr::null_mut()), stream)?;
                hybrid::moe_cpu_post(m.ids.as_ptr(), m.weights.as_ptr(), sidx.as_mut_ptr(), n_list.as_ptr(),
                    cx.n_copy.as_mut_ptr(), cx.keep, k, n, gm.table.as_ptr(), um.table.as_ptr(), dm.table.as_ptr(),
                    st.xb.as_ptr(), cfg.n_embd, cx.seq.as_mut_ptr(), layer, cx.mbox_dev(), gate_exps.escale_ptr(), stream)?;
                Some(cx)
            }
            _ => None,
        };

        // A prompt batch with host-side experts: the CPU takes those it
        // finishes sooner than the link would carry them (moe_cpu_plan_kernel
        // decides on the GPU, per expert, from the batch's routing). Posted
        // here, before the shared expert, so the CPU starts early. Only on
        // the tensor-core grouped kernels, which skip what the map gives the
        // CPU.
        let prompt_cx = match (&gate_exps.mapped, m.cpu.as_ref(), m.grouped.as_ref()) {
            (Some(gm), Some(cx), Some((scratch, offsets, perm, _, _))) if grouped && !mmq
                && cx.takes_prompt(layer, n)
                && hybrid::moe_grouped_mma(n, cfg.n_embd, moe.expert_ff, gate_exps.row_bytes, down_exps.row_bytes) => {
                let (Some(um), Some(dm)) = (&up_exps.mapped, &down_exps.mapped) else {
                    return Err(CoreError::Other(
                        "a layer's expert tensors disagree on where their experts live; reload the model".into()));
                };
                let bytes = gate_exps.expert_stride + up_exps.expert_stride + down_exps.expert_stride;
                match cx.prompt_request(bytes) {
                    Some(pf) => {
                        hybrid::moe_sort(m.ids.as_ptr(), n * k, moe.n_experts, scratch.as_mut_ptr(),
                            offsets.as_mut_ptr(), perm.as_mut_ptr(), stream)?;
                        hybrid::moe_cpu_pf_post(offsets.as_ptr(), perm.as_ptr(), m.weights.as_ptr(), m.ids.as_ptr(),
                            gm.resident.as_ptr(), gm.table.as_ptr(), um.table.as_ptr(), dm.table.as_ptr(),
                            gate_exps.escale_ptr(), st.xb.as_ptr(), n, k, moe.n_experts, cfg.n_embd, layer, &pf,
                            stream)?;
                        Some(pf)
                    }
                    None => None,
                }
            }
            _ => None,
        };

        // The shared expert writes the output first; the routed experts then
        // accumulate on top, which avoids a separate buffer and a second add.
        // When the CPU has some of them, it runs beside this GPU's own on the
        // side stream instead, into rows the wait for the CPU adds: its small
        // launches (~50 us of them in a verify of Qwen4 Flash-Next) kept the
        // experts waiting while leaving most of the GPU idle.
        let beside = match (shared, cpu_cx, m.shared_out.as_ref()) {
            (Some(_), Some(cx), Some(out)) if cx.keep == 0 && moe_overlap() => {
                st.fork.record(stream)?;
                st.side.wait_for(&st.fork)?;
                Some(out)
            }
            _ => None,
        };
        let (out, on) = beside.map_or((&st.xb2, stream), |b| (b, &st.side));
        if let Some(s) = shared {
            run_shared(st, m, s, out, n, cfg.n_embd, on)?;
        } else {
            st.xb2.fill_zero(stream)?;
        }
        if beside.is_some() {
            st.join.record(&st.side)?;
        }

        // The plan above counts too.
        if let Some(counts) = counts.filter(|_| cpu_cx.is_none()) {
            hybrid::moe_count(m.ids.as_ptr(), counts, n * moe.n_experts_used, stream)?;
        }
        if let (Some((scratch, offsets, perm, ypair, xh)), true) = (&m.grouped, grouped) {
            if let Some(pf) = prompt_cx {
                // The experts the CPU took are 2 in this pass's map; after
                // the wait, a pass over the fallback map reads from RAM the
                // ones of a request the CPU did not answer in time (normally
                // none), then the combine skips the CPU's pairs (weight 0)
                // and its sums are added.
                let with = |t: &GpuTensor, res: *mut std::ffi::c_void| hybrid::ExpertWeights { resident: res, ..ew(t) };
                hybrid::moe_grouped_phase(with(gate_exps, pf.res), with(up_exps, pf.res), with(down_exps, pf.res),
                    st.xb.as_ptr(), perm.as_ptr(), offsets.as_ptr(), m.weights.as_ptr(), m.h.as_mut_ptr(),
                    ypair.as_mut_ptr(), st.xb2.as_mut_ptr(), cfg.n_embd, moe.expert_ff, n, k, moe.n_experts,
                    xh.as_mut_ptr(), moe_overlap().then_some((&st.side, &st.fork, &st.join)),
                    if pooled.is_some() { hybrid::GROUPED_EXPERTS } else {
                        hybrid::GROUPED_PREPARE | hybrid::GROUPED_EXPERTS
                    }, stream)?;
                hybrid::moe_cpu_pf_wait(m.ids.as_ptr(), m.weights.as_mut_ptr(), n, k, moe.n_experts, &pf, stream)?;
                hybrid::moe_grouped_phase(with(gate_exps, pf.fb), with(up_exps, pf.fb), with(down_exps, pf.fb),
                    st.xb.as_ptr(), perm.as_ptr(), offsets.as_ptr(), m.weights.as_ptr(), m.h.as_mut_ptr(),
                    ypair.as_mut_ptr(), st.xb2.as_mut_ptr(), cfg.n_embd, moe.expert_ff, n, k, moe.n_experts,
                    xh.as_mut_ptr(), None, hybrid::GROUPED_EXPERTS, stream)?;
                if let Some((p, _)) = pooled {
                    self.pool_mask(p, si, g.resident, n)?;
                }
                hybrid::moe_grouped_phase(ew(gate_exps), ew(up_exps), ew(down_exps), st.xb.as_ptr(), perm.as_ptr(),
                    offsets.as_ptr(), m.weights.as_ptr(), m.h.as_mut_ptr(), ypair.as_mut_ptr(), st.xb2.as_mut_ptr(),
                    cfg.n_embd, moe.expert_ff, n, k, moe.n_experts, xh.as_mut_ptr(), None, hybrid::GROUPED_COMBINE,
                    stream)?;
                hybrid::moe_cpu_pf_add(st.xb2.as_mut_ptr(), n, cfg.n_embd, &pf, stream)?;
                if let Some((p, _)) = pooled {
                    self.pool_receive(p, si, n)?;
                }
                return Ok(());
            }
            hybrid::moe_sort(m.ids.as_ptr(), n * k, moe.n_experts, scratch.as_mut_ptr(), offsets.as_mut_ptr(),
                perm.as_mut_ptr(), stream)?;
            // The integer kernels, then only the combine of the fp16 path.
            if let Some(hq) = m.mmq_hq.as_ref().filter(|_| mmq) {
                hybrid::moe_mmq(&g, &u, &d, st.xb.as_ptr(), xh.as_mut_ptr(), perm.as_ptr(), offsets.as_ptr(),
                    m.h.as_mut_ptr(), hq.as_mut_ptr(), ypair.as_mut_ptr(), cfg.n_embd, moe.expert_ff, n, k,
                    moe.n_experts, stream)?;
                hybrid::moe_grouped_phase(g, u, d, st.xb.as_ptr(), perm.as_ptr(), offsets.as_ptr(),
                    m.weights.as_ptr(), m.h.as_mut_ptr(), ypair.as_mut_ptr(), st.xb2.as_mut_ptr(), cfg.n_embd,
                    moe.expert_ff, n, k, moe.n_experts, xh.as_mut_ptr(), None, hybrid::GROUPED_COMBINE, stream)?;
                return Ok(());
            }
            let side = moe_overlap().then_some((&st.side, &st.fork, &st.join));
            if let Some((p, _)) = pooled {
                hybrid::moe_grouped_phase(g, u, d, st.xb.as_ptr(), perm.as_ptr(), offsets.as_ptr(), m.weights.as_ptr(),
                    m.h.as_mut_ptr(), ypair.as_mut_ptr(), st.xb2.as_mut_ptr(), cfg.n_embd, moe.expert_ff, n, k,
                    moe.n_experts, xh.as_mut_ptr(), side, hybrid::GROUPED_EXPERTS, stream)?;
                self.pool_mask(p, si, g.resident, n)?;
                hybrid::moe_grouped_phase(g, u, d, st.xb.as_ptr(), perm.as_ptr(), offsets.as_ptr(), m.weights.as_ptr(),
                    m.h.as_mut_ptr(), ypair.as_mut_ptr(), st.xb2.as_mut_ptr(), cfg.n_embd, moe.expert_ff, n, k,
                    moe.n_experts, xh.as_mut_ptr(), None, hybrid::GROUPED_COMBINE, stream)?;
                return self.pool_receive(p, si, n);
            }
            hybrid::moe_grouped(ew(gate_exps), ew(up_exps), ew(down_exps), st.xb.as_ptr(), perm.as_ptr(),
                offsets.as_ptr(), m.weights.as_ptr(), m.h.as_mut_ptr(), ypair.as_mut_ptr(), st.xb2.as_mut_ptr(),
                cfg.n_embd, moe.expert_ff, n, k, moe.n_experts, xh.as_mut_ptr(), side, stream)?;
            return Ok(());
        }
        if let (Some(gm), Some(um), Some(dm)) = (&gate_exps.mapped, &up_exps.mapped, &down_exps.mapped) {
            let (areas, sidx, list, n_list) = m.stage.as_ref().ok_or_else(|| CoreError::Other(
                "mapped experts without a staging area; this is a bug".into()))?;
            if gate_exps.expert_stride != up_exps.expert_stride {
                return Err(CoreError::Other("gate and up experts differ in size; this model needs the streamed expert path (AIRUN_EXPERTS=stream)".into()));
            }
            // A pass of a few tokens: the host-side experts went to the CPU
            // above while the resident ones run here; nothing crosses PCIe but
            // the rows and the CPU's sums.
            if let Some(cx) = cpu_cx {
                // With a GPU share, its experts cross PCIe on the side stream
                // while the resident ones compute, as below.
                let copy = cx.keep > 0 && moe_overlap();
                if copy {
                    st.fork.record(stream)?;
                    st.side.wait_for(&st.fork)?;
                    for (t, area) in [gate_exps, up_exps, down_exps].iter().zip(areas) {
                        let tm = t.mapped.as_ref().expect("checked above");
                        hybrid::moe_stage_copy(tm.table.as_ptr(), list.as_ptr(), cx.n_copy.as_ptr(), std::ptr::null(),
                            area.as_mut_ptr(), t.expert_stride, n * k, &st.side)?;
                    }
                }
                // The last pass, after the wait, is the fallback: the experts
                // of a request the CPU did not answer in time, read from RAM
                // (moe_cpu_wait marks them; normally it marks none).
                let passes: &[i32] = if copy { &[1, 2, 3] } else { &[1, 3] };
                for &only in passes {
                    if only == 2 {
                        st.join.record(&st.side)?;
                        stream.wait_for(&st.join)?;
                    }
                    if only == 3 {
                        if beside.is_some() {
                            stream.wait_for(&st.join)?;
                        }
                        hybrid::moe_cpu_wait(cx.seq.as_ptr(), cx.mbox_dev(), st.xb2.as_mut_ptr(),
                            beside.map_or(std::ptr::null(), |b| b.as_ptr()), cfg.n_embd, sidx.as_mut_ptr(), k, n,
                            stream)?;
                    }
                    // The fallback pass goes on the float kernels: it
                    // computes nothing unless the CPU was late, and the
                    // integer ones would quantize both inputs first anyway
                    // (two launches, ~2 us of every layer).
                    let q8 = if only == 3 { std::ptr::null_mut() } else { m.q8.as_mut_ptr().cast() };
                    // Nothing is in xb2 yet when the shared expert runs beside.
                    let first = only == 1 && beside.is_some();
                    let only = if only == 3 { 1 } else { only };
                    let pass = |t: &GpuTensor| hybrid::Staged {
                        sidx: sidx.as_ptr(), stride: t.expert_stride, only, first };
                    let x = if quantized.take() { std::ptr::null() } else { st.xb.as_ptr() };
                    hybrid::moe_gate_up_tab(gate_exps.kernel_type(), gm.table.as_ptr(), um.table.as_ptr(),
                        x, m.ids.as_ptr(), m.h.as_mut_ptr(), cfg.n_embd, moe.expert_ff, n, k,
                        gate_exps.row_bytes, Some((pass(gate_exps), areas[0].as_ptr(), areas[1].as_ptr())),
                        q8, (gate_exps.global_scale, up_exps.global_scale), gate_exps.escale_ptr(), stream)?;
                    hybrid::moe_down_tab(down_exps.kernel_type(), dm.table.as_ptr(), m.h.as_ptr(), m.ids.as_ptr(),
                        m.weights.as_ptr(), st.xb2.as_mut_ptr(), moe.expert_ff, cfg.n_embd, n, k, down_exps.row_bytes,
                        Some((pass(down_exps), areas[2].as_ptr())), q8, stream)?;
                }
                if let Some((p, _)) = pooled {
                    self.pool_add(p, st, n, cfg.n_embd)?;
                }
                return Ok(());
            }
            // Tokens per pass, so the host-side experts they route to fit
            // the staging area even if none of them is resident.
            let per = (STAGE_CAP / k).max(1);
            let pre = m.pre.as_ref().filter(|p| p.armed.take() == Some(layer) && n <= PRE_MAX);
            for t0 in (0..n).step_by(per) {
                let cnt = per.min(n - t0);
                let ids = m.ids.offset_ptr(t0 * k);
                let first = match pre {
                    Some(p) => {
                        hybrid::moe_stage_plan_pre(ids, cnt * k, gm.resident.as_ptr(), moe.n_experts,
                            p.list.as_ptr(), p.n_list.as_ptr(), sidx.as_mut_ptr(), list.as_mut_ptr(),
                            n_list.as_mut_ptr(), p.first.as_mut_ptr(), p.stats.as_mut_ptr(), stream)?;
                        p.first.as_ptr()
                    }
                    None => {
                        hybrid::moe_stage_plan(ids, cnt * k, gm.resident.as_ptr(), moe.n_experts, sidx.as_mut_ptr(),
                            list.as_mut_ptr(), n_list.as_mut_ptr(), moves, std::ptr::null_mut(), stream)?;
                        std::ptr::null()
                    }
                };
                // The copy crosses PCIe on the side stream while the resident
                // experts compute here; the staged ones follow once it lands.
                // AIRUN_MOE_OVERLAP=0 keeps it all on one stream.
                let overlap = moe_overlap();
                let copy_on = if overlap {
                    st.fork.record(stream)?;
                    st.side.wait_for(&st.fork)?;
                    &st.side
                } else {
                    stream
                };
                for (t, area) in [gate_exps, up_exps, down_exps].iter().zip(areas) {
                    let tm = t.mapped.as_ref().expect("checked above");
                    hybrid::moe_stage_copy(tm.table.as_ptr(), list.as_ptr(), n_list.as_ptr(), first.cast(),
                        area.as_mut_ptr(), t.expert_stride, cnt * k, copy_on)?;
                }
                let staged = |t: &GpuTensor, only: i32| hybrid::Staged {
                    sidx: sidx.as_ptr(), stride: t.expert_stride, only, first: false };
                let passes: &[i32] = if overlap { &[1, 2] } else { &[0] };
                for &only in passes {
                    if only == 2 {
                        st.join.record(&st.side)?;
                        stream.wait_for(&st.join)?;
                    }
                    let x = if quantized.take() { std::ptr::null() } else { st.xb.offset_ptr(t0 * cfg.n_embd) as *const _ };
                    hybrid::moe_gate_up_tab(gate_exps.kernel_type(), gm.table.as_ptr(), um.table.as_ptr(),
                        x, ids, m.h.as_mut_ptr(), cfg.n_embd, moe.expert_ff, cnt, k,
                        gate_exps.row_bytes, Some((staged(gate_exps, only), areas[0].as_ptr(), areas[1].as_ptr())),
                        m.q8.as_mut_ptr().cast(), (gate_exps.global_scale, up_exps.global_scale),
                        gate_exps.escale_ptr(), stream)?;
                    hybrid::moe_down_tab(down_exps.kernel_type(), dm.table.as_ptr(), m.h.as_ptr(), ids,
                        m.weights.offset_ptr(t0 * k), st.xb2.offset_ptr(t0 * cfg.n_embd), moe.expert_ff, cfg.n_embd,
                        cnt, k, down_exps.row_bytes, Some((staged(down_exps, only), areas[2].as_ptr())),
                        m.q8.as_mut_ptr().cast(), stream)?;
                }
            }
            if let Some((p, _)) = pooled {
                self.pool_add(p, st, n, cfg.n_embd)?;
            }
            return Ok(());
        }

        if let Some(upload) = &m.upload {
            let mut ids = vec![0i32; n * moe.n_experts_used];
            let waited = std::time::Instant::now();
            m.ids.copy_to_host(&mut ids, stream)?;
            stream.synchronize()?;
            let wait_ms = waited.elapsed().as_secs_f64() * 1000.0;
            // What this run routes is what the next load puts in VRAM and RAM
            // first (warm_experts).
            if let Some(p) = &self.model.expert_profile {
                let mut routed = vec![0u32; moe.n_experts];
                for &e in &ids {
                    if let Some(c) = routed.get_mut(e as usize) { *c += 1; }
                }
                p.borrow_mut().add(layer, &routed);
            }
            let mut staging = upload.borrow_mut();
            let tensors = [gate_exps, up_exps, down_exps];
            // A batch goes expert-major here too, in waves of as many experts
            // as the VRAM slots hold: each missing expert is read once for all
            // its tokens. Token by token (below), the slots turned over every
            // dozen tokens and a 512-token batch read the same expert ~2.6
            // times; on Qwen4 Flash-Next (78 GB on 32 GB of RAM) those reads
            // were 70% of a prompt.
            if let (Some((tabs, ones)), Some((_, offsets, perm, ypair, xh)), true) = (&m.wave, &m.grouped,
                n >= GROUPED_MIN && gate_exps.host_experts.is_some() && stream_grouped()) {
                let (k, ne, cap) = (moe.n_experts_used, moe.n_experts, gate_exps.cache_capacity());
                if ids.iter().any(|&e| e < 0 || e as usize >= ne) {
                    return Err(CoreError::Other("router produced an invalid expert id; run airun selftest".into()));
                }
                // The routed pairs (token * k + slot) by expert.
                let mut start = vec![0usize; ne + 1];
                for &e in &ids { start[e as usize + 1] += 1; }
                for e in 0..ne { start[e + 1] += start[e]; }
                let mut fill = start.clone();
                let mut pairs = vec![0i32; ids.len()];
                for (p, &e) in ids.iter().enumerate() {
                    pairs[fill[e as usize]] = p as i32;
                    fill[e as usize] += 1;
                }
                let count = |e: i32| start[e as usize + 1] - start[e as usize];
                let mut used: Vec<i32> = (0..ne as i32).filter(|&e| count(e) > 0).collect();
                // (experts of the wave, experts it must leave in their slots)
                let mut waves: Vec<(Vec<i32>, Vec<i32>)> = Vec::new();
                if used.len() <= cap {
                    waves.push((used, Vec::new()));
                } else {
                    // The most routed experts go last, so they are what the
                    // slots hold for the next pass; those of them already in
                    // VRAM stay put through the earlier waves (a quarter of
                    // the slots is always left to turn over).
                    used.sort_by_key(|&e| std::cmp::Reverse(count(e)));
                    let last = used[..cap].to_vec();
                    let mut keep: Vec<i32> = last.iter().copied().filter(|&e| gate_exps.expert_cached(e)).collect();
                    keep.truncate(cap - (cap / 4).max(1));
                    let mut rest = used[cap..].to_vec();
                    rest.sort_by_key(|&e| !gate_exps.expert_cached(e));
                    for chunk in rest.chunks(cap - keep.len()) {
                        waves.push((chunk.to_vec(), keep.clone()));
                    }
                    waves.push((last, Vec::new()));
                }
                let ew = |t: &GpuTensor, tab: &DeviceBuffer<u64>| hybrid::ExpertWeights {
                    ty: t.kernel_type(),
                    tab: tab.as_ptr(),
                    base: std::ptr::null(),
                    stride: t.expert_stride,
                    row_bytes: t.row_bytes,
                    resident: ones.as_ptr(),
                    scale: t.global_scale,
                    escale: t.escale_ptr(),
                };
                let grouped = |phase: i32| hybrid::moe_grouped_phase(ew(gate_exps, &tabs[0]), ew(up_exps, &tabs[1]),
                    ew(down_exps, &tabs[2]), st.xb.as_ptr(), perm.as_ptr(), offsets.as_ptr(), m.weights.as_ptr(),
                    m.h.as_mut_ptr(), ypair.as_mut_ptr(), st.xb2.as_mut_ptr(), cfg.n_embd, moe.expert_ff, n, k, ne,
                    xh.as_mut_ptr(), None, phase, stream);
                grouped(hybrid::GROUPED_PREPARE)?;
                let reader = m.reader.as_ref().ok_or_else(|| CoreError::Other(
                    "streamed experts without a reader; reload the model".into()))?;
                // Host copies of what each wave uploads; the stream is
                // synchronized before they (and the pinned staging) change.
                let mut host_tabs = [vec![0u64; ne], vec![0u64; ne], vec![0u64; ne]];
                let mut host_off = vec![0i32; ne + 1];
                let mut host_perm: Vec<i32> = Vec::with_capacity(ids.len());
                let mut in_wave = vec![false; ne];
                let mut read_ms = 0.0;
                let fail = |e: CoreError| { tensors.iter().for_each(|w| w.invalidate_experts()); e };
                for (wi, (experts, keep)) in waves.iter().enumerate() {
                    if wi > 0 { stream.synchronize()?; }
                    let mut picks = Vec::with_capacity(3);
                    for w in tensors {
                        picks.push(w.select_wave(experts, keep).map_err(fail)?);
                    }
                    if picks[0].0 != picks[1].0 || picks[0].0 != picks[2].0 {
                        return Err(fail(CoreError::Other(
                            "expert caches disagree; reload the model and run airun selftest".into())));
                    }
                    let read = std::time::Instant::now();
                    upload_experts(&tensors, &picks, staging.as_mut_slice(), reader, m.ram.as_ref(),
                        &|e| count(e as i32) as f32, stream).map_err(fail)?;
                    read_ms += read.elapsed().as_secs_f64() * 1000.0;
                    in_wave.fill(false);
                    for (ti, t) in tensors.iter().enumerate() {
                        host_tabs[ti].fill(0);
                        for (&e, &slot) in experts.iter().zip(&picks[ti].0) {
                            host_tabs[ti][e as usize] = t.data.as_ptr() as u64 + (slot as usize * t.expert_stride) as u64;
                        }
                        tabs[ti].copy_from_host_at(0, &host_tabs[ti], stream)?;
                    }
                    for &e in experts { in_wave[e as usize] = true; }
                    host_perm.clear();
                    for e in 0..ne {
                        if in_wave[e] { host_perm.extend_from_slice(&pairs[start[e]..start[e + 1]]); }
                        host_off[e + 1] = host_perm.len() as i32;
                    }
                    offsets.copy_from_host_at(0, &host_off, stream)?;
                    perm.copy_from_host_at(0, &host_perm, stream)?;
                    grouped(hybrid::GROUPED_EXPERTS | hybrid::GROUPED_ALL_DIRECT)?;
                }
                grouped(hybrid::GROUPED_COMBINE)?;
                // The host tables above are dropped on return.
                stream.synchronize()?;
                let (w, r) = m.timing.get();
                m.timing.set((w + wait_ms, r + read_ms));
                return Ok(());
            }
            let mut host_ids = m.cached_host_ids.borrow_mut();
            for t in (0..n).step_by(m.cache_group) {
                // The next token may evict a slot, and pinned staging cannot be
                // rewritten while the DMA engine is still reading it.
                if t > 0 { stream.synchronize()?; }
                let count = m.cache_group.min(n - t);
                let selected = &ids[t * moe.n_experts_used..(t + count) * moe.n_experts_used];
                let mut picks = Vec::with_capacity(3);
                for w in tensors {
                    match w.select_experts(selected) {
                        Ok(p) => picks.push(p),
                        Err(e) => { tensors.iter().for_each(|w| w.invalidate_experts()); return Err(e); }
                    }
                }
                if picks[0].0 != picks[1].0 || picks[0].0 != picks[2].0 {
                    tensors.iter().for_each(|w| w.invalidate_experts());
                    return Err(CoreError::Other("expert caches disagree; reload the model and run airun selftest".into()));
                }
                let reader = m.reader.as_ref().ok_or_else(|| CoreError::Other(
                    "streamed experts without a reader; reload the model".into()))?;
                let read = std::time::Instant::now();
                let uploaded = upload_experts(&tensors, &picks, staging.as_mut_slice(), reader, m.ram.as_ref(), &|_| 1.0, stream);
                let (w, r) = m.timing.get();
                m.timing.set((w + if t == 0 { wait_ms } else { 0.0 }, r + read.elapsed().as_secs_f64() * 1000.0));
                if let Err(e) = uploaded {
                    tensors.iter().for_each(|w| w.invalidate_experts());
                    return Err(e);
                }
                let gate_ids = &picks[0].0;
                host_ids.as_mut_slice()[..gate_ids.len()].copy_from_slice(gate_ids);
                m.cached_ids.copy_from_host_at(0, &host_ids.as_slice()[..gate_ids.len()], stream)?;
                // The kernels index the gate's per-expert scales by slot here.
                let gate_e = match gate_exps.expert_scale.as_ref() {
                    Some(es) => {
                        let by_slot = es.by_slot.as_ref().ok_or_else(|| CoreError::Other(
                            "streamed experts without a slot scale table; this is a bug".into()))?;
                        let mut tab = vec![0f32; by_slot.len()];
                        for (&slot, &e) in gate_ids.iter().zip(selected) {
                            tab[slot as usize] = es.host[e as usize];
                        }
                        by_slot.copy_from_host_at(0, &tab, stream)?;
                        by_slot.as_ptr()
                    }
                    None => std::ptr::null(),
                };
                hybrid::moe_gate_up(
                    gate_exps.kernel_type(), gate_exps.ptr(), up_exps.ptr(),
                    st.xb.offset_ptr(t * cfg.n_embd), m.cached_ids.as_ptr(), m.h.as_mut_ptr(),
                    cfg.n_embd, moe.expert_ff, count, moe.n_experts_used,
                    gate_exps.row_bytes, gate_exps.expert_stride, m.q8.as_mut_ptr().cast(),
                    (gate_exps.global_scale, up_exps.global_scale), gate_e, stream,
                )?;
                hybrid::moe_down(
                    down_exps.kernel_type(), down_exps.ptr(), m.h.as_ptr(),
                    m.cached_ids.as_ptr(), m.weights.offset_ptr(t * moe.n_experts_used),
                    st.xb2.offset_ptr(t * cfg.n_embd), moe.expert_ff, cfg.n_embd,
                    count, moe.n_experts_used, down_exps.row_bytes, down_exps.expert_stride,
                    m.q8.as_mut_ptr().cast(), stream,
                )?;
                // Both staging arrays belong to the runtime. The next routing
                // read synchronizes before either is reused by another layer.
            }
            return Ok(());
        }

        hybrid::moe_gate_up(
            gate_exps.kernel_type(),
            gate_exps.ptr(),
            up_exps.ptr(),
            st.xb.as_ptr(),
            m.ids.as_ptr(),
            m.h.as_mut_ptr(),
            cfg.n_embd,
            moe.expert_ff,
            n,
            moe.n_experts_used,
            gate_exps.row_bytes,
            gate_exps.expert_stride,
            m.q8.as_mut_ptr().cast(),
            (gate_exps.global_scale, up_exps.global_scale),
            gate_exps.escale_ptr(),
            stream,
        )?;

        hybrid::moe_down(
            down_exps.kernel_type(),
            down_exps.ptr(),
            m.h.as_ptr(),
            m.ids.as_ptr(),
            m.weights.as_ptr(),
            st.xb2.as_mut_ptr(),
            moe.expert_ff,
            cfg.n_embd,
            n,
            moe.n_experts_used,
            down_exps.row_bytes,
            down_exps.expert_stride,
            m.q8.as_mut_ptr().cast(),
            stream,
        )?;

        Ok(())
    }

    /// Generates up to `max_tokens`, calling `on_token` for each one.
    ///
    /// Returning `false` from `on_token` stops generation, which is how the
    /// server implements client disconnects and stop sequences.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        sampler: &mut Sampler,
        mut on_token: impl FnMut(u32, &str) -> bool,
    ) -> Result<GenerationStats> {
        let mut decoder = self.tokenizer.stream_decoder();
        self.generate_with(prompt, max_tokens, sampler, &mut decoder, true, &mut on_token)
    }

    /// [`Self::generate`] with the caller's text decoder, for a generation
    /// that may go on elsewhere (the --parallel scheduler pauses one when
    /// another request arrives). With `flush` false the bytes of a character
    /// cut at the end stay in `decoder`. The token `on_token` refuses is handed
    /// out but not in the caches: what continues the generation feeds it.
    pub fn generate_with(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        sampler: &mut Sampler,
        decoder: &mut crate::tokenizer::StreamDecoder,
        flush: bool,
        on_token: &mut dyn FnMut(u32, &str) -> bool,
    ) -> Result<GenerationStats> {
        let end = self.generate_from(prompt, max_tokens, sampler, decoder, flush, on_token);
        if end.is_err() {
            self.forget_slot(self.active_slot);
        }
        end
    }

    fn generate_from(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        sampler: &mut Sampler,
        decoder: &mut crate::tokenizer::StreamDecoder,
        flush: bool,
        on_token: &mut dyn FnMut(u32, &str) -> bool,
    ) -> Result<GenerationStats> {
        // Speculation keeps any sampler's distribution (Sampler::sample_draft)
        // but mirostat's, whose running state would follow rejected drafts.
        let has_images = prompt.iter().any(|&t| is_image_token(t));
        let can_spec = !gpu_argmax_disabled() && (sampler.is_pure_greedy() || sampler.drafts_ok());
        if self.speculates() && !can_spec {
            eprintln!("note: speculative decoding (--draft) is off for this generation: mirostat sampling \
                       does not run with drafts");
        }
        // A prompt ending in an image has no text token to pick the first
        // reply token after; the plain path handles it.
        let ends_in_image = prompt.last().is_some_and(|&t| is_image_token(t));
        if can_spec && self.speculates() && !(has_images && ends_in_image) {
            return self.generate_spec(prompt, max_tokens, sampler, decoder, flush, on_token);
        }
        let start = std::time::Instant::now();

        // Prefill, skipping whatever the caches already hold. In a chat each
        // request repeats the whole transcript and appends one turn, so this is
        // the difference between replaying thousands of tokens per message and
        // replaying the last few.
        let cached = Self::image_safe_prefix(prompt, self.reusable_prefix(prompt));
        self.rewind_to(cached);
        let cached = self.n_past.min(cached);
        let cached = self.prefill_images(prompt, cached)?;

        // Greedy decoding picks each token on the GPU (see forward_argmax);
        // anything else samples from logits copied to pinned host memory.
        let greedy = sampler.is_pure_greedy() && !gpu_argmax_disabled();
        let mut next: Option<u32> = None;
        let mut prompt_done = cached;
        let prompt_cached = cached;
        let snap_at = self.snapshot_point(prompt, cached);
        let (mut layered, read0) = (false, self.ple_read.get());
        self.prefill_report(prompt_done, prompt.len(), prompt_cached, start);
        while prompt_done < prompt.len() {
            // With layers on disk, whole batches before the last run layer by
            // layer: each staged layer is read once for them, not per batch.
            let span = self.layered_take(prompt, prompt_done, snap_at);
            if span > 0 {
                layered = true;
                self.step_layered(&prompt[prompt_done..prompt_done + span], &mut |_, _, _| Ok(()))?;
                prompt_done += span;
                if snap_at == Some(prompt_done) {
                    self.take_snapshot(false)?;
                }
                self.prefill_report(prompt_done, prompt.len(), prompt_cached, start);
                continue;
            }
            let mut take = (prompt.len() - prompt_done).min(self.max_batch);
            // The snapshot point inside this chunk is taken in the same pass
            // when it can be; else the chunk stops there.
            let mid = self.mid_snapshot(snap_at, prompt_done, take);
            if let Some(p) = snap_at.filter(|&p| p > prompt_done && mid.is_none()) {
                take = take.min(p - prompt_done);
            }
            let from = prompt_done;
            let chunk = &prompt[prompt_done..prompt_done + take];
            prompt_done += take;
            let last = prompt_done == prompt.len();
            // The next chunk, as this loop cuts it without a mid-chunk
            // snapshot: a split over GPUs stages its inputs while this one
            // runs (prefetch_inputs; a different next chunk just misses).
            self.next_chunk = (!last).then(|| {
                let mut next = (prompt.len() - prompt_done).min(self.max_batch);
                if let Some(p) = snap_at.filter(|&p| p > prompt_done) {
                    next = next.min(p - prompt_done);
                }
                prompt[prompt_done..prompt_done + next].iter().map(|&t| t as i32).collect()
            });
            let pass = |rt: &mut Self| -> Result<Option<u32>> {
                if !last {
                    rt.step(chunk)?;
                    Ok(None)
                } else if greedy {
                    rt.forward_argmax(chunk).map(Some)
                } else {
                    rt.forward_pinned(chunk).map(|_| None)
                }
            };
            let pick = match mid {
                Some(p) => self.with_mid_snapshot(from, p, false, pass),
                None => pass(self),
            };
            self.next_chunk = None;
            let pick = pick?;
            if last {
                next = pick;
            } else if snap_at == Some(prompt_done) {
                self.take_snapshot(false)?;
            }
            self.prefill_report(prompt_done, prompt.len(), prompt_cached, start);
        }
        let prefill_ms = start.elapsed().as_secs_f64() * 1000.0;
        if !layered && !has_images {
            self.note_plain_prefill(prompt.len() - prompt_cached, start, read0);
        }

        let decode_start = std::time::Instant::now();
        let mut generated = 0usize;
        // Penalties look at real tokens only, not an image's sentinels.
        let mut history: Vec<u32> = prompt.iter().copied().filter(|&t| !is_image_token(t)).collect();
        // Streaming has to decode across tokens, not per token: a character can
        // straddle two of them, and decoding each alone would destroy it.
        let mut last_token = 0u32;

        // Chained greedy steps queued and not yet read, oldest first: the slot
        // each one's pick lands in. At most two -- the step for the token just
        // accepted, and the one after it.
        let chain = greedy && self.chain_eligible();
        let mut inflight: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        // The last decode step's best logits, when the sampler takes them.
        let mut cands: Option<Vec<(u32, f32)>> = None;
        // Whether logits_host holds the latest row (the prompt's last pass
        // copies it; a sparse step leaves it on the device).
        let mut on_host = true;
        let vocab = self.model.config.vocab_size;

        let mut stop = StopReason::MaxTokens;
        for _ in 0..max_tokens {
            let token = match next.take() {
                Some(t) => t,
                None => {
                    let t = host_timing().then(std::time::Instant::now);
                    let sparse = cands.take().and_then(|c| {
                        let bound = c[c.len() - 1].1;
                        sampler.sample_sparse(&c, bound, vocab, &history, None).map(|(tok, _)| tok)
                    });
                    let token = match sparse {
                        Some(tok) => tok,
                        None => {
                            if !on_host {
                                self.logits_to_host()?;
                                on_host = true;
                            }
                            let logits = self.logits_host.as_mut().ok_or_else(|| CoreError::Other(
                                "generate has no logits to sample; the prompt must not be empty".into()))?;
                            sampler.sample(logits.as_mut_slice(), &history)
                        }
                    };
                    if let Some(t) = t {
                        eprintln!("host: sampled in {:.2} ms", t.elapsed().as_secs_f64() * 1000.0);
                    }
                    token
                }
            };
            if self.tokenizer.is_eog(token) {
                stop = StopReason::EndOfGeneration;
                break;
            }
            let text = decoder.push(&self.tokenizer, token);
            last_token = token;
            generated += 1;
            history.push(token);
            if !on_token(token, &text) {
                stop = StopReason::Cancelled;
                break;
            }
            if self.n_past >= self.ctx {
                stop = StopReason::ContextFull;
                break;
            }
            if chain {
                if inflight.is_empty() {
                    self.chain_seed(token)?;
                    inflight.push_back(self.chain_launch()?);
                }
                // That step (queued now or one iteration ago) is `token`'s.
                self.n_past += 1;
                self.history.push(token);
                // The next step's input is this step's pick, which the GPU
                // already holds: queue it before reading the pick back, so the
                // GPU is not idle while the host waits, copies and hands the
                // token out. If the pick ends generation, that step is never
                // committed: the position stays put and its cache row is
                // overwritten by whatever comes next.
                if generated < max_tokens && self.n_past < self.ctx {
                    inflight.push_back(self.chain_launch()?);
                }
                let slot = inflight.pop_front().expect("a chained step is in flight");
                next = Some(self.chain_read(slot)?);
            } else if greedy {
                next = Some(self.forward_argmax(&[token])?);
            } else if sampler.sparse_rank().is_some() {
                cands = self.forward_sparse(&[token])?;
                // None: it fell back to forward_pinned, the row is on the host.
                on_host = cands.is_none();
            } else {
                self.forward_pinned(&[token])?;
                on_host = true;
            }
        }
        if !inflight.is_empty() {
            // A speculative step outlived the loop; let it finish before its
            // pinned staging can be reused.
            let st = &self.states[0];
            device::set_device(st.device)?;
            st.stream.synchronize()?;
        }

        // A generation that stops mid-character leaves bytes behind; emit them
        // rather than dropping text on the floor.
        if flush {
            let tail = decoder.flush();
            if !tail.is_empty() {
                on_token(last_token, &tail);
            }
        }

        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        Ok(GenerationStats {
            prompt_tokens: prompt.len(),
            cached_tokens: cached,
            generated_tokens: generated,
            prefill_ms,
            decode_ms,
            stop,
            drafted: 0,
            accepted: 0,
        })
    }
}

/// Why a generation loop ended.
///
/// The caller cannot infer this from the counts: a run that emits exactly
/// `max_tokens` and then would have stopped anyway is indistinguishable from
/// one that was cut off, and an OpenAI client is told a different
/// `finish_reason` for each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model emitted an end-of-generation token.
    EndOfGeneration,
    /// The token budget ran out.
    MaxTokens,
    /// The context filled up.
    ContextFull,
    /// The callback asked to stop -- a stop sequence, or a client that hung up.
    Cancelled,
}

/// Sentinel ids at and above this stand for image tokens in a prompt: no
/// vocabulary comes near 2^31.
pub const IMAGE_TOKEN_BASE: u32 = 0x8000_0000;

pub fn is_image_token(t: u32) -> bool {
    t & IMAGE_TOKEN_BASE != 0
}

/// An image's embeddings in the text model's width, row-major over its
/// merged patch grid of `nx` columns and `ny` rows, and the sentinel ids
/// that stand for them in a prompt.
pub struct ImageInput {
    pub ids: Vec<u32>,
    pub embeds: Vec<f32>,
    pub nx: usize,
    pub ny: usize,
}

/// Timings for one generation call.
#[derive(Debug, Clone, Copy)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    /// Of those, how many were already in cache and were not recomputed.
    pub cached_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub stop: StopReason,
    /// Speculative decoding: tokens the MTP head drafted, and how many of them
    /// the main model accepted. Both 0 without speculation.
    pub drafted: usize,
    pub accepted: usize,
}

impl GenerationStats {
    /// Tokens the prefill actually had to process.
    pub fn processed_tokens(&self) -> usize {
        self.prompt_tokens.saturating_sub(self.cached_tokens)
    }

    /// Rate over the tokens actually processed -- counting cached ones would
    /// report a throughput the hardware never reached.
    pub fn prefill_tps(&self) -> f64 {
        if self.prefill_ms <= 0.0 {
            return 0.0;
        }
        self.processed_tokens() as f64 / (self.prefill_ms / 1000.0)
    }

    pub fn decode_tps(&self) -> f64 {
        if self.decode_ms <= 0.0 {
            return 0.0;
        }
        self.generated_tokens as f64 / (self.decode_ms / 1000.0)
    }
}

/// Where q, k and v start inside the packed delta-net projection.
///
/// The three are contiguous blocks, but nothing in the file records their order,
/// and q and k are the same width -- so a converter that emitted them swapped
/// would pass every shape check. AIRUN_SSM_QKV_ORDER is a permutation of "qkv",
/// defaulting to the order the tensor is named for.
fn qkv_offsets(ssm: &crate::config::SsmConfig) -> Result<[usize; 3]> {
    let order = std::env::var("AIRUN_SSM_QKV_ORDER").unwrap_or_else(|_| "qkv".to_string());
    let mut offsets = [usize::MAX; 3];
    let mut at = 0usize;
    for c in order.chars() {
        let (slot, width) = match c {
            'q' => (0, ssm.k_dim()),
            'k' => (1, ssm.k_dim()),
            'v' => (2, ssm.v_dim()),
            _ => return Err(CoreError::Other(format!(
                "AIRUN_SSM_QKV_ORDER must be a permutation of \"qkv\", found {order:?}"
            ))),
        };
        if offsets[slot] != usize::MAX {
            return Err(CoreError::Other(format!(
                "AIRUN_SSM_QKV_ORDER repeats {c:?}; it must be a permutation of \"qkv\""
            )));
        }
        offsets[slot] = at;
        at += width;
    }
    if offsets.contains(&usize::MAX) {
        return Err(CoreError::Other(format!(
            "AIRUN_SSM_QKV_ORDER must name all of q, k and v, found {order:?}"
        )));
    }
    Ok(offsets)
}

/// Whether AIRUN_ABLATE names this block kind, in which case it contributes
/// nothing to the residual.
///
/// This separates "this block is wrong" from "this block is fine and the fault
/// is elsewhere". A correctly composed block always scores better than no block
/// at all, so if skipping one *improves* the loss, that block is the bug --
/// something a per-kernel test cannot tell you, because every kernel involved
/// can be individually correct while the composition is not.
///
/// Accepts a comma-separated list: AIRUN_ABLATE=ssm,ffn.
fn ablated(kind: &str) -> bool {
    match std::env::var("AIRUN_ABLATE") {
        Ok(v) => v.split(',').any(|part| part.trim() == kind),
        Err(_) => false,
    }
}

/// The sliding window of `cfg`'s attention, 0 for none; AIRUN_ATTN_WINDOW sets
/// another.
fn attention_window(cfg: &Config) -> usize {
    std::env::var("AIRUN_ATTN_WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(cfg.sliding_window)
}

/// Whether a verify's delta-net layers take run_linear_verify, which knows
/// none of the variables that change their steps. AIRUN_NO_DELTA_FUSED=1: no.
fn delta_fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("AIRUN_NO_DELTA_FUSED").is_ok_and(|v| v.trim() != "0")
        && ["AIRUN_SSM_SWAP_AB", "AIRUN_SSM_NO_CONV_SILU", "AIRUN_SSM_CONV_REVERSE", "AIRUN_SSM_QKV_GROUPED",
            "AIRUN_SSM_NO_L2NORM", "AIRUN_SSM_NO_QSCALE", "AIRUN_SSM_GATE_BEFORE_NORM", "AIRUN_SSM_GATE_SIGMOID"]
            .iter().all(|k| std::env::var_os(k).is_none()))
}

/// Whether AIRUN_TRACE_SSM names this layer, e.g. AIRUN_TRACE_SSM=0.
fn trace_ssm(layer: usize) -> bool {
    match std::env::var("AIRUN_TRACE_SSM") {
        Ok(v) => v.trim() == layer.to_string(),
        Err(_) => false,
    }
}

/// Prints the range of one intermediate tensor.
///
/// Every quantity inside a delta-net layer has a range it must be in if it is
/// what it claims to be: a decay is in (0, 1), an l2-normalized head has norm 1,
/// a gate straddles zero. Reading them off a real forward pass is how the
/// already-exponentiated `ssm_a` was caught, and it costs nothing to keep the
/// same window open on the rest.
fn stat(
    label: &str,
    buf: &DeviceBuffer<f32>,
    offset: usize,
    len: usize,
    stream: &Stream,
) -> Result<()> {
    let host = buf.to_vec(stream)?;
    let slice = &host[offset..offset + len];
    let min = slice.iter().copied().fold(f32::INFINITY, f32::min);
    let max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mean = slice.iter().sum::<f32>() / len as f32;
    let rms = (slice.iter().map(|v| v * v).sum::<f32>() / len as f32).sqrt();
    let nan = slice.iter().filter(|v| !v.is_finite()).count();
    eprintln!(
        "     {label:<24} min {min:>11.5}  max {max:>11.5}  mean {mean:>11.5}  rms {rms:>10.5}  \
         nonfinite {nan}"
    );
    Ok(())
}

/// Prints how big each block's contribution is next to the residual it joins.
///
/// A block that is composed wrongly -- a transposed layout, a gate on the wrong
/// side of a norm -- usually still produces plausible-looking text for a few
/// tokens, but its contribution to the residual stream is off by an order of
/// magnitude from the start. That shows up here immediately, and the profile of
/// a model known to be correct is the yardstick to compare against.
///
/// Enabled by AIRUN_TRACE_LAYERS=1. Costs a device synchronization per block,
/// so it is a debugging tool, not something to leave on.
fn trace_block(st: &DeviceState, layer: usize, kind: &str, n: usize, cfg: &Config) -> Result<()> {
    if std::env::var("AIRUN_TRACE_LAYERS").is_err() {
        return Ok(());
    }

    // Only the last token is reported: during prefill it is the one whose state
    // every later token builds on, and printing every row would bury the signal.
    // The mean is reported next to the RMS because a block that adds a constant
    // offset to every channel corrupts the directions the feed-forward layers
    // match against while leaving the magnitudes -- and the grammar -- intact.
    let moments = |buf: &DeviceBuffer<f32>| -> Result<(f32, f32)> {
        let host = buf.to_vec(&st.stream)?;
        let row = &host[(n - 1) * cfg.n_embd..n * cfg.n_embd];
        let mean = row.iter().sum::<f32>() / cfg.n_embd as f32;
        let rms = (row.iter().map(|v| v * v).sum::<f32>() / cfg.n_embd as f32).sqrt();
        Ok((mean, rms))
    };

    let (bm, br) = moments(&st.xb2)?;
    let (xm, xr) = moments(&st.x)?;
    eprintln!(
        "  layer {layer:>3} {kind:<4}  block rms {br:>9.4} mean {bm:>9.4}  \
         residual rms {xr:>9.4} mean {xm:>9.4}"
    );
    // The block output's sum over every token and the last token's first
    // values, in the form llama.cpp's eval-callback prints them (as
    // linear_attn_out-N / attn_output-N / ffn_out-N), so the same prompt
    // compares layer by layer.
    if std::env::var("AIRUN_TRACE_LAYERS").is_ok_and(|v| v.trim() == "sum") {
        let host = st.xb2.to_vec(&st.stream)?;
        let row = &host[(n - 1) * cfg.n_embd..n * cfg.n_embd];
        let sum: f64 = host[..n * cfg.n_embd].iter().map(|&v| v as f64).sum();
        let last: f64 = row.iter().map(|&v| v as f64).sum();
        eprintln!("    sum {sum:>12.6}  last {last:>12.6}  [{:.4}, {:.4}, {:.4}, ..., {:.4}, {:.4}, {:.4}]",
            row[0], row[1], row[2], row[cfg.n_embd - 3], row[cfg.n_embd - 2], row[cfg.n_embd - 1]);
    }
    Ok(())
}

/// Copies the first `len` floats of `src` into `dst`, on the stream.
fn copy_rows(dst: &DeviceBuffer<f32>, src: &DeviceBuffer<f32>, len: usize, stream: &Stream) -> Result<()> {
    let bytes = len * std::mem::size_of::<f32>();
    Ok(ops::copy_2d(dst.as_mut_ptr(), bytes, src.as_ptr(), bytes, bytes, 1, stream)?)
}

/// Whether this matmul takes the FP4 tensor cores: an NVFP4 weight, a batch
/// big enough to fill their 128-token tiles reasonably, and a device and
/// build that have them (see ops::fp4_supported; AIRUN_NO_FP4=1 opts out).
/// The activation is then 4-bit, as in llama.cpp's Blackwell path; decode and
/// small batches keep 8-bit activations.
/// AIRUN_NO_FP4_GLU=1 runs an NVFP4 FFN's gate and up as two FP4 matmuls with
/// the SwiGLU in the down projection's quantization, as before the fused one.
fn fp4_glu_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_FP4_GLU").is_ok_and(|v| v.trim() != "0"))
}

/// Batches up to this many tokens take the fused hyper-connection mix.
const HC_FUSED_MAX: usize = 64;

/// Batches up to this many tokens take it in three launches (hc::mix).
const HC_MIX_MAX: usize = 8;

/// AIRUN_NO_HC_FUSED=1: a hyper-connection mix of a few tokens goes back to
/// a launch per step (norm, quantize, down, inject, scale, quantize, up, pre).
fn hc_fused_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_HC_FUSED").is_ok_and(|v| v.trim() != "0"))
}

/// Copies the last of `buf`'s `n` rows of `width` values over the first.
fn last_row_first<T: Copy + Default>(buf: &DeviceBuffer<T>, n: usize, width: usize, stream: &Stream) -> Result<()> {
    if n < 2 {
        return Ok(());
    }
    let row = width * std::mem::size_of::<T>();
    Ok(ops::copy_2d(buf.as_mut_ptr(), row, buf.offset_ptr((n - 1) * width), row, row, 1, stream)?)
}

/// Whether the shared expert `s` runs as two launches for `n` tokens: gate,
/// up, SwiGLU and its F32 gate logit (`ops::matvec_half_glu`), then the down
/// scaled by the logit's sigmoid (`ops::matvec_half_sigmoid`).
fn shared_fused(st: &DeviceState, s: &crate::model::SharedExpert, n: usize) -> bool {
    let (g, u, d, r) = (&s.gate, &s.up, &s.down, &s.router);
    !half_glu_disabled() && n <= 8
        && [g, u, d, r].iter().all(|w| w.global_scale == 1.0 && !on_cpu(w) && w.n_experts <= 1)
        && same_shape(&[g, u])
        && ops::half_glu_takes(g.kernel_type(), g.ptr(), u.ptr(), st.xb.as_ptr(), g.k, g.row_bytes, n)
        && r.kernel_type().0 == 0 && r.rows == 1 && r.k == g.k && (r.ptr() as usize) % 16 == 0
        && d.k == g.rows && ops::half_sigmoid_takes(d.kernel_type(), d.k, n)
}

/// AIRUN_NO_HALF_GLU=1: BF16/F16 feed-forwards of a few tokens go back to
/// two matvecs and a SwiGLU (see ops::matvec_half_glu), and a BF16 shared
/// expert also to its own gate logit and sigmoid launches (see shared_fused).
fn half_glu_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_HALF_GLU").is_ok_and(|v| v.trim() != "0"))
}

fn fp4_prefill(w: &GpuTensor, n: usize, q8: &QAct) -> bool {
    !on_cpu(w) && n >= fp4_min_tokens() && q8.fp4.is_some() && w.kernel_type().0 == 40 && w.k % 256 == 0
        && !matvec_f32_forced()
}

/// Batches from which NVFP4 weights take the FP4 tensor cores rather than
/// the integer MMQ kernel (AIRUN_FP4_MIN overrides). It was 32; up to 64
/// tokens -- one 64-token MMQ tile -- MMQ is the faster one. 27B NVFP4 on a
/// 5070 Ti, prompt tokens per second, FP4 against MMQ: 32: 370-421 / 547-608,
/// 48: 574-732 / 845-850, 64: 1066 / 1078-1088, 72: 1194 / 808, 96: 1789 / 1046.
fn fp4_min_tokens() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| std::env::var("AIRUN_FP4_MIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(65))
}

/// Decode on the integer kernel for this weight; see
/// [`ops::KernelType::prefers_q8_decode`].
fn q8_decode(w: &GpuTensor) -> bool {
    !matvec_f32_forced() && w.kernel_type().prefers_q8_decode()
        && (ops::matvec_supports_q8(w.kernel_type()) || ops::matvec_q8_decode_only(w.kernel_type()))
}

/// Whether AIRUN_MATVEC_F32=1 pinned the matvec to the exact f32 path.
///
/// The integer path quantizes the activation to 8 bits, so it is fast but not
/// bit-identical to the CPU reference; this switch is the escape hatch for
/// numerical debugging, where "exactly the reference" matters more than speed.
fn matvec_f32_forced() -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCED.get_or_init(|| std::env::var("AIRUN_MATVEC_F32").is_ok_and(|v| v.trim() != "0"))
}

/// The shared expert `s` of the rows in xb, into `out`.
fn run_shared(st: &DeviceState, m: &MoeScratch, s: &crate::model::SharedExpert, out: &DeviceBuffer<f32>, n: usize,
    n_embd: usize, on: &Stream) -> Result<()> {
    if shared_fused(st, s, n) {
        // Few tokens, BF16 shared expert: its gate logit rides in the
        // gate/up/SwiGLU launch and the sigmoid in the down's epilogue
        // (the logit, gate, up, SwiGLU, down and sigmoid were six).
        ops::matvec_half_glu(s.gate.kernel_type(), s.gate.ptr(), s.up.ptr(), st.xb.as_ptr(), st.gate.as_mut_ptr(),
            s.gate.k, s.gate.rows, n, s.gate.row_bytes, Some((s.router.ptr(), m.shared_logit.as_mut_ptr())), on)?;
        return Ok(ops::matvec_half_sigmoid(s.down.kernel_type(), s.down.ptr(), st.gate.as_ptr(), out.as_mut_ptr(),
            s.down.k, s.down.rows, n, s.down.row_bytes, m.shared_logit.as_ptr(), on)?);
    }
    matvec_reuse(&s.router, &st.xb, &m.shared_logit, n, &st.q8act, on)?;
    // As a dense feed-forward: gate, up and the SwiGLU in one launch where the
    // integer kernels take them (three launches before).
    dense_ffn(st, &s.gate, &s.up, &s.down, out, n, on)?;
    Ok(hybrid::sigmoid_scale_rows(out.as_mut_ptr(), m.shared_logit.as_ptr(), n, n_embd, on)?)
}

/// Batches at least this big run the experts expert-major (see run_moe).
const GROUPED_MIN: usize = 16;
/// Tokens from which experts in VRAM take the grouped integer kernels
/// (hybrid::moe_mmq) when the kernels per (token, expert) pair would be the
/// float ones, which take ~3x as long a pair as the integer ones.
const MOE_MMQ_MIN: usize = 8;
/// The same where the kernels per pair are integer too (hybrid::moe_q8_takes):
/// with 8 tokens (4 conversations verifying a draft each) of Qwen4-35B-A3B
/// NVFP4 the grouped kernels took ~1.5x as long. 9 to 15 tokens are not
/// measured.
const MOE_MMQ_MIN_OVER_Q8: usize = 9;
/// Whether run_moe copies host-side experts on a side stream while the
/// resident ones compute (AIRUN_MOE_OVERLAP=0 turns it off).
fn moe_overlap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_MOE_OVERLAP").as_deref() != Ok("0"))
}

/// Whether a batch over streamed experts runs expert by expert, in waves (see
/// run_moe). AIRUN_NO_STREAM_GROUPED=1 keeps it token by token.
fn stream_grouped() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("AIRUN_NO_STREAM_GROUPED").is_ok_and(|v| v.trim() != "0"))
}

/// Experts a mapped MoE layer stages into VRAM per pass (see run_moe).
const STAGE_CAP: usize = 64;

/// VRAM a GPU with mapped MoE layers takes for staging their experts, the
/// widest of them `stride` bytes: three stage buffers (Runtime::new). The plan
/// counts it (loader::load).
pub fn expert_stage_bytes(stride: u64) -> u64 {
    3 * crate::config::vram_alloc_bytes(STAGE_CAP as u64 * stride)
}

/// Concurrent reads when streaming experts. An NVMe drive only reaches its
/// bandwidth with several requests in flight.
const EXPERT_READERS: usize = 8;

use crate::expert_ram::ExpertRam;
use crate::expert_reader::ExpertReader;

/// Reads every expert miss of one MoE step from the GGUF into pinned staging,
/// then queues the uploads.
///
/// The misses are a few dozen ~0.6 MiB pieces scattered over a 20 GB file. Read
/// through the mmap they arrived one page fault at a time, the SSD's queue-depth-1
/// speed of ~220 MB/s, and that was nearly all of decode. Parallel positional
/// reads (see ExpertReader) keep the drive's queue full.
fn upload_experts(
    tensors: &[&GpuTensor; 3],
    picks: &[(Vec<i32>, Vec<(usize, usize)>)],
    staging: &mut [u8],
    reader: &ExpertReader,
    ram: Option<&std::cell::RefCell<ExpertRam>>,
    routed: &dyn Fn(usize) -> f32,
    stream: &Stream,
) -> Result<()> {
    // `routed(expert)` is how many of this pass's tokens go to the expert,
    // which is what the RAM tier ranks by.
    // An expert the RAM tier holds uploads straight from it; one it does not
    // is read into the block the tier gives it, or into the staging buffer
    // when the tier has none to give. The caller synchronized the stream
    // since the last call, so no earlier upload still reads these blocks.
    let mut ram = ram.map(|r| r.borrow_mut());
    if let Some(r) = ram.as_mut() {
        r.begin();
    }
    let stage = staging.as_mut_ptr();
    let mut used = 0usize;
    // (tensor, slot, where its bytes are)
    let mut jobs: Vec<(&GpuTensor, usize, *mut u8)> = Vec::new();
    let mut reads = Vec::new();
    let mut fresh = Vec::new();
    for (w, (_, uploads)) in tensors.iter().zip(picks) {
        for &(slot, expert) in uploads {
            let offset = w.expert_file_offset(expert).ok_or_else(|| CoreError::Other(
                "an expert miss on a tensor that is not streamed; reload the model".into()))?;
            let key = (w.data.as_ptr() as usize, expert as u32);
            let (ptr, filled) = match ram.as_mut().and_then(|r| r.block(key, w.expert_stride, routed(expert))) {
                Some(b) => {
                    if !b.filled { fresh.push(key); }
                    (b.ptr, b.filled)
                }
                None => {
                    if let Some(r) = ram.as_mut() { r.refused += 1; }
                    if used + w.expert_stride > staging.len() {
                        return Err(CoreError::Other(
                            "expert uploads exceed the staging buffer; lower --batch-size".into()));
                    }
                    // SAFETY: used + stride <= staging.len(), checked above.
                    let p = unsafe { stage.add(used) };
                    used += w.expert_stride;
                    (p, false)
                }
            };
            if !filled {
                // SAFETY: a block of expert_stride bytes that this call alone
                // holds: a tier block (handed out once per pass) or its own
                // range of the staging buffer.
                reads.push((offset.0, offset.1, unsafe { std::slice::from_raw_parts_mut(ptr, w.expert_stride) }));
            }
            jobs.push((*w, slot, ptr));
        }
    }
    if jobs.is_empty() {
        return Ok(());
    }
    if let Err(e) = reader.read_all(reads) {
        // The tier's new blocks hold nothing usable.
        if let Some(r) = ram.as_mut() {
            fresh.iter().for_each(|&k| r.forget(k));
        }
        return Err(CoreError::Other(format!(
            "reading experts from the model file failed ({e}); check the drive and that the file is unchanged")));
    }
    for (w, slot, ptr) in jobs {
        // SAFETY: as above; the bytes stay in place until the caller's next
        // stream synchronization, which comes before the next call.
        let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, w.expert_stride) };
        w.data.copy_from_host_at(slot * w.expert_stride, bytes, stream)?;
    }
    Ok(())
}
/// AIRUN_NO_GPU_ARGMAX=1 copies the logits to the host for greedy decoding too.
fn gpu_argmax_disabled() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("AIRUN_NO_GPU_ARGMAX").is_ok_and(|v| v.trim() != "0"))
}

/// AIRUN_NO_FUSED_NORMS=1 keeps each residual add and the norm after it as two
/// launches, to compare against add_rmsnorm.
fn fused_norms_disabled() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("AIRUN_NO_FUSED_NORMS").is_ok_and(|v| v.trim() != "0"))
}

/// AIRUN_NO_FUSED_PROLOGUE=1 runs the q/k norms, RoPE and the cache write as
/// separate launches, to compare against the fused kernel.
fn fused_prologue_disabled() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("AIRUN_NO_FUSED_PROLOGUE").is_ok_and(|v| v.trim() != "0"))
}

/// Weights that one fused decode launch can serve together: same kernel type,
/// inner size and row size, with row counts the fused kernel can partition.
fn same_shape(ws: &[&GpuTensor]) -> bool {
    let first = ws[0];
    ws.iter().all(|w| {
        w.ty == first.ty && w.k == first.k && w.row_bytes == first.row_bytes
            && w.rows % 4 == 0 && w.n_experts <= 1
    })
}


/// `out = w @ x` for `n` tokens.
///
/// Quantizes `x` into `q8` and takes the integer kernel when the weight type
/// has one, the f32 kernel otherwise. The quantization happens even when this
/// particular weight cannot use it, so a following [`matvec_reuse`] against
/// the same `x` is valid regardless of how the types are mixed.
fn matvec(
    w: &GpuTensor,
    x: &DeviceBuffer<f32>,
    out: &DeviceBuffer<f32>,
    n: usize,
    q8: &QAct,
    stream: &Stream,
) -> Result<()> {
    // A fresh input invalidates whatever quantization is sitting in the
    // scratch; it is rebuilt lazily by the first call that can use it, so a
    // group whose weights are all float types never pays for quantization.
    q8.forget();
    matvec_reuse(w, x, out, n, q8, stream)
}

/// [`matvec`] of several matrices against the same fresh `x`, each into its
/// own buffer. Those the wide kernels take (decode, verify; [`one_launch`]) go
/// in one launch; anything else runs one by one, as matvec and matvec_reuse
/// would.
fn matvec_group(ws: &[(&GpuTensor, &DeviceBuffer<f32>)], x: &DeviceBuffer<f32>, n: usize, q8: &QAct,
    stream: &Stream) -> Result<()> {
    q8.forget();
    matvec_group_reuse(ws, x, n, q8, stream)
}

/// Whether an attention layer whose query matrix has each head's output gate
/// behind its query computes the two apart, with k and v, in one launch
/// ([`one_launch`]).
fn gated_queries(a: &crate::model::AttentionWeights, n: usize, q8: &QAct) -> bool {
    // The variables that name another layout.
    let plain = ["AIRUN_ATTN_GATE_BLOCKED", "AIRUN_ATTN_GATE_FIRST"].iter().all(|k| std::env::var_os(k).is_none());
    plain && n <= 8 && one_launch(&[&a.q, &a.q, &a.k, &a.v], n, q8)
}

/// Whether [`launch_group`] takes these matrices against `n` quantized tokens:
/// all Q6_K of one row size, or with 2 to 8 tokens any of the wide kernels'
/// types (ops::matvec_wide_group).
fn one_launch(ws: &[&GpuTensor], n: usize, q8: &QAct) -> bool {
    let Some(w0) = ws.first() else { return false };
    ws.iter().all(|w| w.k == w0.k && w.global_scale == 1.0 && w.n_experts <= 1 && !on_cpu(w) && takes_q8(w, n))
        && (all_q6k(ws, n, q8) || ops::matvec_wide_group_takes(
            &ws.iter().map(|w| wide_mat(w, w.ptr(), std::ptr::null_mut(), w.rows, 0)).collect::<Vec<_>>(),
            q8.buf.as_ptr().cast(), w0.k, n))
}

/// Whether ops::matvec_q6k_group takes these matrices.
fn all_q6k(ws: &[&GpuTensor], n: usize, q8: &QAct) -> bool {
    ws.iter().all(|w| w.kernel_type().0 == 14 && w.row_bytes == ws[0].row_bytes)
        && ops::matvec_q6k_group_takes(&ws.iter().map(|w| w.ptr()).collect::<Vec<_>>(),
            &ws.iter().map(|w| w.rows).collect::<Vec<_>>(), q8.buf.as_ptr().cast(), ws[0].k, n, ws[0].row_bytes)
}

/// `rows` rows of `w` from `at`, `run` at a time, and where their products go.
fn wide_mat(w: &GpuTensor, at: *const std::ffi::c_void, y: *mut std::ffi::c_void, rows: usize, run: usize)
    -> ops::WideMat {
    ops::WideMat { ty: w.kernel_type(), w: at, y, rows, row_bytes: w.row_bytes, run }
}

/// The products of [`one_launch`]'s matrices `ws`, whole or in part (`mats`,
/// one each), with `x`.
fn launch_group(ws: &[&GpuTensor], mats: &[ops::WideMat], x: &DeviceBuffer<f32>, n: usize, q8: &QAct, stream: &Stream)
    -> Result<()> {
    let k = ws[0].k;
    if !q8.valid.get() {
        ops::quantize_act(x.as_ptr(), q8.buf.as_mut_ptr(), n * k, stream)?;
        q8.valid.set(true);
    }
    let xq = q8.buf.as_ptr().cast();
    if all_q6k(ws, n, q8) {
        return Ok(ops::matvec_q6k_group(&mats.iter().map(|m| m.w).collect::<Vec<_>>(),
            &mats.iter().map(|m| m.y).collect::<Vec<_>>(), &mats.iter().map(|m| m.rows).collect::<Vec<_>>(),
            &mats.iter().map(|m| m.run).collect::<Vec<_>>(), 0, xq, k, n, ws[0].row_bytes, stream)?);
    }
    Ok(ops::matvec_wide_group(mats, xq, k, n, stream)?)
}

/// Whether an attention layer's output gate and the quantized input of its
/// output projection are one launch for `n` tokens (hybrid::sigmoid_gate_q8).
fn gated_q8(a: &crate::model::AttentionWeights, n: usize, cfg: &Config, q8: &QAct) -> bool {
    cfg.attn_output_gate && n <= 8 && cfg.head_dim % 32 == 0 && cfg.head_dim <= 1024 && !on_cpu(&a.output)
        && takes_q8(&a.output, n) && !fp4_prefill(&a.output, n, q8) && a.output.k == cfg.n_head * cfg.head_dim
        && std::env::var_os("AIRUN_ATTN_NO_GATE").is_none()
}

/// [`matvec_group`] whose `x` may be quantized in `q8` already.
fn matvec_group_reuse(ws: &[(&GpuTensor, &DeviceBuffer<f32>)], x: &DeviceBuffer<f32>, n: usize, q8: &QAct,
    stream: &Stream) -> Result<()> {
    let all: Vec<&GpuTensor> = ws.iter().map(|&(w, _)| w).collect();
    if all.len() >= 2 && one_launch(&all, n, q8) {
        let mats: Vec<_> = ws.iter().map(|(w, o)| wide_mat(w, w.ptr(), o.as_mut_ptr().cast(), w.rows, 0)).collect();
        return launch_group(&all, &mats, x, n, q8, stream);
    }
    for &(w, out) in ws {
        matvec_reuse(w, x, out, n, q8, stream)?;
    }
    Ok(())
}

/// Whether [`matvec_reuse`] multiplies `w` against `n` tokens on quantized
/// activations (the integer kernels) rather than the f32 input.
fn takes_q8(w: &GpuTensor, n: usize) -> bool {
    if matvec_f32_forced() {
        return false;
    }
    let ty = w.kernel_type();
    if n == 1 {
        q8_decode(w)
    } else if ops::matvec_q8_decode_only(ty) {
        // 64+ tokens: MMQ for the grid IQ types, fp16 WMMA for the others.
        (n <= ops::Q8_DECODE_ONLY_MAX && ty.prefers_q8_decode()) || ops::matvec_q8_iq_mmq(ty)
    } else {
        (n < 64 || ops::mmq_supported()) && ops::matvec_supports_q8(ty)
    }
}

/// [`matvec`] whose `x` is the same buffer and contents as the previous call's
/// -- the point is to not re-quantize when q, k and v all project the same
/// normalized activation.
fn matvec_reuse(
    w: &GpuTensor,
    x: &DeviceBuffer<f32>,
    out: &DeviceBuffer<f32>,
    n: usize,
    q8: &QAct,
    stream: &Stream,
) -> Result<()> {
    matvec_prefix(w, w.rows, x, out, n, q8, stream)
}

/// [`matvec_reuse`] of a matrix's first `rows` rows.
fn matvec_prefix(w: &GpuTensor, rows: usize, x: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, n: usize, q8: &QAct,
    stream: &Stream) -> Result<()> {
    // Which kernel serves which batch size, all of it measured:
    //   n == 1     exact f32 -- decode is bandwidth-bound on the weights, the
    //              same bytes move either way, and skipping the quantize
    //              launches measured faster (148 vs 133 tok/s, Q8_0 1.7B).
    //              This also keeps generation bit-identical to the reference.
    //              NVFP4 is the exception (prefers_q8_decode): at 4.5 bits the
    //              f32 vector, not the weights, is what each warp reads most.
    //   2..63      dp4a on quantized activations, when the type has a kernel.
    //   64+        int8 tensor cores (MMQ) on sm_80+ for the same types.
    //              Other types and older GPUs go to ops::matvec's fp16
    //              tensor-core kernel.
    if on_cpu(w) {
        return cpu_matvec(w, x, out, n, q8, stream);
    }
    if fp4_prefill(w, n, q8) {
        let buf = q8.fp4.as_ref().expect("checked by fp4_prefill");
        if !q8.fp4_valid.get() {
            ops::quantize_act_nvfp4(x.as_ptr(), buf.as_mut_ptr(), n, w.k, stream)?;
            q8.fp4_valid.set(true);
        }
        ops::matmul_nvfp4(w.ptr(), w.row_bytes, buf.as_ptr(), out.as_mut_ptr(), w.k, rows, n, stream)?;
        return apply_global_scale(w, rows, out.as_mut_ptr(), n, stream);
    }
    matvec_at(w, rows, x, out.as_mut_ptr(), n, q8, stream)
}

/// [`matvec_prefix`] of a matrix in VRAM, on the kernels for any batch size, to an address.
fn matvec_at(w: &GpuTensor, rows: usize, x: &DeviceBuffer<f32>, out: *mut std::ffi::c_void, n: usize, q8: &QAct,
    stream: &Stream) -> Result<()> {
    if takes_q8(w, n) {
        if !q8.valid.get() {
            ops::quantize_act(x.as_ptr(), q8.buf.as_mut_ptr(), n * w.k, stream)?;
            q8.valid.set(true);
        }
        ops::matvec_q8(
            w.kernel_type(),
            w.ptr(),
            q8.buf.as_ptr(),
            out,
            w.k,
            rows,
            n,
            w.row_bytes,
            stream,
        )?;
        return apply_global_scale(w, rows, out, n, stream);
    }
    ops::matvec(
        w.kernel_type(),
        w.ptr(),
        x.as_ptr(),
        out,
        w.k,
        rows,
        n,
        w.row_bytes,
        stream,
    )?;
    apply_global_scale(w, rows, out, n, stream)
}

/// NVFP4 weights are stored ~1e-4 of their true magnitude; the per-tensor
/// global scale (see `GpuTensor::global_scale`, read from the file's
/// `<base>.scale` sidecar) restores it. Without it the dequant is thousands
/// of times too large and the hidden states overflow to NaN. A no-op for every
/// non-NVFP4 weight, whose scale is 1.0.
fn apply_global_scale(w: &GpuTensor, rows: usize, out: *mut std::ffi::c_void, n: usize, stream: &Stream) -> Result<()> {
    if w.global_scale != 1.0 {
        ops::scale(out, w.global_scale, n * rows, stream)?;
    }
    Ok(())
}

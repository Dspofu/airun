//! The output head of a verify on two GPUs.
//!
//! Where one GPU runs every layer and another holds the output matrix (and the
//! drafting head, and maybe a pool of experts, expert_pool.rs), the first sat
//! idle while the second read the whole matrix, the largest a verify reads:
//! 1.2 ms for Qwen4 Flash-Next's 497 MiB on an RTX 5060 Ti. Here the GPU of the
//! layers holds a copy of the matrix's last rows and scores those tokens itself.
//! It also makes the final mix, so the mixed rows (n_embd wide) are what the
//! other one waits for, not the hyper-connection streams they come from, four
//! times as wide on this model; those follow, for the drafts, beside the
//! products. Both cross in host memory with a mark behind them that the
//! receiver's kernels wait for (kernels/relay.cu). Each GPU picks its own best
//! candidates and the host merges them.
//!
//! The other GPU scores the tokens the drafts choose from. Its candidates are
//! there long before the layers' GPU's and say nearly always what all of them
//! will: the next drafts start on the strength of them, and are dropped when
//! the whole vocabulary says otherwise ([`Runtime::head_preview`]).
//!
//! The layers' GPU holds up the next pass with its part where a step has one
//! draft. It holds a Q6_K matrix in two parts and reads the 39% with the high
//! bits of every weight, then all of the few rows whose logit may be among the
//! best ([`Look`], kernels/head_look.cu); the whole product runs where the
//! sampler wants every logit.
//!
//! AIRUN_NO_HEAD_SHARE=1 leaves the head to the GPU that holds it,
//! AIRUN_NO_HEAD_PREVIEW=1 waits for both parts before the next drafts,
//! AIRUN_NO_HEAD_LOOK=1 reads every row whole.

use super::*;
use crate::sample::SPARSE_CANDIDATES;
use airun_cuda::{head_look, relay};

pub(super) struct HeadShare {
    /// The shard with the model's last layer.
    si: usize,
    /// The other GPU scores the tokens below this one.
    pub(super) split: usize,
    /// The most tokens of a verify it has room for.
    rows: usize,
    /// The output matrix from row `split` on (its rows' high parts with
    /// `look`), and the final mix.
    weight: GpuTensor,
    look: Option<Look>,
    mix: crate::model::HcMix,
    logits: DeviceBuffer<f32>,
    best: DeviceBuffer<f32>,
    scratch: DeviceBuffer<f32>,
    best_host: airun_cuda::PinnedBuffer<f32>,
    /// The other GPU's own candidates.
    rest: (DeviceBuffer<f32>, DeviceBuffer<f32>, airun_cuda::PinnedBuffer<f32>),
    relay: Relay,
    /// `split` is where the drafts' vocabulary ends, and the other GPU scores
    /// the drafts' extra rows too: its candidates, there long before this
    /// GPU's, tell nearly always what the whole vocabulary's will
    /// ([`Runtime::head_preview`]).
    preview: bool,
    /// The extra rows' tokens, as the last verify scored them.
    extra: Vec<i32>,
    /// Not negative once the candidates are in RAM: the other GPU's
    /// ([`REST`]) and this one's ([`HERE`]). And a 1 on either GPU.
    landed: airun_cuda::PinnedBuffer<i32>,
    one: [DeviceBuffer<i32>; 2],
}

const REST: usize = 0;
const HERE: usize = 1;

/// The rows' low parts, and what a look at the high ones leaves beside the
/// estimates: the bounds, the ranking of the estimates, its scratch and the
/// exact logits it leads to.
struct Look {
    low: DeviceBuffer<u8>,
    upper: DeviceBuffer<f32>,
    ranked: DeviceBuffer<f32>,
    scratch: DeviceBuffer<f32>,
    floor: DeviceBuffer<f32>,
    /// The last verify's logits are those of every token.
    whole: std::cell::Cell<bool>,
}

// A look gets no more of a row's best logits right than that.
const _: () = assert!(SPARSE_CANDIDATES <= head_look::TOP);

/// Bytes of a row's two parts, where a GPU looks at the `take` rows of the
/// head it scores before it reads them: `k` weights of type `ty`, up to `rows`
/// tokens.
pub(super) fn look_bytes(k: usize, ty: ops::KernelType, take: usize, rows: usize) -> Option<(usize, usize)> {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| std::env::var("AIRUN_NO_HEAD_LOOK").is_ok_and(|v| v.trim() != "0"));
    let fits = take >= head_look::MIN_ROWS && take % head_look::PARTS == 0 && rows <= head_look::TOKENS;
    head_look::row_bytes(k).filter(|_| !off && ty == ops::Q6_K && fits)
}

/// A verify's rows and streams on their way to the other GPU (relay.cu).
struct Relay {
    /// The mixed rows: Q8 blocks where bit n of `blocks` says so for a verify
    /// of n tokens, else floats.
    rows: airun_cuda::PinnedBuffer<f32>,
    blocks: std::cell::Cell<u64>,
    /// The streams as halves, for the drafts alone, and there, as they came.
    streams: airun_cuda::PinnedBuffer<u8>,
    kept: DeviceBuffer<u8>,
    /// The marks of the two, and the flag that they did not come in time
    /// ([`ROWS`], [`STREAMS`], [`STOP`]).
    marks: airun_cuda::PinnedBuffer<u32>,
    /// What the flag starts as ([`airun_cuda::pool::patience`]).
    patience: u32,
    /// How many were sent (the streams' with a word for the kernel), and taken.
    sent: DeviceBuffer<u32>,
    taken: DeviceBuffer<u32>,
    /// A verify was started and its results are not in yet.
    open: std::cell::Cell<bool>,
    /// Drafts have written over the last verify's logits there.
    stale: std::cell::Cell<bool>,
    /// The other GPU may start to look out for the rows.
    near: airun_cuda::Event,
}

/// Words of [`Relay::marks`], a cache line apart.
const ROWS: usize = 0;
const STREAMS: usize = 16;
const STOP: usize = 32;

impl Relay {
    /// For verifies of up to `rows` tokens of `count` streams of `d` values.
    /// `near`: the GPU that says when to look out for them.
    fn new(rows: usize, count: usize, d: usize, home: &Stream, out: &Stream, near: i32) -> Result<Self> {
        let bytes = airun_cuda::relay::packed_bytes(rows * count, d);
        device::set_device(near)?;
        let near = airun_cuda::Event::new()?;
        device::set_device(home.device())?;
        let sent = DeviceBuffer::zeroed(home.device(), 3, home)?;
        device::set_device(out.device())?;
        let mut relay = Relay {
            rows: airun_cuda::PinnedBuffer::new(rows * d)?,
            blocks: Default::default(),
            streams: airun_cuda::PinnedBuffer::new(bytes)?,
            kept: DeviceBuffer::new(out.device(), bytes)?,
            marks: airun_cuda::PinnedBuffer::new(STOP + 1)?,
            patience: airun_cuda::pool::patience(&[home.device(), out.device()]),
            sent,
            taken: DeviceBuffer::zeroed(out.device(), 2, out)?,
            open: Default::default(),
            stale: Default::default(),
            near,
        };
        relay.clear();
        Ok(relay)
    }

    fn clear(&mut self) {
        self.marks.as_mut_slice().fill(0);
        self.marks.as_mut_slice()[STOP] = self.patience;
    }

    /// Bytes of the mixed rows of `n` tokens.
    fn row_bytes(&self, n: usize, d: usize) -> usize {
        let blocks = self.blocks.get() >> (n % 64) & 1 == 1;
        if blocks { (n * d / 32 * ops::Q8_BLOCK).next_multiple_of(16) } else { n * d * std::mem::size_of::<f32>() }
    }

    fn mark(&self, which: usize, device: i32) -> Result<*mut std::ffi::c_void> {
        // SAFETY: one of its words.
        Ok(unsafe { self.marks.device_ptr(device)?.cast::<u32>().add(which) }.cast_mut().cast())
    }

    fn gave_up(&self) -> bool {
        // SAFETY: a live pinned word that a kernel may write.
        unsafe { std::ptr::read_volatile(&self.marks.as_slice()[STOP]) & airun_cuda::pool::LOST != 0 }
    }

    /// Forgets a verify that failed: both sides count from the start again.
    fn settle(&mut self, home: &Stream, out: &Stream) -> Result<()> {
        for (stream, count) in [(out, &self.taken), (home, &self.sent)] {
            device::set_device(stream.device())?;
            stream.synchronize()?;
            count.fill_zero(stream)?;
            stream.synchronize()?;
        }
        self.clear();
        self.open.set(false);
        Ok(())
    }
}

fn disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_HEAD_SHARE").is_ok_and(|v| v.trim() != "0"))
}

/// Rows `rows` of `t`, read back to the host and written to `device`.
fn copy_rows(t: &GpuTensor, rows: std::ops::Range<usize>, from: &Stream, device: i32, to: &Stream) -> Result<GpuTensor> {
    const PART: usize = 32 << 20;
    let bytes = rows.len() * t.row_bytes;
    device::set_device(device)?;
    let data = DeviceBuffer::<u8>::new(device, bytes)?;
    let mut part = airun_cuda::PinnedBuffer::<u8>::new(bytes.min(PART))?;
    for at in (0..bytes).step_by(PART) {
        let len = (bytes - at).min(PART);
        device::set_device(t.device)?;
        t.data.copy_to_host_at(rows.start * t.row_bytes + at, &mut part.as_mut_slice()[..len], from)?;
        from.synchronize()?;
        device::set_device(device)?;
        data.copy_from_host_at(at, &part.as_slice()[..len], to)?;
        to.synchronize()?;
    }
    Ok(GpuTensor {
        data,
        host_experts: None,
        mapped: None,
        ty: t.ty,
        k: t.k,
        rows: rows.len(),
        row_bytes: t.row_bytes,
        expert_stride: 0,
        n_experts: 0,
        device,
        global_scale: t.global_scale,
        expert_scale: None,
        ram: None,
    })
}

/// [`copy_rows`] of Q6_K rows as their high parts, `bytes.0` a row, and their
/// low ones, `bytes.1` a row.
fn copy_rows_parted(t: &GpuTensor, rows: std::ops::Range<usize>, bytes: (usize, usize), from: &Stream, device: i32,
    to: &Stream) -> Result<(GpuTensor, DeviceBuffer<u8>)> {
    const PART: usize = 16 << 10;
    device::set_device(device)?;
    let (high, low) = (DeviceBuffer::<u8>::new(device, rows.len() * bytes.0)?, DeviceBuffer::<u8>::new(device, rows.len() * bytes.1)?);
    let most = rows.len().min(PART);
    let pinned = |n: usize| airun_cuda::PinnedBuffer::<u8>::new(most * n);
    let (mut whole, mut hi, mut lo) = (pinned(t.row_bytes)?, pinned(bytes.0)?, pinned(bytes.1)?);
    for at in (0..rows.len()).step_by(PART) {
        let n = (rows.len() - at).min(PART);
        device::set_device(t.device)?;
        t.data.copy_to_host_at((rows.start + at) * t.row_bytes, &mut whole.as_mut_slice()[..n * t.row_bytes], from)?;
        from.synchronize()?;
        head_look::split_rows(&whole.as_slice()[..n * t.row_bytes], t.k, &mut hi.as_mut_slice()[..n * bytes.0],
            &mut lo.as_mut_slice()[..n * bytes.1]);
        device::set_device(device)?;
        high.copy_from_host_at(at * bytes.0, &hi.as_slice()[..n * bytes.0], to)?;
        low.copy_from_host_at(at * bytes.1, &lo.as_slice()[..n * bytes.1], to)?;
        to.synchronize()?;
    }
    Ok((GpuTensor {
        data: high,
        host_experts: None,
        mapped: None,
        ty: t.ty,
        k: t.k,
        rows: rows.len(),
        row_bytes: bytes.0,
        expert_stride: 0,
        n_experts: 0,
        device,
        global_scale: t.global_scale,
        expert_scale: None,
        ram: None,
    }, low))
}

/// The first token the other GPU leaves to the GPU of the layers if the
/// drafts are to start on its candidates: the end of the drafts' own
/// vocabulary. None where they cannot.
///
/// The other GPU drafts, and nothing else does then. Sharing the whole head
/// evenly had it done sooner (0.8 ms for Flash-Next's 521 MB on two RTX
/// 5060 Ti instead of 1.2), but the drafts waited for all of it.
fn preview_split(vocab: usize, ty: ops::KernelType) -> Option<usize> {
    let split = draft_words::draft_vocab(vocab, true);
    let off = std::env::var("AIRUN_NO_HEAD_PREVIEW").is_ok_and(|v| v.trim() != "0");
    (!off && draft_words::draft_extra_rows() > 0 && split <= vocab / 4 && split % 32 == 0 && ty == ops::Q6_K)
        .then_some(split)
}

/// How many of the output matrix's rows GPU `home`, the layers', scores: all
/// but the drafts' vocabulary where the drafts can start on that alone, else
/// by the two GPUs' speeds. None for no row.
fn rows_taken(vocab: usize, ty: ops::KernelType, home: i32, out: i32) -> Option<usize> {
    let score = |d: i32| device::device(d).ok().map(|d| d.perf_score());
    let (a, b) = (score(home)?, score(out)?);
    let take = match preview_split(vocab, ty) {
        Some(split) => vocab - split,
        None => ((vocab as f64 * a / (a + b)) as usize / 1024 * 1024).min(vocab - 1024),
    };
    (take > 0).then_some(take)
}

/// VRAM that takes there: the rows, `rows` tokens' scores of them, and the
/// final mix (`mix` bytes).
fn taken_bytes(take: usize, row_bytes: usize, rows: usize, mix: u64) -> u64 {
    crate::config::vram_alloc_bytes((take * row_bytes) as u64)
        + crate::config::vram_alloc_bytes((rows * take * std::mem::size_of::<f32>()) as u64) + mix + (8 << 20)
}

/// What the layers' GPU `home` will hold of the output head on GPU `out` when
/// drafting `draft` tokens a step, for a plan made before the model is loaded.
pub fn head_share_bytes(gguf: &airun_gguf::GgufFile, config: &Config, draft: usize, home: i32, out: i32) -> u64 {
    let Some(t) = gguf.tensor("output.weight") else { return 0 };
    if disabled() || draft == 0 || config.hc.is_none() || spec::sparse_off() {
        return 0;
    }
    // A 16-bit head goes in as Q8_0, split by the GPUs' speeds like any but Q6_K.
    let bytes = crate::model::head_q8_bytes(gguf).map_or(t.nbytes, |(_, q8)| q8);
    let mix = gguf.tensors().iter().filter(|t| t.name.starts_with("output_hc")).map(|t| t.nbytes).sum();
    let ty = ops::KernelType(t.ty.id() as i32);
    rows_taken(config.vocab_size, ty, home, out).map_or(0, |take| {
        // In two parts: a second row of floats a token, the bounds.
        let (row, floats) = match look_bytes(config.n_embd, ty, take, draft + 1) {
            Some((hi, lo)) => (hi + lo, 2),
            None => (bytes as usize / config.vocab_size, 1),
        };
        taken_bytes(take, row, floats * (draft + 1), mix)
    })
}

impl Runtime {
    /// How many of the output matrix's rows the GPU of the layers is to score;
    /// None where the head stays whole.
    fn head_share_plan(&self) -> Option<usize> {
        let cfg = &self.model.config;
        let (home, out) = match &self.states[..] {
            [.., home, out] if out.layers.is_empty() && !home.layers.is_empty() => (home, out),
            _ => return None,
        };
        let w = self.model.output_tensor();
        if disabled() || !self.speculates() || self.model.hc_head.is_none() || spec::sparse_off()
            || w.ram.is_some() || w.data.is_empty() || w.device != out.device || w.n_experts > 1 {
            return None;
        }
        ops::topk_scratch(self.draft + 1, cfg.vocab_size, SPARSE_CANDIDATES)?;
        rows_taken(cfg.vocab_size, w.kernel_type(), home.device, out.device)
    }

    /// Gives the GPU of the layers its part of the head.
    pub(crate) fn head_share_init(&mut self) -> Result<()> {
        let Some(take) = self.head_share_plan() else { return Ok(()) };
        let cfg = &self.model.config;
        let (vocab, d, hw) = (cfg.vocab_size, cfg.n_embd, cfg.head_width());
        let si = self.states.len() - 2;
        let (home, out) = (&self.states[si], &self.states[si + 1]);
        let (rows, split, k) = (self.draft + 1, vocab - take, SPARSE_CANDIDATES);
        let preview = preview_split(vocab, self.model.output_tensor().kernel_type()) == Some(split);
        let most = split + if preview { draft_words::draft_extra_rows() } else { 0 };
        let Some(from) = self.model.hc_head.as_ref() else { return Ok(()) };
        let (Some(f0), Some(f1)) = (ops::topk_scratch(rows, take, k), ops::topk_scratch(rows, most, k)) else {
            return Ok(());
        };
        device::set_device(home.device)?;
        let mut norm = airun_cuda::PinnedBuffer::<f32>::new(from.norm.len())?;
        device::set_device(out.device)?;
        from.norm.copy_to_host(norm.as_mut_slice(), &out.stream)?;
        out.stream.synchronize()?;
        let copy = |t: &GpuTensor, r| copy_rows(t, r, &out.stream, home.device, &home.stream);
        let mix = crate::model::HcMix {
            norm: DeviceBuffer::from_slice(home.device, norm.as_slice(), &home.stream)?,
            down: copy(&from.down, 0..from.down.rows)?,
            up: copy(&from.up, 0..from.up.rows)?,
            inject: None,
        };
        let w = self.model.output_tensor();
        let bytes = look_bytes(d, w.kernel_type(), take, rows).filter(|_| w.global_scale == 1.0);
        let parted = ops::topk_scratch(rows * head_look::PARTS, take / head_look::PARTS, head_look::TOP);
        let (weight, look) = match bytes.zip(parted) {
            Some((bytes, scratch)) => {
                let (weight, low) = copy_rows_parted(w, split..vocab, bytes, &out.stream, home.device, &home.stream)?;
                (weight, Some(Look {
                    low,
                    upper: DeviceBuffer::new(home.device, rows * take)?,
                    ranked: DeviceBuffer::new(home.device, rows * head_look::RANKED)?,
                    scratch: DeviceBuffer::new(home.device, scratch)?,
                    floor: DeviceBuffer::new(home.device, rows * head_look::FLOOR)?,
                    whole: Default::default(),
                }))
            }
            None => (copy(w, split..vocab)?, None),
        };
        home.stream.synchronize()?;
        let best = |dev: i32, f: usize| -> Result<_> {
            device::set_device(dev)?;
            Ok((DeviceBuffer::new(dev, 2 * rows * k)?, DeviceBuffer::new(dev, f)?,
                airun_cuda::PinnedBuffer::new(2 * rows * k)?))
        };
        let rest = best(out.device, f1)?;
        let (best, scratch, best_host) = best(home.device, f0)?;
        let one = [DeviceBuffer::from_slice(out.device, &[1], &out.stream)?,
            DeviceBuffer::from_slice(home.device, &[1], &home.stream)?];
        let near = self.pool.as_ref().map_or(home.device, |p| p.stream().device());
        let relay = Relay::new(rows, hw / d, d, &home.stream, &out.stream, near)?;
        self.head_share = Some(HeadShare {
            si, split, rows, weight, look, mix, best, scratch, best_host, rest, preview, one, relay,
            logits: DeviceBuffer::new(home.device, rows * take)?,
            extra: Vec::new(),
            landed: airun_cuda::PinnedBuffer::new(2)?,
        });
        Ok(())
    }

    /// The share, when a verify of `n` tokens is to use it.
    pub(super) fn shared_head(&self, n: usize) -> Option<&HeadShare> {
        self.head_share.as_ref().filter(|h| n <= h.rows)
    }

    /// Behind the last layer: the streams, which the drafts read, then the
    /// final mix and its rows, on their way to the other GPU.
    pub(super) fn head_share_send(&self, n: usize) -> Result<()> {
        let Some(h) = self.shared_head(n) else { return Ok(()) };
        let cfg = &self.model.config;
        let st = &self.states[h.si];
        let (d, r) = (cfg.n_embd, &h.relay);
        self.hc_settle(h.si, cfg)?;
        st.fork.record(&st.stream)?;
        st.side.wait_for(&st.fork)?;
        relay::pack(r.streams.device_ptr(st.device)?.cast_mut(), st.x.as_ptr(), n * cfg.head_width() / d, d,
            r.sent.offset_ptr(1), r.mark(STREAMS, st.device)?, &st.side)?;
        st.join.record(&st.side)?;
        self.hc_mix(h.si, &h.mix, false, n, cfg)?;
        // A quarter of the bytes, and what the product would make of the rows.
        let blocks = (2..64).contains(&n) && st.q8act.mixed.get() && (h.look.is_some() || takes_q8(&h.weight, n));
        r.blocks.set(r.blocks.get() & !(1 << (n % 64)) | u64::from(blocks) << (n % 64));
        let rows = if blocks { st.q8act.buf.as_ptr() } else { st.xb.as_ptr() };
        relay::post(r.rows.device_ptr(st.device)?.cast_mut(), rows, r.row_bytes(n, d), r.sent.as_mut_ptr(),
            r.mark(ROWS, st.device)?, &st.stream)?;
        Ok(st.stream.wait_for(&st.join)?)
    }

    /// Before the last layers: the other GPU looks out for the rows from here
    /// on, or once it is done as a pool of experts, whose kernels need the link
    /// to the host for themselves.
    pub(super) fn head_share_near(&self) -> Result<()> {
        let Some(h) = self.head_share.as_ref() else { return Ok(()) };
        let from = self.pool.as_ref().map_or(&self.states[h.si].stream, |p| p.stream());
        let to = &self.states[h.si + 1].stream;
        device::set_device(from.device())?;
        h.relay.near.record(from)?;
        device::set_device(to.device())?;
        to.wait_for(&h.relay.near)?;
        Ok(device::set_device(self.states[h.si].device)?)
    }

    /// The candidates among this GPU's tokens, on their way to the host;
    /// `whole`: and every token's logit, for a sampler that wants them.
    pub(super) fn head_share_score(&mut self, n: usize, whole: bool) -> Result<()> {
        let Some(h) = self.head_share.as_mut() else { return Ok(()) };
        let st = &self.states[h.si];
        let k = SPARSE_CANDIDATES;
        st.q8act.start_block();
        match h.look.as_ref() {
            Some(look) => {
                let p = h.product(look, st, n)?;
                if whole {
                    head_look::exact(&p, None, h.logits.as_mut_ptr().cast(), &st.stream)?;
                } else {
                    head_look::look(&p, h.logits.as_mut_ptr(), look.upper.as_mut_ptr(), &st.stream)?;
                    ops::topk_rows(h.logits.as_ptr(), n * head_look::PARTS, h.weight.rows / head_look::PARTS, head_look::TOP,
                        look.ranked.as_mut_ptr(), look.scratch.as_mut_ptr(), &st.stream)?;
                    let among = (look.upper.as_ptr(), look.ranked.as_ptr(), look.floor.as_mut_ptr());
                    head_look::exact(&p, Some(among), h.logits.as_mut_ptr().cast(), &st.stream)?;
                }
            }
            None => matvec_reuse(&h.weight, &st.xb, &h.logits, n, &st.q8act, &st.stream)?,
        }
        ops::topk_rows(h.logits.as_ptr(), n, h.weight.rows, k, h.best.as_mut_ptr(), h.scratch.as_mut_ptr(), &st.stream)?;
        h.post(HERE, st.device, &h.best, &h.best_host, n, &st.stream)
    }

    /// The other GPU's part, queued ahead: it waits for the mixed rows and
    /// scores its tokens while the streams follow into x, where the drafts read
    /// them. `whole`: every logit, as in [`Self::head_share_score`].
    pub(super) fn head_share_rest(&self, n: usize, whole: bool) -> Result<()> {
        let Some(h) = self.head_share.as_ref() else { return Ok(()) };
        let cfg = &self.model.config;
        let st = &self.states[h.si + 1];
        let (d, r) = (cfg.n_embd, &h.relay);
        let stop = r.mark(STOP, st.device)?;
        st.q8act.forget();
        let blocks = r.blocks.get() >> (n % 64) & 1 == 1;
        let rows = if blocks { st.q8act.buf.as_mut_ptr() } else { st.xb.as_mut_ptr() };
        relay::take(rows, r.rows.device_ptr(st.device)?, r.row_bytes(n, d), r.taken.as_mut_ptr(), r.mark(ROWS, st.device)?,
            stop, &st.stream)?;
        st.q8act.valid.set(blocks);
        st.fork.record(&st.stream)?;
        st.side.wait_for(&st.fork)?;
        let streams = n * cfg.head_width() / d;
        relay::take(r.kept.as_mut_ptr(), r.streams.device_ptr(st.device)?, relay::packed_bytes(streams, d),
            r.taken.offset_ptr(1), r.mark(STREAMS, st.device)?, stop, &st.side)?;
        relay::unpack(st.x.as_mut_ptr(), r.kept.as_ptr(), streams, d, &st.side)?;
        st.join.record(&st.side)?;
        self.head_share_rest_score(n, whole)?;
        Ok(st.stream.wait_for(&st.join)?)
    }

    /// The candidates among the other GPU's tokens, from rows it has; `whole`:
    /// and every token's logit.
    fn head_share_rest_score(&self, n: usize, whole: bool) -> Result<()> {
        let (Some(h), Some(sp)) = (self.head_share.as_ref(), self.spec.as_ref()) else { return Ok(()) };
        let (d, k, logits) = (self.model.config.n_embd, SPARSE_CANDIDATES, &sp.logits);
        let st = &self.states[h.si + 1];
        let w = self.model.output_tensor();
        let words = sp.words.as_ref().filter(|_| h.preview);
        let e = words.map_or(0, |x| x.tokens().len());
        match words {
            Some(x) => {
                if !st.q8act.valid.get() {
                    ops::quantize_act(st.xb.as_ptr(), st.q8act.buf.as_mut_ptr(), n * d, &st.stream)?;
                    st.q8act.valid.set(true);
                }
                let xq = st.q8act.buf.as_ptr().cast();
                if whole || !x.best(xq, d, n, logits, &st.stream)? {
                    ops::matvec_q6k_group(&[w.ptr(), x.rows()], &[logits.as_mut_ptr(), logits.offset_ptr(h.split)],
                        &[h.split, e], &[0, 0], h.split + e, xq, d, n, w.row_bytes, &st.stream)?;
                }
            }
            None => matvec_prefix(w, h.split, &st.xb, logits, n, &st.q8act, &st.stream)?,
        }
        let (best, scratch, _) = &h.rest;
        ops::topk_rows(logits.as_ptr(), n, h.split + e, k, best.as_mut_ptr(), scratch.as_mut_ptr(), &st.stream)?;
        h.post(REST, st.device, best, &h.rest.2, n, &st.stream)
    }

    /// Takes back drafts begun on a verdict that did not hold: once the other
    /// GPU is done with them, the verify's streams are in x again, over which
    /// they wrote.
    pub(super) fn head_share_again(&self, n: usize) -> Result<()> {
        let Some(h) = self.head_share.as_ref() else { return Ok(()) };
        let cfg = &self.model.config;
        let st = &self.states[h.si + 1];
        device::set_device(st.device)?;
        st.stream.synchronize()?;
        h.relay.stale.set(true);
        Ok(relay::unpack(st.x.as_mut_ptr(), h.relay.kept.as_ptr(), n * cfg.head_width() / cfg.n_embd, cfg.n_embd,
            &st.stream)?)
    }

    /// The last verify's logits there, every one of them, unless they still
    /// are: drafts begun ahead of the verdict wrote over them, or its score left
    /// some out.
    pub(super) fn head_share_restore(&self, n: usize) -> Result<()> {
        let Some(h) = self.head_share.as_ref().filter(|h| h.relay.stale.replace(false)) else { return Ok(()) };
        let (r, st) = (&h.relay, &self.states[h.si + 1]);
        device::set_device(st.device)?;
        let blocks = r.blocks.get() >> (n % 64) & 1 == 1;
        let rows = if blocks { st.q8act.buf.as_mut_ptr() } else { st.xb.as_mut_ptr() };
        let words = r.row_bytes(n, self.model.config.n_embd) / 4;
        ops::copy_words(rows, words, r.rows.device_ptr(st.device)?, words, words, 1, &st.stream)?;
        st.q8act.forget();
        st.q8act.valid.set(blocks);
        self.head_share_rest_score(n, true)
    }

    /// Every logit of the last verify's `n` rows on the layers' GPU, if its
    /// score left some out.
    pub(super) fn head_share_whole(&self, n: usize) -> Result<()> {
        let Some(h) = self.head_share.as_ref() else { return Ok(()) };
        let Some(look) = h.look.as_ref().filter(|l| !l.whole.replace(true)) else { return Ok(()) };
        let (r, st) = (&h.relay, &self.states[h.si]);
        device::set_device(st.device)?;
        // The rows as they went to the other GPU: a pass since may have
        // written over them here.
        let blocks = r.blocks.get() >> (n % 64) & 1 == 1;
        let rows = if blocks { st.q8act.buf.as_mut_ptr() } else { st.xb.as_mut_ptr() };
        let words = r.row_bytes(n, self.model.config.n_embd) / 4;
        ops::copy_words(rows, words, r.rows.device_ptr(st.device)?, words, words, 1, &st.stream)?;
        st.q8act.forget();
        st.q8act.valid.set(blocks);
        head_look::exact(&h.product(look, st, n)?, None, h.logits.as_mut_ptr().cast(), &st.stream)?;
        st.q8act.forget();
        Ok(())
    }

    /// Before a verify whose candidates [`HeadShare::has_landed`] tells of;
    /// `whole`: with every logit.
    pub(super) fn head_share_expect(&mut self, whole: bool) -> Result<()> {
        let (Some(h), Some(sp)) = (self.head_share.as_mut(), self.spec.as_ref()) else { return Ok(()) };
        if h.relay.open.replace(true) {
            h.relay.settle(&self.states[h.si].stream, &self.states[h.si + 1].stream)?;
            h.relay.open.set(true);
        }
        let words = sp.words.as_ref().filter(|_| h.preview);
        h.relay.stale.set(!whole && words.is_some_and(|x| x.looks()));
        h.landed.as_mut_slice().fill(-1);
        h.extra.clear();
        if let Some(x) = words {
            h.extra.extend_from_slice(x.tokens());
        }
        Ok(())
    }
}

impl HeadShare {
    /// What scores the `n` rows of xb, whose blocks it makes if they are not
    /// there.
    fn product(&self, look: &Look, st: &DeviceState, n: usize) -> Result<head_look::Product> {
        if !st.q8act.valid.get() {
            ops::quantize_act(st.xb.as_ptr(), st.q8act.buf.as_mut_ptr(), n * self.weight.k, &st.stream)?;
            st.q8act.valid.set(true);
        }
        Ok(head_look::Product { hi: self.weight.ptr(), lo: look.low.as_ptr().cast(), xq: st.q8act.buf.as_ptr().cast(),
            k: self.weight.k, rows: self.weight.rows, tokens: n })
    }

    /// Whether the score of a verify leaves tokens out unless it is asked for
    /// `whole` ([`Runtime::head_share_score`]); notes what the next one is.
    pub(super) fn looks(&self, whole: bool) -> bool {
        self.look.as_ref().map(|l| l.whole.set(whole)).is_some()
    }

    /// Candidates `best` of `n` rows to `host`, then their mark.
    fn post(&self, which: usize, device: i32, best: &DeviceBuffer<f32>, host: &airun_cuda::PinnedBuffer<f32>, n: usize,
        stream: &Stream) -> Result<()> {
        // SAFETY: one of the two marks.
        let mark = unsafe { self.landed.device_ptr(device)?.cast::<i32>().add(which) };
        Ok(ops::draft_post(host.device_ptr(device)?.cast_mut(), best.as_ptr(), 2 * n * SPARSE_CANDIDATES,
            mark.cast_mut().cast(), self.one[which].as_ptr(), std::ptr::null_mut(), stream)?)
    }

    pub(super) fn shard(&self) -> usize {
        self.si
    }

    /// The candidates of both GPUs are in RAM, and right.
    pub(super) fn is_over(&self) {
        self.relay.open.set(false);
    }

    /// Whether the other GPU gave up waiting for them.
    pub(super) fn gave_up(&self) -> bool {
        self.relay.gave_up()
    }

    /// Whether the candidates of this GPU (`here`) or the other one are in RAM.
    pub(super) fn has_landed(&self, here: bool) -> bool {
        // SAFETY: a live pinned word, which the verify's graphs write.
        let there = unsafe { std::ptr::read_volatile(&self.landed.as_slice()[if here { HERE } else { REST }]) } >= 0;
        // They were written before it.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        there
    }

    /// Whether the other GPU's candidates are worth looking at before this
    /// one's.
    pub(super) fn previews(&self) -> bool {
        self.preview && !self.extra.is_empty()
    }

    /// The other GPU's candidates of each of `n` rows, best first, as
    /// [`Self::merged`] has them. What a row lacks of SPARSE_CANDIDATES is
    /// `vocab` with its smallest logit: tokens left out are at or below that.
    pub(super) fn seen_first(&self, n: usize, vocab: usize) -> Vec<(u32, f32)> {
        let (list, k) = (self.rest.2.as_slice(), SPARSE_CANDIDATES);
        let mut out = Vec::with_capacity(n * k);
        for r in 0..n {
            let row = |i: usize| (list[n * k + r * k + i].to_bits() as usize, list[r * k + i]);
            out.extend((0..k).map(row).filter_map(|(t, v)| Some((self.rest_token(t)?, v))));
            out.resize((r + 1) * k, (vocab as u32, row(k - 1).1));
        }
        out
    }

    /// The token of row `t` of what the other GPU scored; None past them.
    fn rest_token(&self, t: usize) -> Option<u32> {
        match t.checked_sub(self.split) {
            None => Some(t as u32),
            Some(x) => self.extra.get(x).map(|&t| t as u32),
        }
    }

    /// Floats a row of the other GPU's logits.
    fn rest_width(&self) -> usize {
        self.split + self.extra.len()
    }

    /// This GPU's rows of the output matrix.
    pub(super) fn weight(&self) -> &GpuTensor {
        &self.weight
    }

    /// The best SPARSE_CANDIDATES of each of `n` rows over the whole
    /// vocabulary, as ops::topk_rows orders them: (token, logit), padded with
    /// (`vocab`, -inf).
    pub(super) fn merged(&self, n: usize, vocab: usize) -> Vec<(u32, f32)> {
        let (low, high) = (self.rest.2.as_slice(), self.best_host.as_slice());
        let k = SPARSE_CANDIDATES;
        let mut out = Vec::with_capacity(n * k);
        for r in 0..n {
            // The extra rows are among this GPU's tokens. Whatever the other
            // GPU's list lacks because of them is behind all of it.
            let mut rest = (r * k..(r + 1) * k).map(|i| (low[i], low[n * k + i].to_bits()))
                .filter(|&(_, t)| (t as usize) < self.split).peekable();
            let mut j = r * k;
            for _ in 0..k {
                // An equal logit goes to the smaller token.
                let (v, t) = match rest.next_if(|&(v, _)| v >= high[j]) {
                    Some(best) => best,
                    None => {
                        j += 1;
                        (high[j - 1], high[n * k + j - 1].to_bits() + self.split as u32)
                    }
                };
                out.push(if v > f32::NEG_INFINITY { (t, v) } else { (vocab as u32, v) });
            }
        }
        out
    }

    /// Row `r`'s logits of the tokens the other GPU scored, out of `logits`,
    /// to the host.
    pub(super) fn rest_to_host(&self, logits: &DeviceBuffer<f32>, r: usize, dst: &mut [f32], stream: &Stream)
        -> Result<()> {
        device::set_device(logits.device())?;
        Ok(logits.copy_to_host_at(r * self.rest_width(), dst, stream)?)
    }

    /// Row `r`'s logits of the tokens this GPU scored, to the host.
    pub(super) fn logits_to_host(&self, r: usize, dst: &mut [f32], stream: &Stream) -> Result<()> {
        device::set_device(self.logits.device())?;
        Ok(self.logits.copy_to_host_at(r * self.weight.rows, dst, stream)?)
    }
}

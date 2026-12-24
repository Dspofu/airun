//! A sparse attention's index searched on the pool's GPU (kernels/qsa_share.cu).
//!
//! Each query of a sparse attention layer is scored against a key for every
//! block of the context, to find the cells it attends to. 231k tokens into a
//! conversation of Flash-Next that is 15 MB a layer, read on the GPU that runs
//! the layers and whose memory bandwidth decides how long they take: a quarter
//! of the time of a sparse layer's attention. The GPU with the pool of experts
//! (expert_pool.rs) has nothing to do then.
//!
//! It holds a copy of the active conversation's keys. A speculative verify asks
//! it instead of searching: the queries go there with the keys of the blocks
//! the verify completes, so the copy stays level with the cache, and the blocks
//! to attend to come back while the queries' product still runs. The search is
//! the same kernels on the same numbers, and its answer is the same cells.
//!
//! What other passes leave in the cache, a prompt above all, the copy gets by
//! asynchronous copies between passes ([`Runtime::index_follow`]). Until they
//! are done, and in contexts short enough to be searched in passing, verifies
//! search at home. AIRUN_NO_INDEX_SHARE=1 always does.

use super::*;
use super::expert_pool::ExpertPool;

/// Keys a layer, in bytes, below which a verify searches at home: they are read
/// beside the queries' product in a few microseconds.
const MIN_KEYS: usize = 2 << 20;

/// Bytes a copy takes at a time, all layers together.
const STAGE: usize = 8 << 20;

pub(super) struct IndexShare {
    shape: qsa::Shared,
    /// Where requests lie in the pool's mailbox.
    area: usize,
    /// The keys of the sparse layers, by their place among the home's layers.
    copies: Vec<Option<DeviceBuffer<u16>>>,
    /// Requests, counted by the home and by the pool.
    counts: [DeviceBuffer<u32>; 2],
    // On the pool: a request's queries and their positions, scores and cells.
    q: DeviceBuffer<f32>,
    pos: DeviceBuffer<i32>,
    scores: DeviceBuffer<f32>,
    stride: usize,
    lists: DeviceBuffer<i32>,
    /// Whether the pass being queued asks the pool.
    on: std::cell::Cell<bool>,
    follow: std::cell::RefCell<Follow>,
}

/// How far the copies follow which conversation.
struct Follow {
    slot: usize,
    /// They hold every block that is complete among so many of its tokens.
    tokens: usize,
    /// Runs of blocks (qsa::RUN) under way, all layers' at once.
    way: Option<Way>,
    stage: airun_cuda::PinnedBuffer<u16>,
    out: Stream,
    into: Stream,
    /// The home's stream got to where the keys to be copied are written.
    written: airun_cuda::Event,
}

struct Way {
    runs: std::ops::Range<usize>,
    /// [`Follow::tokens`] once they are there.
    tokens: usize,
    /// They left the home's VRAM.
    staged: bool,
}

impl Follow {
    /// The conversation in `slot` goes on from `tokens` tokens: what the copies
    /// hold past them, or of another one, no longer counts.
    fn cut(&mut self, slot: usize, tokens: usize) {
        let keep = if self.slot == slot { tokens } else { 0 };
        self.slot = slot;
        self.tokens = self.tokens.min(keep);
        if let Some(w) = &mut self.way {
            w.tokens = w.tokens.min(keep);
        }
    }
}

fn disabled() -> bool {
    std::env::var("AIRUN_NO_INDEX_SHARE").is_ok_and(|v| v.trim() != "0")
}

/// The search all sparse layers of `cfg` have in common at context `ctx`; None
/// when they differ, or there are none.
fn shape(cfg: &Config, ctx: usize) -> Option<qsa::Shared> {
    let ix = cfg.indexer.as_ref()?;
    let mut ratios = (0..cfg.n_run_layers()).filter_map(|l| cfg.qsa_ratio(l, ctx));
    let ratio = ratios.next()?;
    let it = qsa::Shared { heads: ix.heads, dim: ix.dim, ratio, width: ix.width(ratio), max_blocks: ctx / ratio };
    let deep = 2 * qsa::pooled_len(it.max_blocks, ix.dim) >= 2 * MIN_KEYS;
    (!disabled() && deep && ratios.all(|r| r == ratio) && it.bytes() > 0).then_some(it)
}

/// VRAM the pool's GPU gives to the search at context `ctx`.
pub fn index_share_bytes(cfg: &Config, ctx: usize) -> u64 {
    let Some(s) = shape(cfg, ctx) else { return 0 };
    let layers = (0..cfg.n_run_layers()).filter(|&l| cfg.qsa_ratio(l, ctx).is_some()).count();
    layers as u64 * crate::config::vram_alloc_bytes(2 * qsa::pooled_len(s.max_blocks, s.dim) as u64)
        + crate::config::vram_alloc_bytes(4 * (qsa::SHARED_TOKENS * qsa::score_stride(s.max_blocks)) as u64)
        + (1 << 20)
}

impl IndexShare {
    /// Bytes of the pool's mailbox for it.
    pub(super) fn area_bytes(cfg: &Config, ctx: usize) -> usize {
        shape(cfg, ctx).map_or(0, |s| s.bytes())
    }

    /// For the caches of `home`, on the GPU of `other`; None where the search
    /// stays at home. Its part of the mailbox starts at `area`.
    pub(super) fn new(cfg: &Config, ctx: usize, area: usize, home: &DeviceState, other: &Stream) -> Result<Option<Self>> {
        let Some(shape) = shape(cfg, ctx) else { return Ok(None) };
        device::set_device(home.device)?;
        // Verifies there attend through lists of cells (run_attention).
        if attention_window(cfg) != 0 || !qsa::attention_ok(cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.kv_type) {
            return Ok(None);
        }
        let counted = DeviceBuffer::zeroed(home.device, qsa::SHARED_COUNTS, &home.stream)?;
        let (out, written) = (Stream::new(home.device)?, airun_cuda::Event::new()?);
        home.stream.synchronize()?;
        let dev = other.device();
        device::set_device(dev)?;
        let copies = home.states.iter().map(|s| match s {
            LayerState::Kv { qsa: Some(q), .. } => DeviceBuffer::zeroed(dev, q.pooled.len(), other).map(Some),
            _ => Ok(None),
        }).collect::<airun_cuda::Result<Vec<_>>>()?;
        let stride = qsa::score_stride(shape.max_blocks);
        let n = qsa::SHARED_TOKENS;
        Ok(Some(Self {
            shape,
            area,
            copies,
            counts: [counted, DeviceBuffer::zeroed(dev, qsa::SHARED_COUNTS, other)?],
            q: DeviceBuffer::new(dev, n * shape.heads * shape.dim)?,
            pos: DeviceBuffer::zeroed(dev, n, other)?,
            scores: DeviceBuffer::new(dev, n * stride)?,
            stride,
            lists: DeviceBuffer::new(dev, n * (shape.width + 1))?,
            on: std::cell::Cell::new(false),
            follow: std::cell::RefCell::new(Follow {
                slot: 0,
                tokens: 0,
                way: None,
                stage: airun_cuda::PinnedBuffer::new(STAGE / 2)?,
                out,
                into: Stream::new(dev)?,
                written,
            }),
        }))
    }

    /// Zero requests again on both sides, which are idle.
    pub(super) fn restart(&self, home: &Stream, other: &Stream) -> Result<()> {
        for (c, s) in self.counts.iter().zip([home, other]) {
            device::set_device(s.device())?;
            c.fill_zero(s)?;
        }
        Ok(())
    }

    /// The home's count of requests.
    pub(super) fn counted(&self) -> &DeviceBuffer<u32> {
        &self.counts[0]
    }

    /// Halves of a run of blocks.
    fn run_len(&self) -> usize {
        qsa::RUN * self.shape.dim
    }
}

impl ExpertPool {
    /// Where `device` sees the requests of `ix`.
    pub(super) fn index_area(&self, ix: &IndexShare, device: i32) -> Result<*mut std::ffi::c_void> {
        Ok(self.mbox_on(device)?.wrapping_byte_add(ix.area))
    }
}

impl Runtime {
    fn index_share(&self) -> Option<(&ExpertPool, &IndexShare)> {
        let p = self.pool.as_ref()?;
        Some((p, p.index.as_ref()?))
    }

    /// Layer `layer`'s share of the search, when the pass being queued, of `n`
    /// tokens, asks the pool there. Both GPUs queue their part by this answer.
    pub(super) fn index_shared(&self, layer: usize, n: usize) -> Option<(&ExpertPool, &IndexShare, &DeviceBuffer<u16>)> {
        let (p, ix) = self.index_share().filter(|(_, ix)| ix.on.get())?;
        let home = &self.states[0];
        let local = home.layers.iter().position(|&l| l == layer)?;
        let copy = ix.copies.get(local)?.as_ref()?;
        let Block::Attention(a) = &self.model.layers.get(layer)?.block else { return None };
        let (iw, qs) = (a.indexer.as_ref()?, home.qsa.as_ref()?);
        let float = |w: &GpuTensor| !on_cpu(w) && !takes_q8(w, n);
        (float(&iw.q) && float(&iw.k) && n <= qs.rows && qs.words > ix.shape.width).then_some((p, ix, copy))
    }

    /// Whether a verify of `n` tokens from here on asks the pool, which its
    /// kernels are then queued for ([`Self::index_shared`]). Called once the
    /// caches are cut to where it starts.
    pub(super) fn index_ready(&self, n: usize) -> Result<bool> {
        let Some((_, ix)) = self.index_share() else { return Ok(false) };
        ix.on.set(false);
        let s = &ix.shape;
        let blocks = self.n_past / s.ratio;
        if n < 2 || n > qsa::SHARED_TOKENS || self.n_past < s.width || 2 * blocks * s.dim < MIN_KEYS {
            return Ok(false);
        }
        loop {
            self.index_follow()?;
            let mut f = ix.follow.borrow_mut();
            let missing = blocks.saturating_sub(f.tokens / s.ratio);
            if missing == 0 && f.way.is_none() {
                // It takes the blocks of this verify along.
                f.tokens = self.n_past + n;
                ix.on.set(true);
                return Ok(true);
            }
            if missing.div_ceil(qsa::RUN) + 1 > STAGE / 2 / ix.run_len() / ix.copies.iter().flatten().count().max(1) {
                return Ok(false);
            }
            // The last of them are there sooner than a pass is.
            f.out.synchronize()?;
            f.into.synchronize()?;
        }
    }

    /// The pass [`Self::index_ready`] was asked about is queued.
    pub(super) fn index_queued(&self) {
        if let Some((_, ix)) = self.index_share() {
            ix.on.set(false);
        }
    }

    /// The active conversation goes on from where it is: called before every
    /// pass, whatever cut it back since the last.
    pub(super) fn index_cut(&self) {
        if let Some((_, ix)) = self.index_share() {
            ix.follow.borrow_mut().cut(self.active_slot, self.n_past);
        }
    }

    /// The active conversation's caches were filled from elsewhere.
    pub(super) fn index_forget(&self) {
        if let Some((_, ix)) = self.index_share() {
            ix.follow.borrow_mut().cut(self.active_slot, 0);
        }
    }

    /// Copies on towards the tokens the conversation has, between two passes
    /// and without waiting: to be called again.
    pub(super) fn index_follow(&self) -> Result<()> {
        let Some((p, ix)) = self.index_share() else { return Ok(()) };
        let (home, there) = (&self.states[0], p.stream().device());
        let mut guard = ix.follow.borrow_mut();
        let f = &mut *guard;
        let (len, layers) = (ix.run_len(), ix.copies.iter().flatten().count());
        if let Some(w) = f.way.take() {
            if w.staged {
                device::set_device(there)?;
                if !f.into.query()? {
                    f.way = Some(w);
                    return Ok(device::set_device(home.device)?);
                }
                f.tokens = f.tokens.max(w.tokens);
            } else {
                device::set_device(home.device)?;
                if !f.out.query()? {
                    f.way = Some(w);
                    return Ok(());
                }
                device::set_device(there)?;
                let n = w.runs.len() * len;
                for (i, c) in ix.copies.iter().flatten().enumerate() {
                    c.copy_from_host_at(w.runs.start * len, &f.stage.as_slice()[i * n..(i + 1) * n], &f.into)?;
                }
                f.way = Some(Way { staged: true, ..w });
                return Ok(device::set_device(home.device)?);
            }
        }
        device::set_device(home.device)?;
        let ratio = ix.shape.ratio;
        let (have, held) = (self.n_past / ratio, f.tokens / ratio);
        if f.slot != self.active_slot || held >= have || 4 * have * ix.shape.dim < MIN_KEYS {
            return Ok(());
        }
        let from = held / qsa::RUN;
        let to = have.div_ceil(qsa::RUN).min(from + (f.stage.len() / len / layers.max(1)).max(1));
        let n = (to - from) * len;
        let caches = home.states.iter().filter_map(|s| match s {
            LayerState::Kv { qsa: Some(q), .. } => Some(&q.pooled),
            _ => None,
        });
        f.written.record(&home.stream)?;
        f.out.wait_for(&f.written)?;
        for (i, c) in caches.enumerate() {
            c.copy_to_host_at(from * len, &mut f.stage.as_mut_slice()[i * n..(i + 1) * n], &f.out)?;
        }
        f.way = Some(Way { runs: from..to, tokens: (to * qsa::RUN * ratio).min(self.n_past), staged: false });
        Ok(())
    }

    /// On the home, on its stream beside the layer's: sends the pool the
    /// queries in `qs.q`, and takes the cells it finds for them.
    pub(super) fn index_ask(&self, share: (&ExpertPool, &IndexShare, &DeviceBuffer<u16>), qc: &QsaCache, qs: &QsaScratch,
        pos: *const std::ffi::c_void, n: usize, s: &Stream) -> Result<()> {
        let (p, ix, _) = share;
        let area = p.index_area(ix, s.device())?;
        ix.shape.ask(qs.q.as_ptr(), qc.pooled.as_ptr(), pos, n, ix.counts[0].as_mut_ptr(), area, s)?;
        self.index_told(share, qs, pos, n, s)
    }

    /// The second half of [`Self::index_ask`].
    pub(super) fn index_told(&self, (p, ix, _): (&ExpertPool, &IndexShare, &DeviceBuffer<u16>), qs: &QsaScratch,
        pos: *const std::ffi::c_void, n: usize, s: &Stream) -> Result<()> {
        let mbox = p.mbox_on(s.device())?;
        let area = mbox.wrapping_byte_add(ix.area);
        Ok(ix.shape.told(qs.mask.as_mut_ptr(), qs.words, pos, n, ix.counts[0].as_ptr(), area, mbox, s)?)
    }

    /// On the pool: waits for a layer's queries and answers them.
    pub(super) fn index_answer(&self, (p, ix, copy): (&ExpertPool, &IndexShare, &DeviceBuffer<u16>), n: usize, s: &Stream)
        -> Result<()> {
        let mbox = p.mbox_on(s.device())?;
        let area = mbox.wrapping_byte_add(ix.area);
        let (q, counts, stride) = (&ix.shape, &ix.counts[1], ix.shape.width + 1);
        q.asked(ix.q.as_mut_ptr(), ix.pos.as_mut_ptr(), copy.as_mut_ptr(), n, counts.as_mut_ptr(), area, mbox, s)?;
        qsa::score(ix.scores.as_mut_ptr(), ix.stride, ix.q.as_ptr(), copy.as_ptr(), ix.pos.as_ptr(), 0, n, q.heads, q.dim,
            q.ratio, q.width, q.max_blocks, true, s)?;
        qsa::select(ix.scores.as_ptr(), ix.stride, ix.pos.as_ptr(), 0, n, q.ratio, q.width, ix.lists.as_mut_ptr(), stride,
            std::ptr::null_mut(), 0, s)?;
        Ok(q.tell(ix.lists.as_ptr(), stride, ix.pos.as_ptr(), n, counts.as_ptr(), area, s)?)
    }
}

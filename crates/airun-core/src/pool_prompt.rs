//! A prompt batch's experts on the pool (expert_pool.rs).
//!
//! The rows cross a link far slower than either GPU computes: a batch of 1024
//! of Qwen4 Flash-Next takes 5.9 ms each way over PCIe 3.0 x1, and 3.4 of
//! kernels in between. One after the other that was the longest wait of a
//! layer, so a batch goes in parts, and the copies in, the kernels and the
//! copies out each have a stream of their own on the pool: while one part is
//! on its way back the next is computed and a third comes in.
//!
//! A prompt that runs layer by layer (Runtime::step_layered) need not wait at
//! all: the home goes on with its next batches while the pool is at this one,
//! and adds the answers to the rows it saved before the batch's next layer
//! ([`Runtime::pool_put_off`], [`Runtime::pool_catch_up`]).

use super::*;
use crate::model::PoolLayer;
use airun_cuda::pool;
use expert_pool::{ExpertPool, AWAY_HOME, AWAY_POOL};

/// Parts under way at most, and of a batch the home waits for.
const PARTS: usize = 6;
const PARTS_A_BATCH: usize = 4;

/// The most rows of a part, for prompt batches of `batch`.
pub(super) fn part_rows(batch: usize) -> usize {
    batch.div_ceil(2)
}

pub(super) struct PoolPrompt {
    /// The home's copies out and in, beside its kernels ...
    send: Stream,
    take: Stream,
    /// ... and the pool's.
    fetch: Stream,
    answer: Stream,
    routed: airun_cuda::Event,
    rows: usize,
    parts: Vec<Part>,
    /// The next part's place in `parts`, and those of the batch last sent.
    next: std::cell::Cell<usize>,
    last: std::cell::RefCell<Vec<usize>>,
}

/// Rows of a batch between the two GPUs.
struct Part {
    ids: airun_cuda::PinnedBuffer<i32>,
    weights: airun_cuda::PinnedBuffer<f32>,
    x: airun_cuda::PinnedBuffer<u16>,
    y: airun_cuda::PinnedBuffer<u16>,
    scales: airun_cuda::PinnedBuffer<f32>,
    /// On the pool: what came in, and the answer as halves.
    there: (DeviceBuffer<i32>, DeviceBuffer<f32>, DeviceBuffer<u16>),
    sums: (DeviceBuffer<u16>, DeviceBuffer<f32>),
    /// The answer on the home, and the stream weights it is added under when
    /// that is put off.
    back: (DeviceBuffer<u16>, DeviceBuffer<f32>),
    shares: Option<DeviceBuffer<f32>>,
    /// The rows are in host memory, on the pool; the answer is computed, in
    /// host memory, on the home.
    sent: airun_cuda::Event,
    here: airun_cuda::Event,
    summed: airun_cuda::Event,
    out: airun_cuda::Event,
    landed: airun_cuda::Event,
    /// The batch's rows it holds: the first, and how many.
    of: std::cell::Cell<(usize, usize)>,
    /// Put off: the streams its answer is still to be added to.
    owed: std::cell::Cell<Option<u64>>,
}

/// VRAM the home needs for a pool, for prompt batches of `batch`.
pub fn pool_home_bytes(n_embd: usize, batch: usize) -> u64 {
    let rows = part_rows(batch);
    PARTS as u64 * (crate::config::vram_alloc_bytes((rows * n_embd * std::mem::size_of::<u16>()) as u64)
        + 2 * crate::config::vram_alloc_bytes((rows * 4 * std::mem::size_of::<f32>()) as u64))
}

impl PoolPrompt {
    pub(super) fn new(cfg: &Config, top_k: usize, home: i32, pool: i32, max_batch: usize) -> Result<Self> {
        let (d, rows, shares) = (cfg.n_embd, part_rows(max_batch), cfg.hc.as_ref().map(|h| h.count));
        device::set_device(home)?;
        let (send, take, routed) = (Stream::new(home)?, Stream::new(home)?, airun_cuda::Event::new()?);
        let mut parts = Vec::with_capacity(PARTS);
        for _ in 0..PARTS {
            let event = airun_cuda::Event::new;
            device::set_device(home)?;
            let back = (DeviceBuffer::new(home, rows * d)?, DeviceBuffer::new(home, rows)?);
            let shares = shares.map(|s| DeviceBuffer::new(home, rows * s)).transpose()?;
            let (sent, landed) = (event()?, event()?);
            device::set_device(pool)?;
            parts.push(Part {
                ids: airun_cuda::PinnedBuffer::new(rows * top_k)?,
                weights: airun_cuda::PinnedBuffer::new(rows * top_k)?,
                x: airun_cuda::PinnedBuffer::new(rows * d)?,
                y: airun_cuda::PinnedBuffer::new(rows * d)?,
                scales: airun_cuda::PinnedBuffer::new(rows)?,
                there: (DeviceBuffer::new(pool, rows * top_k)?, DeviceBuffer::new(pool, rows * top_k)?,
                    DeviceBuffer::new(pool, rows * d)?),
                sums: (DeviceBuffer::new(pool, rows * d)?, DeviceBuffer::new(pool, rows)?),
                back, shares, sent, landed,
                here: event()?,
                summed: event()?,
                out: event()?,
                of: Default::default(),
                owed: Default::default(),
            });
        }
        Ok(Self {
            send, take, routed, rows, parts,
            fetch: Stream::new(pool)?,
            answer: Stream::new(pool)?,
            next: Default::default(),
            last: Default::default(),
        })
    }
}

impl Runtime {
    /// Hands a prompt batch's rows (in halves, as the grouped kernels'
    /// preparation left them) and routing to the pool, and queues its share.
    pub(super) fn pool_send(&self, p: &ExpertPool, pl: &PoolLayer, si: usize, layer: usize, n: usize) -> Result<()> {
        let bug = || CoreError::Other("a prompt batch for the expert pool without its buffers; this is a bug".into());
        let cfg = &self.model.config;
        let moe = cfg.moe.as_ref().ok_or_else(bug)?;
        let (d, k, ff) = (cfg.n_embd, moe.n_experts_used, moe.expert_ff);
        let pr = p.prompt.as_ref().ok_or_else(bug)?;
        let (st, ps) = (&self.states[si], &self.states[p.shard()]);
        let (m, pm) = (st.moe.as_ref().ok_or_else(bug)?, ps.moe.as_ref().ok_or_else(bug)?);
        let ((_, _, _, _, xh), (scratch, offsets, perm, ypair, _)) =
            (m.grouped.as_ref().ok_or_else(bug)?, pm.grouped.as_ref().ok_or_else(bug)?);
        let FfnWeights::Moe { gate_exps, up_exps, down_exps, .. } = &self.model.layers[layer].ffn else {
            return Err(bug());
        };
        let ew = |t: &GpuTensor, i: usize| hybrid::ExpertWeights {
            ty: t.kernel_type(),
            tab: pl.table[i].as_ptr(),
            base: std::ptr::null(),
            stride: t.expert_stride,
            row_bytes: t.row_bytes,
            resident: pl.resident.as_ptr(),
            scale: t.global_scale,
            escale: std::ptr::null(),
        };
        // Few and large when nobody waits: every part decodes its experts anew.
        let want = if self.pool_puts_off(n) { 1 } else { PARTS_A_BATCH };
        // None below what the grouped kernels take.
        let count = want.min(n / GROUPED_MIN).max(n.div_ceil(pr.rows));
        pr.routed.record(&st.stream)?;
        pr.send.wait_for(&pr.routed)?;
        let mut sent = pr.last.borrow_mut();
        sent.clear();
        for (r0, rn) in (0..count).map(|c| (n * c / count, n * (c + 1) / count - n * c / count)) {
            let i = pr.next.get();
            let part = &pr.parts[i];
            pr.next.set((i + 1) % PARTS);
            if part.owed.get().is_some() {
                self.pool_add_owed(part, si)?;
                pr.routed.record(&st.stream)?;
                pr.send.wait_for(&pr.routed)?;
            }
            part.of.set((r0, rn));
            sent.push(i);
            let (pairs, bytes) = (rn * k * std::mem::size_of::<i32>(), rn * d * std::mem::size_of::<u16>());
            airun_cuda::copy_d2h(part.ids.as_raw(), m.ids.offset_ptr(r0 * k), pairs, &pr.send)?;
            airun_cuda::copy_d2h(part.weights.as_raw(), m.weights.offset_ptr(r0 * k), pairs, &pr.send)?;
            airun_cuda::copy_d2h(part.x.as_raw(), xh.offset_ptr(r0 * d), bytes, &pr.send)?;
            part.sent.record(&pr.send)?;

            device::set_device(ps.device)?;
            let (ids, weights, x) = &part.there;
            pr.fetch.wait_for(&part.sent)?;
            airun_cuda::copy_h2d(ids.as_mut_ptr(), part.ids.as_raw(), pairs, &pr.fetch)?;
            airun_cuda::copy_h2d(weights.as_mut_ptr(), part.weights.as_raw(), pairs, &pr.fetch)?;
            airun_cuda::copy_h2d(x.as_mut_ptr(), part.x.as_raw(), bytes, &pr.fetch)?;
            part.here.record(&pr.fetch)?;

            let s = &ps.stream;
            s.wait_for(&part.here)?;
            hybrid::moe_sort(ids.as_ptr(), rn * k, moe.n_experts, scratch.as_mut_ptr(), offsets.as_mut_ptr(),
                perm.as_mut_ptr(), s)?;
            pool::mask(ids.as_ptr(), weights.as_mut_ptr(), pl.resident.as_ptr(), AWAY_POOL, rn * k, s)?;
            ps.xb2.fill_zero(s)?;
            hybrid::moe_grouped_phase(ew(gate_exps, 0), ew(up_exps, 1), ew(down_exps, 2), std::ptr::null(), perm.as_ptr(),
                offsets.as_ptr(), weights.as_ptr(), pm.h.as_mut_ptr(), ypair.as_mut_ptr(), ps.xb2.as_mut_ptr(), d, ff, rn,
                k, moe.n_experts, x.as_mut_ptr(), None,
                hybrid::GROUPED_EXPERTS | hybrid::GROUPED_COMBINE | hybrid::GROUPED_ALL_DIRECT, s)?;
            pool::pack(ps.xb2.as_ptr(), part.sums.0.as_mut_ptr(), part.sums.1.as_mut_ptr(), rn, d, s)?;
            part.summed.record(s)?;

            pr.answer.wait_for(&part.summed)?;
            airun_cuda::copy_d2h(part.scales.as_raw(), part.sums.1.as_ptr(), rn * std::mem::size_of::<f32>(), &pr.answer)?;
            airun_cuda::copy_d2h(part.y.as_raw(), part.sums.0.as_ptr(), bytes, &pr.answer)?;
            part.out.record(&pr.answer)?;

            device::set_device(st.device)?;
            pr.take.wait_for(&part.out)?;
            airun_cuda::copy_h2d(part.back.1.as_mut_ptr(), part.scales.as_raw(), rn * std::mem::size_of::<f32>(), &pr.take)?;
            airun_cuda::copy_h2d(part.back.0.as_mut_ptr(), part.y.as_raw(), bytes, &pr.take)?;
            part.landed.record(&pr.take)?;
        }
        Ok(())
    }

    /// On the home, before a prompt batch's pairs are summed: those the pool
    /// computes weigh nothing here.
    pub(super) fn pool_mask(&self, p: &ExpertPool, si: usize, resident: *const std::ffi::c_void, n: usize) -> Result<()> {
        let st = &self.states[si];
        let (Some(pr), Some(m)) = (&p.prompt, &st.moe) else { return Ok(()) };
        let k = self.model.config.moe.as_ref().map_or(0, |c| c.n_experts_used);
        // The copies to the pool have read the weights, and the rows.
        for &i in pr.last.borrow().iter() {
            st.stream.wait_for(&pr.parts[i].sent)?;
        }
        Ok(pool::mask(m.ids.as_ptr(), m.weights.as_mut_ptr(), resident, AWAY_HOME, n * k, &st.stream)?)
    }

    /// Adds the pool's sums for the batch [`Self::pool_send`] handed it to xb2,
    /// unless they are put off ([`Self::pool_put_off`]).
    pub(super) fn pool_receive(&self, p: &ExpertPool, si: usize, n: usize) -> Result<()> {
        let st = &self.states[si];
        let Some(pr) = &p.prompt else { return Ok(()) };
        if self.pool_puts_off(n) {
            return Ok(());
        }
        let d = self.model.config.n_embd;
        for i in pr.last.borrow_mut().drain(..) {
            let part = &pr.parts[i];
            let (r0, rn) = part.of.get();
            st.stream.wait_for(&part.landed)?;
            pool::unpack(st.xb2.offset_ptr(r0 * d), part.back.0.as_ptr(), part.back.1.as_ptr(), rn, d, &st.stream)?;
        }
        Ok(())
    }

    /// Whether the answers for a batch of `n` rows are put off.
    fn pool_puts_off(&self, n: usize) -> bool {
        self.put_off && n > HC_FUSED_MAX
    }

    /// After a layer of a batch whose answers are put off (`put_off`): they are to
    /// be added to `x`, where its streams are kept.
    pub(super) fn pool_put_off(&self, si: usize, x: &DeviceBuffer<f32>, at: usize) -> Result<()> {
        let (Some(pr), Some(h)) = (self.pool.as_ref().and_then(|p| p.prompt.as_ref()), &self.states[si].hc) else { return Ok(()) };
        let cfg = &self.model.config;
        let (streams, width) = (cfg.hc.as_ref().map_or(1, |h| h.count), cfg.head_width());
        for i in pr.last.borrow_mut().drain(..) {
            let part = &pr.parts[i];
            let (r0, rn) = part.of.get();
            let shares = part.shares.as_ref().ok_or_else(|| CoreError::Other(
                "a pool's answer put off without stream weights; this is a bug".into()))?;
            airun_cuda::copy_d2d(shares.as_mut_ptr(), h.inject.offset_ptr(r0 * streams),
                rn * streams * std::mem::size_of::<f32>(), &self.states[si].stream)?;
            part.owed.set(Some(x.offset_ptr(at + r0 * width) as u64));
        }
        Ok(())
    }

    /// Adds the answers put off for the streams kept at `x` + [`at`, `at` +
    /// `len`), before they are read.
    pub(super) fn pool_catch_up(&self, si: usize, x: &DeviceBuffer<f32>, at: usize, len: usize) -> Result<()> {
        let Some(pr) = self.pool.as_ref().and_then(|p| p.prompt.as_ref()) else { return Ok(()) };
        let kept = x.offset_ptr(at) as u64..(x.as_ptr() as u64 + ((at + len) * std::mem::size_of::<f32>()) as u64);
        for part in pr.parts.iter().filter(|p| p.owed.get().is_some_and(|to| kept.contains(&to))) {
            self.pool_add_owed(part, si)?;
        }
        Ok(())
    }

    fn pool_add_owed(&self, part: &Part, si: usize) -> Result<()> {
        let (Some(to), Some(shares)) = (part.owed.take(), part.shares.as_ref()) else { return Ok(()) };
        let (st, cfg) = (&self.states[si], &self.model.config);
        st.stream.wait_for(&part.landed)?;
        Ok(hc::hc_post_half(to as *mut std::ffi::c_void, part.back.0.as_ptr(), part.back.1.as_ptr(), shares.as_ptr(),
            part.of.get().1, cfg.hc.as_ref().map_or(1, |h| h.count), cfg.n_embd, &st.stream)?)
    }

    /// What a pass that failed half way still owes is nobody's.
    pub(super) fn pool_forgive(&self) {
        if let Some(pr) = self.pool.as_ref().and_then(|p| p.prompt.as_ref()) {
            pr.parts.iter().for_each(|p| p.owed.set(None));
            pr.last.borrow_mut().clear();
        }
    }
}

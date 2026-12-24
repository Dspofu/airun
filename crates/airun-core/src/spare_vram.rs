//! More experts in the VRAM a loaded model leaves unused.
//!
//! The plan is made before anything is allocated, so it rounds up what the
//! buffers of a request will take and keeps a margin for what it cannot know.
//! Once all of that is allocated the free VRAM is measured, and what is left
//! above the reserve holds experts that would otherwise stay in RAM: ~1 GiB a
//! card for Qwen4 Flash-Next over two of 16 GB.
//!
//! On the GPU that runs the layers these slots are loans without a row limit
//! ([`crate::model::Loan`], kv_loan.rs): copies the expert moves may replace. A
//! prompt that goes layer by layer (step_layered) needs the same VRAM for its
//! own copies, so it gets it back for that long and the moves fill the slots
//! again. The GPU of an expert pool (expert_pool.rs) gets the experts ranked
//! next, for good.
//!
//! The scratch lends as well. Its buffers have a row for each token of the
//! widest prompt batch, and a decode step uses a handful of them: of 1024 rows
//! the rest is ~800 MiB of Flash-Next's, most of the time. Rows from
//! [`SHORT`] on, and what only prompts are staged in, hold experts under the
//! same kind of loan, which a pass that needs those rows ends first
//! ([`Runtime::scratch_guard`]) and the moves fill again after it.
//!
//! AIRUN_NO_SPARE_SLOTS=1 leaves all that VRAM alone.

use super::kv_loan::{carve, mapped_triple, Span};
use super::*;
use crate::model::{Loan, AWAY};

/// VRAM left free for the CUDA graphs of the draft lengths not run yet.
const GRAPHS: u64 = 64 << 20;

/// Passes of up to this many tokens never touch lent scratch: decode steps,
/// also of several conversations with their drafts.
const SHORT: usize = 64;

/// What a pass of `tokens` tokens needs of the scratch, as the least
/// [`Loan::rows`] experts may stay in. The same for all decode steps, whose
/// drafts vary.
fn scratch_level(tokens: usize) -> usize {
    if tokens <= moe_few::TOKENS { moe_few::TOKENS } else { tokens.max(SHORT) }
}

/// The spare slots of one GPU's own layers.
pub(super) struct SpareSlots {
    si: usize,
    /// Slots of each of its layers, all of a layer's in a row.
    slots: Vec<usize>,
    /// None while a prompt has the VRAM.
    arena: Option<DeviceBuffer<u8>>,
    bytes: usize,
}

impl SpareSlots {
    pub(super) fn taken(&self) -> bool {
        self.arena.is_some()
    }
}

fn disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_SPARE_SLOTS").is_ok_and(|v| v.trim() != "0"))
}

/// What a slot of an expert takes, gate, up and down side by side.
fn need(t: &[&GpuTensor; 3]) -> [usize; 3] {
    t.map(|t| t.expert_stride.next_multiple_of(256))
}

/// VRAM free on `device`. Windows counts as free what it could take from
/// other programs; NVML says what they hold.
fn free_vram(device: i32) -> u64 {
    let free = device::mem_info(device).map_or(0, |(f, _)| f);
    let held = device::device(device).ok().and_then(|d| airun_cuda::nvml::gpu_stats(&d.pci_bus_id()))
        .and_then(|s| Some(s.mem_total?.saturating_sub(s.mem_used?)));
    held.map_or(free, |h| h.min(free))
}

impl Runtime {
    /// Fills the VRAM left above `keep(device)` bytes with experts. Once
    /// everything else a request needs is allocated.
    pub(crate) fn fill_spare_vram(&mut self, keep: &dyn Fn(i32) -> u64) -> Result<()> {
        if disabled() || !self.model.layers.iter().any(|l| mapped_triple(&l.ffn).is_some()) {
            return Ok(());
        }
        self.settle_moves()?;
        let snapshot = if self.snap_dev.is_some() || self.snap_dev_off { vec![0; self.states.len()] } else { self.snap_sizes()? };
        let mut note = Vec::new();
        // The pool first: its experts stay, so they are the ones ranked first.
        for pooled in [true, false] {
            for si in 0..self.states.len() {
                let dev = self.states[si].device;
                if pooled != self.pool.as_ref().is_some_and(|p| p.shard() == si) {
                    continue;
                }
                let layers: Vec<usize> = if pooled {
                    (0..self.model.layers.len()).filter(|&l| self.model.layers[l].pool.is_some()).collect()
                } else {
                    self.states[si].layers.clone()
                };
                // To the layers whose next experts are routed to the most.
                let mut next = vec![Vec::new(); layers.len()];
                let mut bytes = vec![0u64; layers.len()];
                for (i, &l) in layers.iter().enumerate() {
                    let Some(t) = mapped_triple(&self.model.layers[l].ffn) else { continue };
                    let shares = self.model.expert_profile.as_ref().and_then(|p| p.borrow().shares(l));
                    bytes[i] = need(&t).iter().sum::<usize>() as u64;
                    next[i] = host_ranked(&t, None, usize::MAX).iter().map(|&(e, _)| shares.as_ref().map_or(0.0, |s| s[e]))
                        .collect();
                }
                if !pooled {
                    let (n, total) = self.lend_scratch(si, &mut next, &bytes);
                    if n > 0 {
                        note.push(format!("{n} on GPU {dev} ({}) in the scratch while no prompt needs it",
                            airun_cuda::human_bytes(total)));
                    }
                }
                let room = free_vram(dev).saturating_sub(keep(dev) + snapshot[si] as u64 + GRAPHS);
                let slots = crate::expert_profile::deal_slots(&next, &bytes, room);
                let (n, total) = (slots.iter().sum::<usize>(), slots.iter().zip(&bytes).map(|(&n, b)| n as u64 * b).sum::<u64>());
                if n == 0 {
                    continue;
                }
                let filled = if pooled { self.pool_grow(&layers, dev, &slots, total as usize)? } else {
                    self.spare.push(SpareSlots { si, slots, arena: None, bytes: total as usize });
                    self.spare_take(self.spare.len() - 1, true)?
                };
                if filled {
                    note.push(format!("{n} on GPU {dev} ({})", airun_cuda::human_bytes(total)));
                }
            }
        }
        if !note.is_empty() {
            eprintln!("experts: {} more in the VRAM left over (AIRUN_NO_SPARE_SLOTS=1 leaves it free)", note.join(" and "));
        }
        Ok(())
    }

    /// Makes loans of the scratch of shard `si` that decode steps leave unused,
    /// dealt to its layers as `next` and `bytes` say (deal_slots) and taken off
    /// `next`. Closed until the first decode step. How many experts, and bytes.
    fn lend_scratch(&mut self, si: usize, next: &mut [Vec<f32>], bytes: &[u64]) -> (usize, u64) {
        let st = &self.states[si];
        let (mut rows, mut whole) = (Vec::new(), Vec::new());
        self.scratch_spans(si, &mut rows, &mut whole);
        let mut lent = (0, 0);
        for (mut spans, limit) in [(rows, None), (whole, Some(moe_few::TOKENS))] {
            let kept = if limit.is_some() { 0 } else { SHORT };
            let budget = spans.iter().map(|s| s.free.saturating_sub(s.row * kept) as u64).sum();
            let room = crate::expert_profile::deal_slots(next, bytes, budget);
            let need: Vec<[usize; 3]> = st.layers.iter().map(|&l| mapped_triple(&self.model.layers[l].ffn)
                .map_or([0; 3], |t| need(&t))).collect();
            let mut per = carve(&mut spans, &need, &room);
            for (i, loans) in per.iter_mut().enumerate() {
                // The ones nearest the rows every pass uses came last.
                loans.retain(|l| limit.is_some() || l[0].p0 >= SHORT);
                let Some(t) = mapped_triple(&self.model.layers[st.layers[i]].ffn) else { continue };
                for (j, tensor) in t.iter().enumerate() {
                    tensor.mapped.as_ref().expect("mapped_triple checked it").add_spare(loans.iter().map(|l| Loan {
                        addr: l[j].addr, p0: 0, rows: limit.unwrap_or(l[j].p0) }));
                }
                next[i].drain(..loans.len());
                lent.0 += loans.len();
                lent.1 += loans.len() as u64 * bytes[i];
            }
        }
        if lent.0 > 0 {
            self.scratch = Some(usize::MAX);
        }
        lent
    }

    /// The scratch of shard `si` with a row a token, and what only passes of
    /// more than moe_few::TOKENS tokens use at all.
    fn scratch_spans(&self, si: usize, rows: &mut Vec<Span>, whole: &mut Vec<Span>) {
        let (st, cfg) = (&self.states[si], &self.model.config);
        let mut add = |at: *const std::ffi::c_void, bytes: usize, row: usize| if row > 0 && bytes >= row {
            rows.push(Span { base: at as u64, free: bytes, row, tokens: 1 });
        };
        let mut floats = |b: &DeviceBuffer<f32>| add(b.as_ptr().cast(), b.bytes(), b.bytes() / self.max_batch);
        for b in [&st.x, &st.xb, &st.xb2, &st.q, &st.k, &st.v, &st.attn] {
            floats(b);
        }
        if let Some(h) = &st.hybrid {
            [&h.qkv, &h.conv_out, &h.z, &h.core, &h.q_wide, &h.attn_gate].into_iter().for_each(&mut floats);
        }
        if let Some(h) = &st.hc {
            [&h.xn, &h.gate].into_iter().for_each(&mut floats);
            if let Some(p) = &h.ple {
                [&p.key, &p.value, &p.gated].into_iter().for_each(&mut floats);
            }
        }
        if let Some(b) = st.hand.as_ref().and_then(|h| h.out.as_ref()) {
            floats(b);
        }
        let Some(m) = &st.moe else { return };
        floats(&m.h);
        if let Some((.., pairs, _)) = &m.grouped {
            floats(pairs);
        }
        // Several conversations' steps have more tokens than moe_few takes.
        let few = self.slots.len() <= 1 && (1..=moe_few::TOKENS).all(|n| st.layers.iter()
            .filter(|&&l| mapped_triple(&self.model.layers[l].ffn).is_some()).all(|&l| self.takes_few(si, l, n)));
        if let Some((areas, ..)) = m.stage.as_ref().filter(|_| few && cfg.moe.is_some()) {
            whole.extend(areas.iter().map(|a| Span { base: a.as_ptr() as u64, free: a.bytes(), row: 1, tokens: 1 }));
        }
    }

    /// Whether any scratch can hold experts between prompts.
    pub(super) fn scratch_lent(&self) -> bool {
        self.scratch.is_some()
    }

    /// Before a pass of `tokens` tokens (0: none of the forward pass's): sends
    /// the experts in the scratch it needs back to their host copies, and
    /// opens what the pass before it needed and this one does not.
    pub(super) fn scratch_guard(&mut self, tokens: usize) -> Result<()> {
        let level = scratch_level(tokens);
        if tokens == 0 || self.scratch.is_none_or(|now| now == level) {
            return Ok(());
        }
        // A move under way may be bound for one of those loans.
        self.settle_moves()?;
        for st in &self.states {
            device::set_device(st.device)?;
            // What the last pass left there may still be read, as by the copy
            // to the next GPU.
            for s in [Some(&st.stream), Some(&st.side), st.hand.as_ref().and_then(|h| h.host.as_ref()).map(|h| &h.1)] {
                s.map_or(Ok(()), Stream::synchronize)?;
            }
            let mut moved = false;
            for &l in &st.layers {
                let Some(t) = mapped_triple(&self.model.layers[l].ffn) else { continue };
                for tensor in t {
                    let m = tensor.mapped.as_ref().expect("mapped_triple checked it");
                    if m.open_scratch(level) {
                        m.publish(&tensor.data, tensor.expert_stride, &st.stream)?;
                        moved = true;
                    }
                }
            }
            if moved {
                st.stream.synchronize()?;
            }
        }
        self.scratch = Some(level);
        Ok(())
    }

    /// Allocates spare slots `i` and hands them to their layers, with the
    /// highest scored host-side experts in them if `fill`. Whether the VRAM
    /// was there; without it they are gone for good.
    fn spare_take(&mut self, i: usize, fill: bool) -> Result<bool> {
        let (si, bytes) = (self.spare[i].si, self.spare[i].bytes);
        let st = &self.states[si];
        device::set_device(st.device)?;
        let Ok(arena) = DeviceBuffer::<u8>::new(st.device, bytes) else {
            // SAFETY: only reads and resets the runtime's last-error slot.
            unsafe { airun_cuda::ffi::airun_clear_error() };
            self.spare[i].bytes = 0;
            return Ok(false);
        };
        let ne = self.model.config.moe.as_ref().map_or(0, |m| m.n_experts);
        let moves = st.moe.as_ref().and_then(|m| m.moves.as_ref()).map(|m| m.borrow());
        let mut at = arena.as_ptr() as u64;
        for (local, &l) in st.layers.iter().enumerate() {
            let Some(t) = mapped_triple(&self.model.layers[l].ffn) else { continue };
            let (need, slots) = (need(&t), self.spare[i].slots[local]);
            let hot = if fill { host_ranked(&t, moves.as_ref().map(|m| m.layer_scores(local, ne)), slots) } else { Vec::new() };
            let first = at;
            for (j, tensor) in t.iter().enumerate() {
                let off: usize = need[..j].iter().sum();
                let size: usize = need.iter().sum();
                let m = tensor.mapped.as_ref().expect("mapped_triple checked it");
                let li = m.add_spare((0..slots).map(|s| Loan { addr: first + (s * size + off) as u64, p0: usize::MAX,
                    rows: 0 }));
                for (s, &(e, _)) in hot.iter().enumerate() {
                    m.fill(tensor.expert_stride, e, li + s, &st.stream)?;
                }
                if fill {
                    m.publish(&tensor.data, tensor.expert_stride, &st.stream)?;
                    // The table's pinned mirror is reused by the next publish.
                    st.stream.synchronize()?;
                }
            }
            at = first + (slots * need.iter().sum::<usize>()) as u64;
        }
        drop(moves);
        self.spare[i].arena = Some(arena);
        Ok(true)
    }

    /// Gives the spare slots' VRAM back for the time of a prompt that copies
    /// its experts layer by layer; [`Self::spare_back`] ends that. No move may
    /// be under way (settle_moves).
    pub(super) fn spare_lend(&mut self) -> Result<()> {
        for i in 0..self.spare.len() {
            if self.spare[i].arena.is_none() {
                continue;
            }
            let st = &self.states[self.spare[i].si];
            device::set_device(st.device)?;
            for &l in &st.layers {
                let Some(t) = mapped_triple(&self.model.layers[l].ffn) else { continue };
                for tensor in t {
                    if tensor.mapped.as_ref().expect("mapped_triple checked it").drop_spare() {
                        tensor.mapped.as_ref().expect("as above").publish(&tensor.data, tensor.expert_stride, &st.stream)?;
                    }
                }
                st.stream.synchronize()?;
            }
            self.spare[i].arena = None;
        }
        Ok(())
    }

    /// The slots are back, empty: the moves fill them with what is routed to.
    pub(super) fn spare_back(&mut self) -> Result<()> {
        for i in 0..self.spare.len() {
            if self.spare[i].arena.is_none() && self.spare[i].bytes > 0 {
                self.spare_take(i, false)?;
            }
        }
        Ok(())
    }

    /// VRAM on shard `si` a prompt can have back.
    pub(super) fn spare_bytes(&self, si: usize) -> usize {
        self.spare.iter().filter(|s| s.si == si && s.arena.is_some()).map(|s| s.bytes).sum()
    }

    /// Gives the pool on `dev` each of `layers`' first ranked host-side experts,
    /// as many as `slots` says, `bytes` in all.
    fn pool_grow(&mut self, layers: &[usize], dev: i32, slots: &[usize], bytes: usize) -> Result<bool> {
        let Some(home) = self.states.first() else { return Ok(false) };
        device::set_device(dev)?;
        let stream = Stream::new(dev)?;
        let Ok(arena) = DeviceBuffer::<u8>::new(dev, bytes) else {
            // SAFETY: only reads and resets the runtime's last-error slot.
            unsafe { airun_cuda::ffi::airun_clear_error() };
            return Ok(false);
        };
        let mut at = arena.as_ptr() as u64;
        for (&l, &slots) in layers.iter().zip(slots) {
            let layer = &self.model.layers[l];
            let (Some(t), Some(pl)) = (mapped_triple(&layer.ffn), layer.pool.as_ref()) else { continue };
            let need = need(&t);
            let hot = host_ranked(&t, None, slots);
            for (s, &(e, copy)) in hot.iter().enumerate() {
                let mut to = at + (s * need.iter().sum::<usize>()) as u64;
                for (j, tensor) in t.iter().enumerate() {
                    let m = tensor.mapped.as_ref().expect("mapped_triple checked it");
                    airun_cuda::copy_h2d(to as *mut std::ffi::c_void, m.host_copy(copy, tensor.expert_stride),
                        tensor.expert_stride, &stream)?;
                    pl.table[j].copy_from_host_at(e, &[to], &stream)?;
                    to += need[j] as u64;
                }
                pl.resident.copy_from_host_at(e, &[1u8], &stream)?;
            }
            at += (slots * need.iter().sum::<usize>()) as u64;
            // Only now that the pool has them all.
            stream.synchronize()?;
            device::set_device(home.device)?;
            for tensor in t {
                let m = tensor.mapped.as_ref().expect("mapped_triple checked it");
                hot.iter().for_each(|&(e, _)| m.moved_out(e, AWAY));
                m.publish(&tensor.data, tensor.expert_stride, &home.stream)?;
                home.stream.synchronize()?;
            }
            device::set_device(dev)?;
        }
        self.pool_extra = Some(arena);
        Ok(true)
    }
}

/// The `most` host-side experts of a layer with the highest `scores`, or
/// ranked first by the placement, whose order the host copies are in: (expert,
/// host copy).
fn host_ranked(t: &[&GpuTensor; 3], scores: Option<&[f32]>, most: usize) -> Vec<(usize, usize)> {
    let mut host = t[0].mapped.as_ref().expect("mapped_triple checked it").host_experts();
    if let Some(sc) = scores {
        host.sort_by(|a, b| sc[b.0].total_cmp(&sc[a.0]));
    }
    host.truncate(most);
    host
}

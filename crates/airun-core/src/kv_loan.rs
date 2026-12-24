//! The KV cache's unused rows lend their VRAM to MoE experts kept in RAM.
//!
//! A long context reserves its whole KV cache up front: the 35B-A3B at 246k
//! tokens in q8_0 holds ~2.7 GB that a short conversation never touches,
//! while a fifth of its experts cross PCIe every token. The rows past the
//! sequence hold copies of host-side experts instead ([`crate::model::Loan`]);
//! each loan sits at some row `p0` of a head's span, and stays good while the
//! sequence writes below it. Before a pass would come within `margin` rows of
//! the lowest loan in use, every loan below twice that is handed back: the
//! expert points at its host copy again, which moves nothing. The expert moves
//! (expert_moves.rs) refill loans above the sequence with the most used
//! host-side experts.
//!
//! A sparse attention's index (QSA) keeps its keys in buffers of its own, one
//! a block of tokens; they lend as well, and its layers' rows like any other's.
//!
//! Off with several slots (each one's cache would need its own loans), KV in
//! RAM, or AIRUN_NO_KV_LOAN=1.

use super::*;
use crate::model::Loan;

pub(super) struct LoanState {
    /// Rows kept clear between the furthest a pass may write and a loan.
    margin: usize,
    /// The lowest row of a loan holding an expert.
    floor: usize,
}

/// One head's keys or values in a KV cache, or a layer's index keys: `free`
/// bytes from `base` on are not carved into loans yet. The sequence takes
/// `row` bytes of it every `tokens` tokens.
pub(super) struct Span {
    pub(super) base: u64,
    pub(super) free: usize,
    pub(super) row: usize,
    pub(super) tokens: usize,
}

/// Loans for layers whose experts take `need[layer]` bytes a tensor and that
/// can use `room[layer]` of them, a layer at a time in turn so that all of
/// them lose loans evenly as the context fills. Each comes off the far end of
/// the span with the most left -- the last rows a conversation reaches lend
/// the longest -- the expert's three tensors side by side under one row limit.
pub(super) fn carve(spans: &mut [Span], need: &[[usize; 3]], room: &[usize]) -> Vec<Vec<[Loan; 3]>> {
    const ALIGN: u64 = 256;
    let mut per: Vec<Vec<[Loan; 3]>> = vec![Vec::new(); need.len()];
    loop {
        let mut dealt = false;
        for (i, need) in need.iter().enumerate() {
            if per[i].len() >= room[i] {
                continue;
            }
            let size: usize = need.iter().sum();
            // The one that lends the longest, of those with room for it.
            let Some(s) = spans.iter_mut().filter(|s| s.free >= size + ALIGN as usize)
                .max_by_key(|s| s.free / s.row * s.tokens) else { continue };
            // The address, not the offset, is what has to be aligned.
            let Some(at) = (s.base + s.free as u64).checked_sub(size as u64).map(|a| a / ALIGN * ALIGN)
                .filter(|&a| a >= s.base) else { continue };
            s.free = (at - s.base) as usize;
            let p0 = s.free / s.row * s.tokens;
            per[i].push([0, need[0], need[0] + need[1]].map(|o| Loan { addr: at + o as u64, p0, rows: 0 }));
            dealt = true;
        }
        if !dealt {
            return per;
        }
    }
}

fn loans_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_KV_LOAN").is_ok_and(|v| v.trim() != "0"))
}

/// The three expert tensors of a MoE layer whose experts are mapped.
pub(super) fn mapped_triple(ffn: &FfnWeights) -> Option<[&GpuTensor; 3]> {
    match ffn {
        FfnWeights::Moe { gate_exps, up_exps, down_exps, .. }
            if gate_exps.mapped.is_some() && up_exps.mapped.is_some() && down_exps.mapped.is_some() =>
            Some([gate_exps, up_exps, down_exps]),
        _ => None,
    }
}

impl Runtime {
    /// Carves the unused KV rows into loans and fills them with the host-side
    /// experts the placement ranked first. Called once the caches exist.
    pub(super) fn setup_kv_loans(&mut self) -> Result<()> {
        let cfg = &self.model.config;
        if loans_disabled() || cfg.slots > 1 {
            return Ok(());
        }
        let row = cfg.kv_type.row_bytes(cfg.head_dim);
        let margin = self.max_batch + 1024;
        let mut lent = 0usize;
        let mut experts = 0usize;
        for st in &self.states {
            let moe: Vec<[&GpuTensor; 3]> = st.layers.iter()
                .filter_map(|&l| mapped_triple(&self.model.layers[l].ffn)).collect();
            if moe.is_empty() {
                continue;
            }
            let mut spans: Vec<Span> = Vec::new();
            for local in 0..st.layers.len() {
                let LayerState::Kv { k, v, qsa } = &st.states[local] else { continue };
                if let Some(q) = qsa {
                    // Whole runs of blocks.
                    let runs = (self.ctx / q.ratio).div_ceil(qsa::RUN).max(1);
                    spans.push(Span { base: q.pooled.as_ptr() as u64, free: q.pooled.bytes(),
                        row: q.pooled.bytes() / runs, tokens: qsa::RUN * q.ratio });
                }
                if k.is_in_ram() {
                    continue;
                }
                for buf in [k, v] {
                    let len = self.ctx * row;
                    spans.extend((0..cfg.n_head_kv).map(|h| Span { base: buf.as_ptr() as u64 + (h * len) as u64,
                        free: len, row, tokens: 1 }));
                }
            }
            let need: Vec<[usize; 3]> = moe.iter().map(|t| t.map(|t| t.expert_stride.div_ceil(256) * 256)).collect();
            let room: Vec<usize> = moe.iter().map(|t| {
                let m = t[0].mapped.as_ref().expect("mapped_triple checked it");
                m.place.borrow().iter().filter(|p| crate::model::in_host(p)).count()
            }).collect();
            let per = carve(&mut spans, &need, &room);
            device::set_device(st.device)?;
            for (t, loans) in moe.iter().zip(&per) {
                // Host copies are in the placement's order, most routed
                // first; the gate's order stands for all three.
                let mut outside: Vec<(usize, usize)> = t[0].mapped.as_ref().expect("checked").place.borrow()
                    .iter().enumerate().filter(|(_, p)| crate::model::in_host(p)).filter_map(|(e, p)| p.err().map(|h| (h, e)))
                    .collect();
                outside.sort();
                let usable: Vec<usize> = (0..loans.len()).filter(|&i| loans[i][0].p0 >= 2 * margin).collect();
                for (j, tensor) in t.iter().enumerate() {
                    let m = tensor.mapped.as_ref().expect("mapped_triple checked it");
                    m.set_loans(loans.iter().map(|l| l[j]).collect());
                    for (&li, &(_, e)) in usable.iter().zip(&outside) {
                        m.fill(tensor.expert_stride, e, li, &st.stream)?;
                    }
                    m.publish(&tensor.data, tensor.expert_stride, &st.stream)?;
                    // The table's pinned mirror is reused by the next publish.
                    st.stream.synchronize()?;
                }
                let filled = usable.len().min(outside.len());
                lent += filled * t.iter().map(|t| t.expert_stride).sum::<usize>();
                experts += filled;
            }
        }
        if experts == 0 {
            return Ok(());
        }
        eprintln!("experts: {experts} more in VRAM ({}) lent by the KV cache's unused rows, \
                   given back as the context fills (AIRUN_NO_KV_LOAN=1 turns it off)",
                  airun_cuda::human_bytes(lent as u64));
        self.loan = Some(LoanState { margin, floor: 0 });
        self.loan_floor_refresh();
        Ok(())
    }

    fn loan_floor_refresh(&mut self) {
        let floor = self.model.layers.iter().filter_map(|l| mapped_triple(&l.ffn))
            .map(|t| t[0].mapped.as_ref().expect("mapped_triple checked it").loan_floor())
            .min().unwrap_or(usize::MAX);
        if let Some(l) = self.loan.as_mut() {
            l.floor = floor;
        }
    }

    /// Hands back every loan that a pass of `tokens` tokens which writes KV rows
    /// below `upto` could reach. Called before every pass, and with no tokens
    /// before anything else that writes KV rows.
    pub(crate) fn loan_guard(&mut self, upto: usize, tokens: usize) -> Result<()> {
        self.index_cut();
        self.scratch_guard(tokens)?;
        self.kv_loan_guard(upto)
    }

    fn kv_loan_guard(&mut self, upto: usize) -> Result<()> {
        let Some(l) = &self.loan else { return Ok(()) };
        if upto + l.margin <= l.floor {
            return Ok(());
        }
        let limit = upto + 2 * l.margin;
        // A move under way may be bound for one of those rows.
        self.settle_moves()?;
        for st in &self.states {
            let mut moved = false;
            for &layer in &st.layers {
                let Some(t) = mapped_triple(&self.model.layers[layer].ffn) else { continue };
                let mut any = false;
                for tensor in t {
                    any |= tensor.mapped.as_ref().expect("checked").release_below(limit);
                }
                if any {
                    device::set_device(st.device)?;
                    for tensor in t {
                        tensor.mapped.as_ref().expect("checked").publish(&tensor.data, tensor.expert_stride,
                            &st.stream)?;
                    }
                    moved = true;
                }
            }
            if moved {
                st.stream.synchronize()?;
            }
        }
        self.loan_floor_refresh();
        Ok(())
    }

    /// The KV rows of shard `si` that a prompt up to position `upto` leaves
    /// alone, as 256-byte aligned pieces (address, bytes): its layer-by-layer
    /// pass may copy experts there once no loan is left
    /// (`loan_guard(self.ctx, _)`).
    pub(super) fn kv_unused(&self, si: usize, upto: usize) -> Vec<(u64, usize)> {
        let Some(l) = &self.loan else { return Vec::new() };
        let cfg = &self.model.config;
        let row = cfg.kv_type.row_bytes(cfg.head_dim);
        let from = (upto.max(self.history.len()) + 2 * l.margin).min(self.ctx);
        let mut pieces = Vec::new();
        for s in &self.states[si].states {
            let LayerState::Kv { k, v, .. } = s else { continue };
            for buf in [k, v].into_iter().filter(|b| !b.is_in_ram()) {
                pieces.extend((0..cfg.n_head_kv).filter_map(|h| {
                    let base = buf.as_ptr() as u64 + (h * self.ctx * row) as u64;
                    let (at, end) = ((base + (from * row) as u64).next_multiple_of(256), base + (self.ctx * row) as u64);
                    (at < end).then(|| (at, (end - at) as usize))
                }));
            }
        }
        pieces
    }

    /// The row from which loans may take experts: past everything the caches
    /// hold or a prefix match could reuse, with room for the next passes.
    /// Without KV loans only the spare slots (spare_vram.rs) are left, which
    /// have no limit.
    pub(super) fn loan_limit(&self) -> Option<usize> {
        match &self.loan {
            Some(l) => Some(self.n_past.max(self.history.len()) + 2 * l.margin),
            None => (self.spare.iter().any(|s| s.taken()) || self.scratch_lent()).then_some(usize::MAX),
        }
    }

    /// A move put an expert in a loan at row `p0`: the floor covers it.
    pub(super) fn loan_taken(&mut self, p0: usize) {
        if let Some(l) = self.loan.as_mut() {
            l.floor = l.floor.min(p0);
        }
    }

    /// Drops every loan for good (several slots would each need their own).
    pub(super) fn drop_kv_loans(&mut self) -> Result<()> {
        if self.loan.is_none() {
            return Ok(());
        }
        self.settle_moves()?;
        self.loan = None;
        for st in &self.states {
            device::set_device(st.device)?;
            for &layer in &st.layers {
                let Some(t) = mapped_triple(&self.model.layers[layer].ffn) else { continue };
                for tensor in t {
                    let m = tensor.mapped.as_ref().expect("checked");
                    m.close_rows();
                    m.publish(&tensor.data, tensor.expert_stride, &st.stream)?;
                }
                st.stream.synchronize()?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every loan is aligned, inside its span, over rows no lower than its
    /// limit says, and shares no byte with another; the layers get them evenly.
    #[test]
    fn loans_never_overlap_and_know_their_first_row() {
        let (ctx, row) = (200_000usize, 72usize);
        // Two heads of a cache, a third elsewhere, and an index of 512 bytes
        // every 8 tokens.
        let base = [(0x1000_0000u64, row, 1), (0x1000_0000 + (ctx * row) as u64, row, 1), (0x5000_0000, row, 1),
            (0x7000_0000, 512, 8)];
        let mut spans: Vec<Span> = base.iter().map(|&(base, row, tokens)| Span { base, free: ctx / tokens * row, row,
            tokens }).collect();
        let need = [[512_000usize, 512_000, 921_600], [665_600, 665_600, 921_600], [512_000, 512_000, 409_600]];
        let per = carve(&mut spans, &need, &[100, 100, 1]);
        assert_eq!(per[2].len(), 1, "a layer takes no more than it has room for");
        // Even but for the last scraps, which only the smaller experts fit.
        assert!(per[1].len() >= 8 && per[0].len().abs_diff(per[1].len()) <= 3, "{} and {}", per[0].len(), per[1].len());
        let mut used: Vec<(u64, u64)> = Vec::new();
        let mut lent = [false; 4];
        for (loans, need) in per.iter().zip(&need) {
            for l in loans {
                for (l, &n) in l.iter().zip(need) {
                    assert_eq!(l.addr % 256, 0);
                    let (i, &(s, row, tokens)) = base.iter().enumerate()
                        .find(|&(_, &(b, row, tokens))| l.addr >= b && l.addr + n as u64 <= b + (ctx / tokens * row) as u64)
                        .expect("a loan inside one span");
                    assert!(l.p0 / tokens * row <= (l.addr - s) as usize);
                    lent[i] = true;
                    used.push((l.addr, l.addr + n as u64));
                }
            }
        }
        assert_eq!(lent, [true; 4], "every span lends");
        used.sort();
        assert!(used.windows(2).all(|w| w[0].1 <= w[1].0), "two loans share bytes");
    }
}

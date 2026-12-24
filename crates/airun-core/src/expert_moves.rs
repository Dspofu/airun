//! Moves MoE experts between RAM and VRAM while the passes run.
//!
//! The experts that do not fit in VRAM stay in mapped host memory
//! ([`crate::model::MappedExperts`]), and which of them a layer routes to
//! drifts with the text. After every decode pass the routing counts come back
//! and each layer may trade its most used host-side expert for its least used
//! resident one. A layer keeps a few slots empty on both sides, so a trade is
//! two copies into places nothing reads (`hybrid::moe_move`, on a stream of
//! its own) and the next pass starts without waiting for them: it finds both
//! experts where they were, until its layer's plan kernel
//! (`hybrid::moe_stage_plan`) sees that the move landed and turns the tables
//! over. The places left behind are the empty ones once that pass is done.
//!
//! Prompt passes stay out of the scores the moves are chosen by: a prompt
//! routes unlike the reply that follows it.

use super::kv_loan::mapped_triple;
use super::*;
use crate::model::in_host;
use airun_cuda::hybrid::{MoeMoveJob, MoeMoveLayer, MoeMoveRec, MOE_MOVE_RECS};

/// What a routing still counts for one token later: the scores follow about
/// the last 80 tokens. Replaying Qwen4 Flash-Next's routing, twice as long or
/// half as long a memory found fewer experts in VRAM.
const DECAY_PER_TOKEN: f32 = 0.9873;
/// Routings (of the ~80 tokens a score covers) the expert moved in must be
/// ahead of the one it replaces by. Below one, a move saves less than it
/// copies; twice that where a miss crosses the same link as the moves, not
/// computed by the CPU.
const MARGIN: f32 = 1.0;
/// Share of the time between passes the moves may keep the link busy for.
const LINK_SHARE: f64 = 0.6;
/// Blocks of the move kernel: a few keep both PCIe directions at their
/// bandwidth (4.0 x8: 11 GB/s each way with 1-8 blocks, 6 with 32; the DMA
/// engines 6.8, and ~35 us of overhead per copy).
const MOVE_BLOCKS: usize = 4;
/// Moves a batch can have.
const BATCH: usize = 256;
/// Room for the job list of a batch's table uploads: a table and a residency
/// map for each of an expert's three tensors, three numbers a copy.
const UPLOAD_WORDS: usize = BATCH * 6 * 3 + 1;
/// Passes between saves of the routing profile (also saved on drop).
const PROFILE_SAVE_EVERY: usize = 512;

/// A move not yet in the tables.
struct Flight {
    /// The layer (within its GPU's), and which of its records reports it.
    local: usize,
    rec: usize,
    seq: u32,
    /// The expert moved in, and its VRAM place.
    hot: usize,
    to: usize,
    /// The expert moved out, and its host copy: none when a loan was free.
    cold: Option<(usize, usize)>,
}

/// One GPU's expert moves.
pub(super) struct ExpertMoves {
    stream: Stream,
    /// Per local layer, what its plan kernel reads, and what it holds once no
    /// move is under way.
    recs: DeviceBuffer<MoeMoveLayer>,
    settled: Vec<MoeMoveLayer>,
    /// MOE_MOVE_RECS a layer: the last move each record's plan applied.
    done: airun_cuda::PinnedBuffer<u32>,
    jobs: airun_cuda::PinnedBuffer<MoeMoveJob>,
    jobs_dev: DeviceBuffer<MoeMoveJob>,
    /// Around the last batch, whose bytes each way `timed` holds until its
    /// speed is read.
    span: (airun_cuda::Event, airun_cuda::Event),
    timed: Option<usize>,
    ns_per_byte: f64,
    /// Between the ends of the last passes.
    last: Option<std::time::Instant>,
    gap_ns: f64,
    flights: Vec<Flight>,
    seq: u32,
    /// Per local layer, its empty VRAM slots and host copies.
    free: Vec<(Vec<usize>, Vec<usize>)>,
    /// Per (local layer, expert), whether a move has it, and its routings
    /// lately.
    busy: Vec<bool>,
    scores: Vec<f32>,
    /// The last batch's table uploads: their job list in RAM and on the GPU,
    /// and when they were done with it. (A buffer of their own each time held
    /// the host 0.6 ms: allocating and freeing wait for the GPU.)
    uploads: (airun_cuda::PinnedBuffer<u64>, DeviceBuffer<u64>, airun_cuda::Event),
    /// The next batch, in the layers' order.
    chosen: Vec<Choice>,
    /// Moves landed and passes seen, for AIRUN_HOST_TIMING.
    landed: u64,
    passes: u64,
}

impl ExpertMoves {
    /// For the GPU `dev` whose layers are `layers`; None when none of them
    /// keeps a slot empty (AIRUN_EXPERT_SPARES=0, or every expert in VRAM).
    pub(super) fn new(dev: i32, layers: &[usize], model: &Model, stream: &Stream) -> Result<Option<Self>> {
        let Some(moe) = model.config.moe.as_ref() else { return Ok(None) };
        let done = airun_cuda::PinnedBuffer::<u32>::new(layers.len().max(1) * MOE_MOVE_RECS)?;
        let done_dev = done.device_ptr(dev)? as u64;
        let mut settled = vec![MoeMoveLayer::default(); layers.len()];
        let mut free = vec![(Vec::new(), Vec::new()); layers.len()];
        for (i, &l) in layers.iter().enumerate() {
            let Some(t) = mapped_triple(&model.layers[l].ffn) else { continue };
            let maps = t.map(|t| t.mapped.as_ref().expect("mapped_triple checked it"));
            settled[i].tab = maps.map(|m| m.table.as_ptr() as u64);
            settled[i].res = maps.map(|m| m.resident.as_ptr() as u64);
            settled[i].done = done_dev + (i * MOE_MOVE_RECS * std::mem::size_of::<u32>()) as u64;
            let (vram, host) = maps[0].spare_slots();
            free[i] = (vram.collect(), host.collect());
        }
        if free.iter().all(|f| f.0.is_empty()) {
            return Ok(None);
        }
        // Seeded from the routing profile at the scores' steady state, so the
        // first passes weigh what they route against the long-run use.
        let ne = moe.n_experts;
        let mut scores = vec![0.0; layers.len() * ne];
        if let Some(p) = &model.expert_profile {
            let steady = moe.n_experts_used as f32 / (1.0 - DECAY_PER_TOKEN);
            for (i, &l) in layers.iter().enumerate() {
                if let Some(sh) = p.borrow().shares(l) {
                    scores[i * ne..(i + 1) * ne].iter_mut().zip(sh).for_each(|(d, x)| *d = x * steady);
                }
            }
        }
        let gbps = crate::loader::h2d_gbps(dev).filter(|&g| g > 0.0).unwrap_or(1.0);
        device::set_device(dev)?;
        Ok(Some(Self {
            stream: Stream::new(dev)?,
            recs: DeviceBuffer::from_slice(dev, &settled, stream)?,
            settled,
            done,
            jobs: airun_cuda::PinnedBuffer::new(BATCH)?,
            jobs_dev: DeviceBuffer::new(dev, BATCH)?,
            span: (airun_cuda::Event::new()?, airun_cuda::Event::new()?),
            timed: None,
            ns_per_byte: 1.0 / gbps,
            last: None,
            gap_ns: 0.0,
            flights: Vec::new(),
            seq: 0,
            free,
            busy: vec![false; layers.len() * ne],
            scores,
            uploads: (airun_cuda::PinnedBuffer::new(UPLOAD_WORDS)?, DeviceBuffer::new(dev, UPLOAD_WORDS)?,
                airun_cuda::Event::new()?),
            chosen: Vec::new(),
            landed: 0,
            passes: 0,
        }))
    }

    /// What local layer `local`'s plan kernel gets.
    pub(super) fn layer_ptr(&self, local: usize) -> *mut std::ffi::c_void {
        self.recs.offset_ptr(local)
    }

    /// How much local layer `local` routed to each of its `ne` experts lately.
    pub(super) fn layer_scores(&self, local: usize, ne: usize) -> &[f32] {
        &self.scores[local * ne..(local + 1) * ne]
    }

    /// The tables follow move `f` now: so do the places, and what it left
    /// behind is empty.
    fn land(&mut self, f: Flight, t: [&GpuTensor; 3], ne: usize) {
        let gm = t[0].mapped.as_ref().expect("mapped_triple checked it");
        let from = gm.place.borrow()[f.hot];
        let left = f.cold.map(|(e, _)| gm.place.borrow()[e]);
        for t in t {
            let tm = t.mapped.as_ref().expect("mapped_triple checked it");
            tm.moved_in(f.hot, f.to);
            if let Some((e, copy)) = f.cold {
                tm.moved_out(e, copy);
            }
        }
        // In a loan the expert keeps its host copy.
        if let (Err(copy), true) = (from, gm.owned(Ok(f.to))) {
            self.free[f.local].1.push(copy);
        }
        if let Some(Ok(slot)) = left {
            self.free[f.local].0.push(slot);
        }
        self.busy[f.local * ne + f.hot] = false;
        if let Some((e, _)) = f.cold {
            self.busy[f.local * ne + e] = false;
        }
        let r = &mut self.settled[f.local].rec[f.rec];
        (r.ready, r.applied) = (f.seq, f.seq);
        self.landed += 1;
    }
}

impl Flight {
    /// Lets the CPU know, which reads experts of its own accord too
    /// (moe_cpu.rs), before the copy this one leaves behind is written over.
    fn tell(&self, cpu: Option<&crate::moe_cpu::CpuExperts>, layer: usize) {
        if let Some(cx) = cpu {
            cx.set_expert(layer, self.hot, None);
            if let Some((e, copy)) = self.cold {
                cx.set_expert(layer, e, Some(copy));
            }
        }
    }
}

/// A move chosen for a layer, before the batch is cut to size.
struct Choice {
    gain: f32,
    local: usize,
    hot: usize,
    /// The resident it replaces; none when a loan is free.
    cold: Option<usize>,
    /// The loan it goes to, if any.
    loan: Option<usize>,
}

impl Runtime {
    /// Called after every pass. A decode pass's routing counts choose the
    /// next expert moves (see the module's notes); a prompt pass sets
    /// `prompt_pass` first, and its counts go only into the routing profile
    /// and the hit rate.
    pub(crate) fn rebalance_experts(&mut self) -> Result<()> {
        self.note_routing()?;
        self.place_experts()
    }

    /// The first half of [`Self::rebalance_experts`], a few queued copies.
    pub(crate) fn note_routing(&mut self) -> Result<()> {
        let prompt = std::mem::take(&mut self.prompt_pass);
        self.flush_counts(prompt)?;
        self.place_due |= !prompt;
        Ok(())
    }

    /// The second half: the moves the last decode pass's routing calls for.
    /// Nothing without a decode pass since the last call.
    pub(crate) fn place_experts(&mut self) -> Result<()> {
        self.choose_moves()?;
        self.launch_moves()
    }

    /// Chooses those moves: ~1 ms of host work over 48 layers, which a
    /// speculative step does while its verify runs.
    pub(super) fn choose_moves(&mut self) -> Result<()> {
        if !std::mem::take(&mut self.place_due) {
            return Ok(());
        }
        for si in 0..self.states.len() {
            self.choose_moves_on(si)?;
        }
        self.decode_passes += 1;
        if self.decode_passes % PROFILE_SAVE_EVERY == 0 {
            self.save_expert_profile();
        }
        Ok(())
    }

    /// Starts copying the chosen ones. Between two passes only: an expert in a
    /// KV loan gives up its place at once.
    pub(super) fn launch_moves(&mut self) -> Result<()> {
        let mut lent = usize::MAX;
        for si in 0..self.states.len() {
            lent = lent.min(self.launch_moves_on(si)?);
        }
        self.loan_taken(lent);
        Ok(())
    }

    /// Copies the GPUs' routing counts out and zeroes them, without waiting.
    /// See `CountFlush`.
    fn flush_counts(&mut self, prompt: bool) -> Result<()> {
        for st in &self.states {
            let Some(m) = &st.moe else { continue };
            let (Some(counts), Some(f)) = (&m.counts, &m.flush) else { continue };
            let mut f = f.borrow_mut();
            device::set_device(st.device)?;
            if f.prompt.len() == FLUSH_SLOTS {
                f.landed.synchronize()?;
                f.drain();
            }
            let (i, len) = (f.prompt.len(), f.len);
            // Read only past `landed` (move_experts, above).
            counts.copy_to_host(&mut f.slots.as_mut_slice()[i * len..(i + 1) * len], &st.stream)?;
            f.landed.record(&st.stream)?;
            counts.fill_zero(&st.stream)?;
            f.prompt.push(prompt);
        }
        Ok(())
    }

    /// One GPU's part of [`Self::choose_moves`].
    fn choose_moves_on(&self, si: usize) -> Result<()> {
        let st = &self.states[si];
        let (Some(moe), Some(m)) = (self.model.config.moe.as_ref(), &st.moe) else { return Ok(()) };
        let Some(f) = &m.flush else { return Ok(()) };
        let ne = moe.n_experts;
        device::set_device(st.device)?;
        let mut f = f.borrow_mut();
        // The counted passes are over: what they read may be reused. A later
        // one may be running, but not over what a landed move left: its plans
        // put those moves in the tables.
        f.landed.synchronize()?;
        f.drain();
        let f = &mut *f;
        let mut mv = m.moves.as_ref().map(|mv| mv.borrow_mut());
        if let Some(mv) = mv.as_deref_mut() {
            let mut i = 0;
            while i < mv.flights.len() {
                let at = mv.flights[i].local * MOE_MOVE_RECS + mv.flights[i].rec;
                // SAFETY: a live element, written once that layer's plan has
                // the move in its tables.
                if unsafe { std::ptr::read_volatile(&mv.done.as_slice()[at]) } != mv.flights[i].seq {
                    i += 1;
                    continue;
                }
                let flight = mv.flights.swap_remove(i);
                let layer = st.layers[flight.local];
                let t = mapped_triple(&self.model.layers[layer].ffn).expect("only mapped layers have moves");
                flight.tell(m.cpu.as_ref(), layer);
                mv.land(flight, t, ne);
            }
        }

        // The pass's routings, into the profile, the hit rate and the scores.
        let first = st.layers.iter().position(|&l| mapped_triple(&self.model.layers[l].ffn).is_some());
        let tokens = first.map_or(0, |i| f.decode_sum[i * ne..(i + 1) * ne].iter().sum::<u32>() as usize
            / moe.n_experts_used.max(1));
        let prompted = f.prompt_sum.iter().any(|&c| c > 0);
        let decay = DECAY_PER_TOKEN.powi(tokens as i32);
        let (mut hits, mut misses) = m.mapped_hits.get();
        for (local, &layer) in st.layers.iter().enumerate() {
            let Some(t) = mapped_triple(&self.model.layers[layer].ffn) else { continue };
            let place = t[0].mapped.as_ref().expect("mapped_triple checked it").place.borrow();
            let at = local * ne..(local + 1) * ne;
            for sum in [&f.decode_sum[at.clone()], &f.prompt_sum[at.clone()]].into_iter()
                .take(if prompted { 2 } else { 1 }) {
                for (&c, p) in sum.iter().zip(place.iter()) {
                    if in_host(p) { misses += u64::from(c) } else { hits += u64::from(c) }
                }
                if let Some(prof) = &self.model.expert_profile {
                    prof.borrow_mut().add(layer, sum);
                }
            }
            if let (Some(mv), true) = (mv.as_deref_mut(), tokens > 0) {
                for (s, &c) in mv.scores[at.clone()].iter_mut().zip(&f.decode_sum[at]) {
                    *s = *s * decay + c as f32;
                }
            }
        }
        m.mapped_hits.set((hits, misses));
        if let (Some(cx), true) = (&m.cpu, tokens > 0) {
            let mean = moe.n_experts_used as f32 / (1.0 - DECAY_PER_TOKEN) / ne as f32;
            for (local, &layer) in st.layers.iter().enumerate() {
                let Some(t) = mapped_triple(&self.model.layers[layer].ffn) else { continue };
                let place = t[0].mapped.as_ref().expect("mapped_triple checked it").place.borrow();
                let scores = mv.as_deref().map(|mv| mv.layer_scores(local, ne));
                cx.set_experts(layer, place.iter().enumerate().map(|(e, p)| {
                    (p.err().filter(|_| in_host(p)), scores.map_or(0.0, |s| s[e] / mean))
                }));
            }
        }
        if prompted {
            f.prompt_sum.fill(0);
        }
        if let (Some(mv), true) = (mv.as_deref_mut(), tokens > 0) {
            self.next_moves(st, m, mv, &f.decode_sum, ne);
        }
        f.decode_sum.fill(0);
        Ok(())
    }

    /// The next moves from the scores and `routed`, the last pass's counts.
    fn next_moves(&self, st: &DeviceState, m: &MoeScratch, mv: &mut ExpertMoves, routed: &[u32], ne: usize) {
        let now = std::time::Instant::now();
        if let Some(last) = mv.last.replace(now) {
            let gap = (now - last).as_nanos() as f64;
            // A pause between replies is no pass.
            if gap < 1e9 {
                mv.gap_ns = if mv.gap_ns > 0.0 { 0.8 * mv.gap_ns + 0.2 * gap } else { gap };
            }
        }
        mv.passes += 1;
        let limit = self.loan_limit();
        let mut choices: Vec<Choice> = Vec::new();
        for (local, &layer) in st.layers.iter().enumerate() {
            let Some(t) = mapped_triple(&self.model.layers[layer].ffn) else { continue };
            let under_way = mv.flights.iter().filter(|x| x.local == local).count();
            let room = MOE_MOVE_RECS - under_way.min(MOE_MOVE_RECS);
            if room == 0 {
                continue;
            }
            let gm = t[0].mapped.as_ref().expect("mapped_triple checked it");
            let place = gm.place.borrow();
            let (sc, busy) = (&mv.scores[local * ne..(local + 1) * ne], &mv.busy[local * ne..(local + 1) * ne]);
            let margin = if m.cpu.as_ref().is_some_and(|c| c.serves(layer)) { MARGIN } else { 2.0 * MARGIN };
            let mut loans: Vec<usize> = limit.map(|l| gm.free_loans(l)).unwrap_or_default();
            loans.retain(|&li| !mv.flights.iter().any(|x| x.local == local && x.to == gm.loan_place(li)));
            // Host-side experts the pass routed to, the most used first; for an
            // empty loan any that was used lately.
            let mut hot: Vec<usize> = (0..ne).filter(|&e| (routed[local * ne + e] > 0 || !loans.is_empty() && sc[e] > margin)
                && in_host(&place[e]) && !busy[e]).collect();
            if hot.is_empty() {
                continue;
            }
            hot.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]));
            // Residents, the least used first: as many as can be replaced.
            let mut cold: Vec<usize> = Vec::with_capacity(room + 1);
            for e in (0..ne).filter(|&e| place[e].is_ok() && !busy[e]) {
                let at = cold.partition_point(|&c| sc[c] <= sc[e]);
                if at < room {
                    cold.insert(at, e);
                    cold.truncate(room);
                }
            }
            let mut loans = loans.into_iter();
            let mut cold = cold.into_iter().peekable();
            let mut spare = mv.free[local].0.len().min(mv.free[local].1.len());
            for hot in hot.into_iter().take(room) {
                if let Some(li) = loans.next() {
                    if sc[hot] > margin {
                        choices.push(Choice { gain: sc[hot], local, hot, cold: None, loan: Some(li) });
                    }
                    continue;
                }
                let Some(&c) = cold.peek() else { break };
                let gain = sc[hot] - sc[c];
                if gain <= margin {
                    break;
                }
                if gm.owned(place[c]) {
                    // Both sides need an empty place.
                    if spare == 0 {
                        break;
                    }
                    spare -= 1;
                }
                choices.push(Choice { gain, local, hot, cold: Some(c), loan: None });
                cold.next();
            }
        }
        // The best of them, as many bytes as the link moves in its share of
        // the time between passes; then in the layers' order, which is how the
        // next pass comes to them.
        choices.sort_by(|a, b| b.gain.total_cmp(&a.gain));
        let gap = if mv.gap_ns > 0.0 { mv.gap_ns } else { 1e7 };
        let budget = (LINK_SHARE * gap / mv.ns_per_byte) as usize;
        let mut bytes = 0usize;
        let mut n = 0;
        while n < choices.len().min(BATCH) && (n == 0 || bytes + self.move_bytes(st, &choices[n]) <= budget) {
            bytes += self.move_bytes(st, &choices[n]);
            n += 1;
        }
        choices.truncate(n);
        choices.sort_by_key(|c| c.local);
        mv.chosen = choices;
    }

    /// What a move copies each way.
    fn move_bytes(&self, st: &DeviceState, c: &Choice) -> usize {
        mapped_triple(&self.model.layers[st.layers[c.local]].ffn)
            .map_or(0, |t| t.iter().map(|t| t.expert_stride).sum::<usize>())
    }

    /// One GPU's part of [`Self::launch_moves`]; the choices wait for the
    /// batch before them. Returns the lowest row of the KV loans it put
    /// experts in.
    fn launch_moves_on(&self, si: usize) -> Result<usize> {
        let st = &self.states[si];
        let mut lent = usize::MAX;
        let (Some(moe), Some(m)) = (self.model.config.moe.as_ref(), &st.moe) else { return Ok(lent) };
        let Some(mv) = m.moves.as_ref() else { return Ok(lent) };
        let ne = moe.n_experts;
        let mut mv = mv.borrow_mut();
        let mv = &mut *mv;
        if mv.chosen.is_empty() {
            return Ok(lent);
        }
        device::set_device(st.device)?;
        if !mv.stream.query()? {
            return Ok(lent);
        }
        if let Some(bytes) = mv.timed.take() {
            let ns = f64::from(airun_cuda::Event::elapsed_ms(&mv.span.0, &mv.span.1)?) * 1e6 / bytes.max(1) as f64;
            mv.ns_per_byte = 0.75 * mv.ns_per_byte + 0.25 * ns;
        }
        let limit = self.loan_limit();
        let (mut n, mut bytes) = (0, 0);
        let mut released = CopyBatch::default();
        for c in std::mem::take(&mut mv.chosen) {
            let t = mapped_triple(&self.model.layers[st.layers[c.local]].ffn).expect("chosen from the mapped layers");
            let maps = t.map(|t| t.mapped.as_ref().expect("mapped_triple checked it"));
            let place = |e: usize| maps[0].place.borrow()[e];
            let Some(rec) = (0..MOE_MOVE_RECS).find(|&r| !mv.flights.iter().any(|x| x.local == c.local && x.rec == r))
                else { continue };
            // A prompt, another conversation or the KV cache's growth may have
            // moved things since the choice.
            let idle = |e: usize| !mv.busy[c.local * ne + e];
            let spare = !mv.free[c.local].0.is_empty() && !mv.free[c.local].1.is_empty();
            if !(idle(c.hot) && in_host(&place(c.hot)) && match (c.loan, c.cold) {
                (Some(li), _) => limit.is_some_and(|l| maps[0].free_loans(l).contains(&li))
                    && !mv.flights.iter().any(|x| x.local == c.local && x.to == maps[0].loan_place(li)),
                (None, Some(e)) => idle(e) && place(e).is_ok() && (spare || !maps[0].owned(place(e))),
                (None, None) => false,
            }) {
                continue;
            }
            mv.seq = mv.seq.wrapping_add(1).max(1);
            // Where the expert goes, and the one it replaces.
            let (to, cold) = match (c.loan, c.cold) {
                (Some(li), _) => (maps[0].loan_place(li), None),
                (None, Some(e)) if maps[0].owned(place(e)) => {
                    let (vram, host) = &mut mv.free[c.local];
                    let (Some(slot), Some(copy)) = (vram.pop(), host.pop()) else {
                        return Err(CoreError::Other("an expert move without an empty slot; this is a bug, \
                            AIRUN_EXPERT_SPARES=0 avoids it".into()));
                    };
                    (slot, Some((e, copy)))
                }
                // In a loan: it has its host copy, so the loan is empty as
                // soon as the tables say so, before the next pass.
                (None, Some(e)) => {
                    let to = place(e).expect("a resident expert");
                    maps.iter().for_each(|tm| tm.release(e));
                    publish_into(&mut released, t, &st.stream)?;
                    (to, None)
                }
                (None, None) => unreachable!("a move goes to a loan or replaces an expert"),
            };
            if !maps[0].owned(Ok(to)) {
                lent = lent.min(maps[0].loans()[to - maps[0].loan_place(0)].p0);
            }
            let mut job = MoeMoveJob { rec: mv.recs.offset_ptr(c.local) as u64
                + (std::mem::offset_of!(MoeMoveLayer, rec) + rec * std::mem::size_of::<MoeMoveRec>()) as u64,
                fill: MoeMoveRec { ready: mv.seq, applied: 0, hot: c.hot as i32,
                    cold: cold.map_or(-1, |(e, _)| e as i32), ..Default::default() },
                ..Default::default() };
            for (k, (t, tm)) in t.iter().zip(&maps).enumerate() {
                let at = |p| tm.place_addr(&t.data, t.expert_stride, p);
                job.units[k] = (t.expert_stride / 16) as u64;
                job.hot_src[k] = at(place(c.hot));
                job.fill.vram[k] = at(Ok(to));
                if let Some((e, copy)) = cold {
                    job.cold_src[k] = at(place(e));
                    job.fill.host[k] = at(Err(copy));
                }
            }
            mv.jobs.as_mut_slice()[n] = job;
            n += 1;
            bytes += self.move_bytes(st, &c);
            mv.busy[c.local * ne + c.hot] = true;
            if let Some((e, _)) = cold {
                mv.busy[c.local * ne + e] = true;
            }
            mv.flights.push(Flight { local: c.local, rec, seq: mv.seq, hot: c.hot, to, cold });
        }
        if n == 0 {
            return Ok(lent);
        }
        let copies = released.src.len();
        if copies > 0 {
            let (list, dev, read) = &mut mv.uploads;
            read.synchronize()?;
            let words = list.as_mut_slice().iter_mut().zip(released.list()).map(|(to, w)| *to = w).count();
            dev.copy_from_host_at(0, &list.as_slice()[..words], &st.stream)?;
            hybrid::moe_copy_jobs(dev.as_ptr(), dev.offset_ptr(copies), dev.offset_ptr(2 * copies), copies, 8,
                &st.stream)?;
            read.record(&st.stream)?;
        }
        mv.jobs_dev.copy_from_host_at(0, &mv.jobs.as_slice()[..n], &mv.stream)?;
        mv.span.0.record(&mv.stream)?;
        hybrid::moe_move(mv.jobs_dev.as_ptr(), n, MOVE_BLOCKS, &mv.stream)?;
        mv.span.1.record(&mv.stream)?;
        mv.timed = Some(bytes);
        if host_timing() && mv.passes % 8 == 0 {
            let (h, x) = m.mapped_hits.get();
            eprintln!("host: {n} expert moves ({:.0} MB each way), {:.1} a pass so far at {:.1} GB/s; {:.1}% of the \
                       routings in VRAM since load; {:.1} ms a pass", bytes as f64 / 1e6,
                mv.landed as f64 / mv.passes as f64, 1.0 / mv.ns_per_byte, 100.0 * h as f64 / (h + x).max(1) as f64,
                mv.gap_ns / 1e6);
        }
        Ok(lent)
    }

    /// Waits for every move under way and puts it in the tables, for what is
    /// about to rewrite them from the places (KV loans, a layer-by-layer
    /// prompt pass).
    pub(super) fn settle_moves(&self) -> Result<()> {
        let Some(ne) = self.model.config.moe.as_ref().map(|m| m.n_experts) else { return Ok(()) };
        for st in &self.states {
            let Some(mv) = st.moe.as_ref().and_then(|m| m.moves.as_ref()) else { continue };
            let mut mv = mv.borrow_mut();
            let mv = &mut *mv;
            if mv.flights.is_empty() {
                continue;
            }
            device::set_device(st.device)?;
            mv.stream.synchronize()?;
            st.stream.synchronize()?;
            let mut locals = Vec::new();
            for f in std::mem::take(&mut mv.flights) {
                locals.push(f.local);
                let layer = st.layers[f.local];
                let t = mapped_triple(&self.model.layers[layer].ffn).expect("only mapped layers have moves");
                f.tell(st.moe.as_ref().and_then(|m| m.cpu.as_ref()), layer);
                mv.land(f, t, ne);
            }
            locals.sort_unstable();
            locals.dedup();
            let mut batch = CopyBatch::default();
            for &local in &locals {
                let t = mapped_triple(&self.model.layers[st.layers[local]].ffn).expect("only mapped layers have moves");
                publish_into(&mut batch, t, &st.stream)?;
                mv.recs.copy_from_host_at(local, &mv.settled[local..=local], &st.stream)?;
            }
            let _jobs = batch.launch(st.device, &st.stream)?;
            // The table mirrors are reused by the next publish.
            st.stream.synchronize()?;
        }
        Ok(())
    }
}

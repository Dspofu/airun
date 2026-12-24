//! A second GPU as a pool of experts (kernels/pool.cu).
//!
//! A GPU behind a slow host link cannot take part in what the experts in RAM
//! cost, so it used to get whole layers, and then waited while the fast GPU
//! ran its own: on a decode pass the two took turns. Instead it now holds the
//! experts of every layer that are routed to the most (loader::plan_pool,
//! [`crate::model::PoolLayer`]) and computes their share of each layer while
//! the first GPU, the home, computes the rest. What crosses the slow link is a
//! pass's rows, a few KiB a token and layer.
//!
//! A pass below GROUPED_MIN tokens talks through a mailbox in mapped host
//! memory: the pool's part of all layers is queued at once
//! ([`Runtime::pool_start`]), and its kernels wait there for the home's rows.
//! A prompt batch hands its rows over with asynchronous copies (pool_prompt.rs).

use super::*;
use crate::model::PoolLayer;
use airun_cuda::pool;

/// Residency marks of an expert the other GPU computes: on the home, on the pool.
pub(super) const AWAY_HOME: i32 = 3;
pub(super) const AWAY_POOL: i32 = 2;

pub(super) struct ExpertPool {
    /// The pool's shard, which holds no layer but the output head.
    si: usize,
    /// Its part of the decode passes runs beside the head's and the drafts'.
    stream: Stream,
    mbox: airun_cuda::PinnedBuffer<u8>,
    /// What its flag that a side gave up starts as ([`pool::patience`]).
    patience: u32,
    /// Requests posted, counted on each side.
    pub(super) seq_home: DeviceBuffer<u32>,
    seq_pool: DeviceBuffer<u32>,
    /// A request on the pool, as run_moe's and run_moe_few's scratch.
    few: moe_few::MoeFew,
    /// The searches it does in sparse layers' indexes (index_share.rs).
    pub(super) index: Option<index_share::IndexShare>,
    /// The n-gram block's products it computes for the home (ple_share.rs).
    pub(super) ple: Option<ple_share::PleShare>,
    /// What tells it the experts it will be asked for next (pool_ahead.rs).
    pub(super) ahead: Option<pool_ahead::PoolAhead>,
    /// n_embd.
    pub(super) d: usize,
    /// Keeps its link to the host awake while a pass runs (pool::awake).
    awake: Stream,
    awake_from: airun_cuda::Event,
    awake_until: airun_cuda::Event,
    passes: DeviceBuffer<u32>,
    ids: DeviceBuffer<i32>,
    weights: DeviceBuffer<f32>,
    sidx: DeviceBuffer<i32>,
    q8: DeviceBuffer<u8>,
    h: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    /// Per token count, the pool's part of a pass: the layers before the PLE
    /// layer, whose rows the host may still be reading from disk, and the
    /// rest; then the same of a speculative verify, and of one that asks it to
    /// search.
    programs: std::cell::RefCell<Vec<[Option<airun_cuda::Graph>; 6]>>,
    /// A pass was started and its results not read yet.
    open: std::cell::Cell<bool>,
    /// The home is done with what it ran before a pass ([`Runtime::pool_start`]).
    home_free: airun_cuda::Event,
    pub(super) prompt: Option<pool_prompt::PoolPrompt>,
}

impl ExpertPool {
    /// The pool of a model loaded with one ([`PoolLayer`]), or None.
    pub(super) fn new(model: &Model, states: &[DeviceState], max_batch: usize, ctx: usize) -> Result<Option<Self>> {
        let cfg = &model.config;
        let (Some(moe), Some(dev)) = (&cfg.moe, model.layers.iter().find_map(|l| l.pool.as_ref()).map(|p| p.device))
        else { return Ok(None) };
        let (Some(si), Some(home)) = (states.iter().position(|s| s.device == dev), states.first()) else {
            return Err(CoreError::Other("experts are pooled on a GPU the plan left out; this is a bug".into()));
        };
        let (d, k) = (cfg.n_embd, moe.n_experts_used);
        let tokens = GROUPED_MIN - 1;
        let own = pool::mailbox_bytes(d).next_multiple_of(256);
        let searches = index_share::IndexShare::area_bytes(cfg, ctx).next_multiple_of(256);
        let mbox = airun_cuda::PinnedBuffer::<u8>::new(own + searches + ple_share::PleShare::area_bytes(model))?;
        device::set_device(home.device)?;
        let seq_home = DeviceBuffer::zeroed(home.device, pool::HOME_WORDS, &home.stream)?;
        let home_free = airun_cuda::Event::new()?;
        home.stream.synchronize()?;
        let prompt = (max_batch >= GROUPED_MIN).then(|| pool_prompt::PoolPrompt::new(cfg, k, home.device, dev, max_batch))
            .transpose()?;
        device::set_device(dev)?;
        let stream = Stream::new(dev)?;
        let it = Self {
            si,
            mbox,
            patience: pool::patience(&[home.device, dev]),
            seq_home,
            seq_pool: DeviceBuffer::zeroed(dev, 1, &stream)?,
            few: moe_few::MoeFew::new(&stream, k, moe.expert_ff)?,
            index: index_share::IndexShare::new(cfg, ctx, own, home, &stream)?,
            ple: ple_share::PleShare::new(model, own + searches, home, &stream)?,
            ahead: pool_ahead::PoolAhead::new(model, home, &stream)?,
            d,
            awake: Stream::new(dev)?,
            awake_from: airun_cuda::Event::new()?,
            awake_until: airun_cuda::Event::new()?,
            passes: DeviceBuffer::zeroed(dev, pool::PASS_WORDS, &stream)?,
            ids: DeviceBuffer::new(dev, tokens * k)?,
            weights: DeviceBuffer::new(dev, tokens * k)?,
            sidx: DeviceBuffer::new(dev, tokens * k)?,
            q8: DeviceBuffer::new(dev, hybrid::moe_q8_scratch_bytes(d, k, moe.expert_ff) + 16)?,
            h: DeviceBuffer::new(dev, tokens * k * moe.expert_ff)?,
            y: DeviceBuffer::zeroed(dev, tokens * d, &stream)?,
            programs: Default::default(),
            open: std::cell::Cell::new(false),
            home_free,
            prompt,
            stream,
        };
        it.clear();
        it.stream.synchronize()?;
        home.stream.synchronize()?;
        Ok(Some(it))
    }

    pub(super) fn shard(&self) -> usize {
        self.si
    }

    /// Where its part of the decode passes runs.
    pub(super) fn stream(&self) -> &Stream {
        &self.stream
    }

    /// The last request taken, and the last whose rows were seen to be there.
    pub(super) fn requests(&self) -> *const std::ffi::c_void {
        self.seq_pool.as_ptr()
    }
    pub(super) fn rowed(&self) -> *const std::ffi::c_void {
        self.passes.offset_ptr(pool::PASS_ROWED) as *const _
    }

    /// A word of the mailbox (pool::SEQ, DONE, STOP, ROWED).
    pub(super) fn word(&self, at: usize) -> *mut u32 {
        // SAFETY: the mailbox is longer than its header.
        unsafe { self.mbox.as_raw().cast::<u8>().add(at).cast() }
    }

    /// The mailbox as GPU `device` addresses it.
    pub(super) fn mbox_on(&self, device: i32) -> Result<*mut std::ffi::c_void> {
        Ok(self.mbox.device_ptr(device)? as *mut std::ffi::c_void)
    }

    fn gave_up(&self) -> bool {
        // SAFETY: an aligned word of a live allocation both GPUs may write.
        unsafe { self.word(pool::STOP).read_volatile() & pool::LOST != 0 }
    }

    /// Empties the mailbox. Both GPUs are idle.
    fn clear(&self) {
        // SAFETY: all of a live allocation, which nothing else reads or writes.
        unsafe {
            std::ptr::write_bytes(self.word(pool::SEQ).cast::<u8>(), 0, self.mbox.as_slice().len());
            self.word(pool::STOP).write_volatile(self.patience);
        }
    }
}

impl Runtime {
    /// Layer `layer`'s experts on the pool, when shard `si` runs the layer and
    /// another GPU holds some of its experts.
    pub(super) fn pooled(&self, si: usize, layer: usize) -> Option<(&ExpertPool, &PoolLayer)> {
        let p = self.pool.as_ref().filter(|p| p.si != si)?;
        Some((p, self.model.layers.get(layer)?.pool.as_ref()?))
    }

    /// Whether a pass of `n` tokens can be captured into graphs: a prompt batch
    /// trades rows with the pool by events between the GPUs, which cannot.
    pub(super) fn pool_captures(&self, n: usize) -> bool {
        self.pool.is_none() || n < GROUPED_MIN
    }

    /// Queues the pool's part of a pass of `n` tokens the home is about to
    /// queue: with `rest` false the layers before the PLE layer, with it the
    /// others, to be queued once the PLE rows are read (the kernels wait for
    /// the home's rows only so long). `verify`: a speculative verify of one
    /// conversation, whose searches in the sparse layers' indexes it does too.
    pub(super) fn pool_start(&self, n: usize, rest: bool, verify: bool) -> Result<()> {
        if !rest {
            self.pool_ready(n, verify)?;
        }
        self.pool_launch(n, rest, verify)
    }

    /// Before the home queues a pass of `n` tokens: the pool's part of it
    /// ([`Self::pool_launch`]) starts after what the home still does, and is
    /// captured if none like it was before. That has to be done while no kernel
    /// on the pool waits: a new graph that needs memory waits until its GPU has
    /// nothing to do, and with it the host, which other kernels wait for.
    pub(super) fn pool_ready(&self, n: usize, verify: bool) -> Result<()> {
        let Some(p) = self.pool.as_ref().filter(|_| n < GROUPED_MIN) else { return Ok(()) };
        if p.open.replace(true) {
            // The last pass's results were never read: a chunk of a prompt.
            if self.pool_settle()? {
                return Err(self.pool_lost());
            }
            p.open.set(true);
        }
        // The pool's kernels wait for the home's rows only so long, and the
        // home may still be at a prompt's last batch.
        if !self.states[0].stream.query()? {
            let home = self.states[0].device;
            device::set_device(home)?;
            p.home_free.record(&self.states[0].stream)?;
            device::set_device(p.stream.device())?;
            p.stream.wait_for(&p.home_free)?;
            device::set_device(home)?;
        }
        if graphs_disabled() {
            return Ok(());
        }
        device::set_device(p.stream.device())?;
        let captured = [false, true].into_iter().filter(|&rest| !self.pool_layers(rest).is_empty())
            .try_for_each(|rest| self.pool_program(p, n, rest, verify, |_| Ok(())));
        device::set_device(self.states[0].device)?;
        captured
    }

    /// [`Self::pool_start`] once [`Self::pool_ready`] was called; the home may
    /// have started its own part.
    pub(super) fn pool_launch(&self, n: usize, rest: bool, verify: bool) -> Result<()> {
        let Some(p) = self.pool.as_ref().filter(|_| n < GROUPED_MIN) else { return Ok(()) };
        let layers = self.pool_layers(rest);
        if layers.is_empty() {
            return Ok(());
        }
        device::set_device(p.stream.device())?;
        let queued = if graphs_disabled() {
            self.pool_queue(p, layers, n, verify)
        } else {
            self.pool_program(p, n, rest, verify, |g| Ok(g.launch(&p.stream)?))
        };
        device::set_device(self.states[0].device)?;
        queued
    }

    /// The home's layers before the PLE layer, or with `rest` the others.
    fn pool_layers(&self, rest: bool) -> &[usize] {
        let layers = &self.states[0].layers;
        let at = self.model.config.ple.as_ref().and_then(|c| layers.iter().position(|&l| l == c.layer)).unwrap_or(0);
        if rest { &layers[at..] } else { &layers[..at] }
    }

    /// Hands `then` the graph of [`Self::pool_launch`]'s kernels.
    fn pool_program(&self, p: &ExpertPool, n: usize, rest: bool, verify: bool,
        then: impl FnOnce(&airun_cuda::Graph) -> Result<()>) -> Result<()> {
        let layers = self.pool_layers(rest);
        let mut programs = p.programs.borrow_mut();
        if programs.len() < n {
            programs.resize_with(n, Default::default);
        }
        let asks = verify && layers.iter().any(|&l| self.index_shared(l, n).is_some());
        let slot = &mut programs[n - 1][usize::from(rest) + 2 * (usize::from(verify) + usize::from(asks))];
        if slot.is_none() {
            // SAFETY of the capture: everything queued lives in `p` or the
            // model, which outlive the graph.
            airun_cuda::Graph::begin_capture(&p.stream)?;
            let queued = self.pool_queue(p, layers, n, verify);
            let ended = airun_cuda::Graph::end_capture(&p.stream);
            queued?;
            *slot = Some(ended?);
        }
        then(slot.as_ref().expect("captured above"))
    }

    /// The pool's kernels for `layers` of a pass of `n` tokens.
    fn pool_queue(&self, p: &ExpertPool, layers: &[usize], n: usize, verify: bool) -> Result<()> {
        let cfg = &self.model.config;
        let moe = cfg.moe.as_ref().ok_or_else(|| CoreError::Other("an expert pool without a MoE config".into()))?;
        let (d, k, ff, s) = (cfg.n_embd, moe.n_experts_used, moe.expert_ff, &p.stream);
        let mbox = p.mbox_on(s.device())?;
        p.awake_from.record(s)?;
        p.awake.wait_for(&p.awake_from)?;
        pool::awake(p.passes.as_mut_ptr(), mbox, &p.awake)?;
        p.awake_until.record(&p.awake)?;
        for &l in layers {
            if let Some(share) = self.index_shared(l, n).filter(|_| verify) {
                self.index_answer(share, n, s)?;
            }
            let w = &self.model.layers[l];
            let (FfnWeights::Moe { gate_exps: g, up_exps: u, down_exps: dn, .. }, Some(pl)) = (&w.ffn, &w.pool) else {
                return Err(CoreError::Other(format!("layer {l} has no experts on the pool; this is a bug")));
            };
            if self.takes_few(0, l, n) {
                // q8 has the rows of the layer before until then.
                p.read_ahead(l, w, p.q8.as_ptr(), n)?;
                pool::take_few(p.seq_pool.as_mut_ptr(), mbox, pl.resident.as_ptr(), pl.table.each_ref().map(|t| t.as_ptr()),
                    p.few.work.as_mut_ptr(), p.q8.as_mut_ptr(), p.weights.as_mut_ptr(), n, k, d, s)?;
                moe_few::run_listed(&p.few, [g, u], p.q8.as_ptr(), &p.h, n, k, ff, d, None, s)?;
                hybrid::moe_down_send(dn.kernel_type(), p.few.work.as_mut_ptr(), p.h.as_ptr(), p.few.hq.as_mut_ptr(), mbox,
                    ff, d, n, k, dn.row_bytes, s)?;
                continue;
            }
            pool::take(p.seq_pool.as_mut_ptr(), mbox, pl.resident.as_ptr(), p.ids.as_mut_ptr(), p.weights.as_mut_ptr(),
                p.sidx.as_mut_ptr(), p.q8.as_mut_ptr(), n, k, d, s)?;
            let here = |t: &GpuTensor| hybrid::Staged { sidx: p.sidx.as_ptr(), stride: t.expert_stride, only: 1, first: false };
            hybrid::moe_gate_up_tab(g.kernel_type(), pl.table[0].as_ptr(), pl.table[1].as_ptr(), std::ptr::null(),
                p.ids.as_ptr(), p.h.as_mut_ptr(), d, ff, n, k, g.row_bytes, Some((here(g), std::ptr::null(),
                std::ptr::null())), p.q8.as_mut_ptr(), (g.global_scale, u.global_scale), std::ptr::null(), s)?;
            hybrid::moe_down_tab(dn.kernel_type(), pl.table[2].as_ptr(), p.h.as_ptr(), p.ids.as_ptr(),
                p.weights.as_ptr(), p.y.as_mut_ptr(), ff, d, n, k, dn.row_bytes, Some((here(dn), std::ptr::null())),
                p.q8.as_mut_ptr(), s)?;
            pool::put(p.y.as_mut_ptr(), n, d, p.seq_pool.as_ptr(), mbox, s)?;
        }
        pool::done(p.passes.as_mut_ptr(), s)?;
        Ok(s.wait_for(&p.awake_until)?)
    }

    /// Hands the pool a layer's rows, quantized in `rows`, and its routing.
    pub(super) fn pool_post(&self, p: &ExpertPool, st: &DeviceState, m: &MoeScratch, n: usize, k: usize, d: usize)
        -> Result<()> {
        let mbox = p.mbox_on(st.device)?;
        Ok(pool::post(m.ids.as_ptr(), m.weights.as_ptr(), m.q8.as_ptr(), n, k, d, p.seq_home.as_mut_ptr(), mbox,
            &st.stream)?)
    }

    /// Adds the pool's sums for the layer last posted to xb2.
    pub(super) fn pool_add(&self, p: &ExpertPool, st: &DeviceState, n: usize, d: usize) -> Result<()> {
        let mbox = p.mbox_on(st.device)?;
        Ok(pool::add(st.xb2.as_mut_ptr(), n, d, p.seq_home.as_ptr(), mbox, &st.stream)?)
    }

    /// Before a conversation's first pass: what an earlier one left behind when
    /// it failed halfway is not this one's error.
    pub(super) fn experts_forget(&self) -> Result<()> {
        for cx in self.states.iter().filter_map(|st| st.moe.as_ref()?.cpu.as_ref()) {
            let _ = (cx.take_error(), cx.take_prompt_error());
        }
        if self.pool.as_ref().is_some_and(|p| p.open.get()) {
            self.pool_settle()?;
        }
        Ok(())
    }

    /// Waits for both GPUs' parts of the passes started, and counts requests
    /// from zero again if they lost each other, which it returns.
    fn pool_settle(&self) -> Result<bool> {
        let Some(p) = &self.pool else { return Ok(false) };
        let home = &self.states[0];
        device::set_device(home.device)?;
        home.stream.synchronize()?;
        device::set_device(p.stream.device())?;
        p.stream.synchronize()?;
        if let Some(ple) = &p.ple {
            ple.settle()?;
        }
        let lost = p.gave_up();
        if lost {
            // SAFETY: aligned words of a live allocation; both GPUs are idle.
            let at = |word: usize| unsafe { p.word(word).read_volatile() };
            eprintln!("note: GPU {} and GPU {} lost each other waiting for {} (requests posted {}, their rows {}{})",
                home.device, p.stream.device(), pool::missing(at(pool::STOP)), at(pool::SEQ), at(pool::ROWED),
                p.ple.as_ref().map_or(String::new(), |s| s.numbers(&at)));
            p.seq_pool.fill_zero(&p.stream)?;
            // Nothing is queued on the pool while its answers are half summed.
            p.y.fill_zero(&p.stream)?;
            p.few.work.fill_zero(&p.stream)?;
            p.passes.fill_zero(&p.stream)?;
            p.stream.synchronize()?;
            device::set_device(home.device)?;
            p.seq_home.fill_zero(&home.stream)?;
            if let Some(few) = home.moe.as_ref().and_then(|m| m.few.as_ref()) {
                few.work.fill_zero(&home.stream)?;
            }
            if let Some(index) = &p.index {
                index.restart(&home.stream, &p.stream)?;
                p.stream.synchronize()?;
                device::set_device(home.device)?;
            }
            home.stream.synchronize()?;
            // All of it: requests carry their number elsewhere too, and the
            // count starts over.
            p.clear();
        }
        device::set_device(home.device)?;
        p.open.set(false);
        Ok(lost)
    }

    fn pool_lost(&self) -> CoreError {
        let (home, dev) = (self.states[0].device, self.pool.as_ref().map_or(0, |p| p.stream.device()));
        CoreError::Other(format!(
            "GPU {dev} did not hand GPU {home} its share of the experts in time, so this pass is lost; send the request \
             again, and if it keeps happening start with AIRUN_EXPERT_POOL=0, which gives each GPU whole layers"))
    }

    /// To be called once the results of a pass are on the host: an error when
    /// they lack experts which the CPU or the other GPU was to compute.
    pub(super) fn experts_ok(&self) -> Result<()> {
        let cpu = cpu_experts_ok(&self.states);
        self.pool_ok()?;
        cpu
    }

    fn pool_ok(&self) -> Result<()> {
        let Some(p) = self.pool.as_ref().filter(|p| p.open.get()) else { return Ok(()) };
        if !p.gave_up() {
            p.open.set(false);
            return Ok(());
        }
        self.pool_settle()?;
        Err(self.pool_lost())
    }
}

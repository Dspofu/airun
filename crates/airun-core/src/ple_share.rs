//! The n-gram block's two products on the pool's GPU (kernels/relay.cu).
//!
//! The layer that mixes the n-gram rows in ([`crate::config::PleConfig`])
//! multiplies them by two dense matrices first, whose results alone meet the
//! streams. On Flash-Next they are 66 MB of BF16, more than an L2 cache holds:
//! longer to read than all else of a decode layer. But their input is known
//! ahead of everything else, once a speculative verify's tokens are: the GPU
//! with the pool of experts (expert_pool.rs), which drafted those tokens and is
//! asked for little until the layers run, has the results in host memory when
//! the layer wants them.
//!
//! A verify's rows have a number, and so has the mark behind their results,
//! which the layer's GPU waits for. Both GPUs get their work before the rows
//! are read, since some come from the drive; the pool's before any other of the
//! verify, for it must not queue behind what waits for the layers: streams may
//! share a hardware queue. AIRUN_NO_PLE_SHARE=1 leaves the products to the
//! layer's GPU, as passes other than verifies do.

use super::expert_pool::ExpertPool;
use super::*;
use airun_cuda::{pool, relay};

/// Smaller matrices are read in less time than another GPU is asked in.
const LEAST: u64 = 16 << 20;

/// The most tokens of a verify it takes.
const TOKENS: usize = 8;

// Its part of the pool's mailbox: the number of the last verify's rows, that of
// the rows staged last, that of the results that are there, and these.
const NUMBER: usize = 0;
const READY: usize = 64;
const MARK: usize = 128;
const RESULTS: usize = 192;

pub(super) struct PleShare {
    area: usize,
    /// The block's matrices again, on the pool.
    key: GpuTensor,
    value: GpuTensor,
    norm_key: DeviceBuffer<f32>,
    rows: DeviceBuffer<f32>,
    /// The keys of every stream, then the values.
    out: DeviceBuffer<f32>,
    q8: QAct,
    /// Results sent, blocks of them done (relay::pack).
    seq: DeviceBuffer<u32>,
    stream: Stream,
    graphs: std::cell::RefCell<Vec<Option<airun_cuda::Graph>>>,
    /// Of the rows whose results the last verify waits for.
    number: std::cell::Cell<u32>,
    /// Whether the pass being queued takes them.
    on: std::cell::Cell<bool>,
}

fn off() -> bool {
    std::env::var("AIRUN_NO_PLE_SHARE").is_ok_and(|v| v.trim() != "0")
}

/// VRAM the pool's GPU gives to it.
pub fn ple_share_bytes(gguf: &airun_gguf::GgufFile, cfg: &Config) -> u64 {
    let Some(p) = cfg.ple.as_ref().filter(|p| p.layer > 0 && !off()) else { return 0 };
    let of = |what: &str| gguf.tensor(&format!("blk.{}.ple_{what}.weight", p.layer)).map_or(0, |t| t.nbytes);
    let (key, value) = (of("key"), of("value"));
    if key + value < LEAST { return 0 }
    crate::config::vram_alloc_bytes(key) + crate::config::vram_alloc_bytes(value) + (4 << 20)
}

impl PleShare {
    /// The block it computes for, and its streams.
    fn block(model: &Model) -> Option<(&crate::model::PleWeights, usize)> {
        let cfg = &model.config;
        let p = model.layers.get(cfg.ple.as_ref().filter(|p| p.layer > 0 && !off())?.layer)?.ple.as_ref()?;
        let here = |w: &GpuTensor| w.ram.is_none() && w.host_experts.is_none() && w.mapped.is_none() && w.n_experts <= 1;
        let bytes = (p.key.rows * p.key.row_bytes + p.value.rows * p.value.row_bytes) as u64;
        (here(&p.key) && here(&p.value) && bytes >= LEAST && cfg.n_embd % 32 == 0).then_some((p, cfg.hc.as_ref()?.count))
    }

    /// Bytes of the pool's mailbox for it.
    pub(super) fn area_bytes(model: &Model) -> usize {
        Self::block(model).map_or(0, |(_, streams)| RESULTS + relay::packed_bytes(TOKENS * (streams + 1), model.config.n_embd))
    }

    /// For the block on `home`'s GPU, computed on `other`'s; its part of the
    /// mailbox starts at `area`.
    pub(super) fn new(model: &Model, area: usize, home: &DeviceState, other: &Stream) -> Result<Option<Self>> {
        let Some((p, streams)) = Self::block(model) else { return Ok(None) };
        let (d, dev) = (model.config.n_embd, other.device());
        let again = |w: &GpuTensor| -> Result<GpuTensor> {
            device::set_device(home.device)?;
            let mut bytes = vec![0u8; w.data.len()];
            w.data.copy_to_host(&mut bytes, &home.stream)?;
            home.stream.synchronize()?;
            device::set_device(dev)?;
            Ok(GpuTensor { data: DeviceBuffer::from_slice(dev, &bytes, other)?, host_experts: None, mapped: None, ty: w.ty,
                k: w.k, rows: w.rows, row_bytes: w.row_bytes, expert_stride: w.expert_stride, n_experts: w.n_experts,
                device: dev, global_scale: w.global_scale, expert_scale: None, ram: None })
        };
        let (key, value) = (again(&p.key)?, again(&p.value)?);
        device::set_device(home.device)?;
        let norm = p.norm_key.to_vec(&home.stream)?;
        device::set_device(dev)?;
        let it = Self {
            area,
            key,
            value,
            norm_key: DeviceBuffer::from_slice(dev, &norm, other)?,
            rows: DeviceBuffer::new(dev, TOKENS * d)?,
            out: DeviceBuffer::new(dev, TOKENS * (streams + 1) * d)?,
            q8: QAct::of(DeviceBuffer::new(dev, TOKENS * d / 32 * 36)?),
            seq: DeviceBuffer::zeroed(dev, 2, other)?,
            stream: Stream::new(dev)?,
            graphs: Default::default(),
            number: std::cell::Cell::new(0),
            on: std::cell::Cell::new(false),
        };
        other.synchronize()?;
        Ok(Some(it))
    }

    /// Where the two GPUs and the host are, for the log.
    pub(super) fn numbers(&self, at: &dyn Fn(usize) -> u32) -> String {
        let [asked, ready, done] = [NUMBER, READY, MARK].map(|word| at(self.area + word));
        format!("; n-gram rows asked {asked}, read {ready}, multiplied {done}")
    }

    /// Nothing of it runs any more.
    pub(super) fn settle(&self) -> Result<()> {
        Ok(self.stream.synchronize()?)
    }
}

impl Runtime {
    fn ple_share(&self) -> Option<(&ExpertPool, &PleShare)> {
        let p = self.pool.as_ref()?;
        Some((p, p.ple.as_ref()?))
    }

    /// Whether the verify of `n` tokens about to be queued takes the products
    /// from the pool, which then waits for [`Self::ple_staged`] to say that the
    /// rows are there. [`Self::ple_queued`] ends it.
    pub(super) fn ple_expect(&self, n: usize) -> Result<bool> {
        let Some((p, s)) = self.ple_share() else { return Ok(false) };
        let room = self.states[0].hc.as_ref().and_then(|h| h.ple.as_ref())
            .is_some_and(|ps| ps.key.len() >= s.out.len() / TOKENS * n && ps.value.len() * 4 >= s.out.len() / TOKENS * n * 3);
        s.on.set(n <= TOKENS && room && self.mixed.is_none());
        if s.on.get() {
            s.number.set(s.number.get().wrapping_add(1));
            // SAFETY: an aligned word of the live mailbox, which only the host writes.
            unsafe { p.word(s.area + NUMBER).write_volatile(s.number.get()) };
            self.ple_start(n)?;
        }
        Ok(s.on.get())
    }

    /// The rows are staged, or never will be: nobody is to wait for them.
    pub(super) fn ple_staged(&self) {
        let Some((p, s)) = self.ple_share() else { return };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        // SAFETY: an aligned word of the live mailbox, which only the host writes.
        unsafe { p.word(s.area + READY).write_volatile(s.number.get()) };
    }

    pub(super) fn ple_queued(&self) {
        if let Some((_, s)) = self.ple_share() {
            s.on.set(false);
        }
    }

    /// Whether the pass being queued takes the products from the pool.
    pub(super) fn ple_shared(&self) -> bool {
        self.ple_share().is_some_and(|(_, s)| s.on.get())
    }

    /// Has the pool multiply the rows of `n` tokens, once they are staged.
    fn ple_start(&self, n: usize) -> Result<()> {
        let Some((p, s)) = self.ple_share() else { return Ok(()) };
        let ps = self.states[0].hc.as_ref().and_then(|h| h.ple.as_ref())
            .ok_or_else(|| CoreError::Other("the PLE layer's GPU has no PLE scratch".into()))?;
        let (home, dev) = (self.states[0].device, s.stream.device());
        device::set_device(dev)?;
        let mut graphs = s.graphs.borrow_mut();
        if graphs.len() < n {
            graphs.resize_with(n, || None);
        }
        let host = ps.emb_host.borrow().device_ptr(dev)?;
        let launched = if graphs_disabled() {
            self.ple_compute(p, s, host, n)
        } else {
            if graphs[n - 1].is_none() {
                // SAFETY of the capture: everything queued lives in `s` or in
                // the staging, which outlive the graph.
                airun_cuda::Graph::begin_capture(&s.stream)?;
                let queued = self.ple_compute(p, s, host, n);
                let ended = airun_cuda::Graph::end_capture(&s.stream);
                queued?;
                graphs[n - 1] = Some(ended?);
            }
            graphs[n - 1].as_ref().expect("captured above").launch(&s.stream).map_err(Into::into)
        };
        device::set_device(home)?;
        launched
    }

    /// On the pool.
    fn ple_compute(&self, p: &ExpertPool, s: &PleShare, host: *const std::ffi::c_void, n: usize) -> Result<()> {
        let (cfg, stream) = (&self.model.config, &s.stream);
        let d = cfg.n_embd;
        let streams = s.key.rows / d;
        let mbox = p.mbox_on(stream.device())?;
        let area = mbox.wrapping_byte_add(s.area);
        relay::fetch(s.rows.as_mut_ptr(), host, n * d * 4, s.seq.as_mut_ptr(), area.wrapping_byte_add(NUMBER),
            area.wrapping_byte_add(READY), mbox.wrapping_byte_add(pool::STOP), stream)?;
        s.q8.forget();
        matvec_at(&s.key, s.key.rows, &s.rows, s.out.as_mut_ptr(), n, &s.q8, stream)?;
        matvec_at(&s.value, s.value.rows, &s.rows, s.out.offset_ptr(n * streams * d), n, &s.q8, stream)?;
        hc::rmsnorm_grouped(s.out.as_mut_ptr(), s.out.as_ptr(), s.norm_key.as_ptr(), d, n * streams, streams, cfg.rms_eps, stream)?;
        Ok(relay::pack(area.wrapping_byte_add(RESULTS), s.out.as_ptr(), n * (streams + 1), d, s.seq.as_mut_ptr(),
            area.wrapping_byte_add(MARK), stream)?)
    }

    /// On the home: the normalized keys of `n` tokens, and their values behind
    /// them, into `ps.key`.
    pub(super) fn ple_take(&self, ps: &PleScratch, n: usize, stream: &Stream) -> Result<()> {
        let (p, s) = self.ple_share().ok_or_else(|| CoreError::Other("no pool computes the PLE block; this is a bug".into()))?;
        let d = self.model.config.n_embd;
        let rows = n * (s.key.rows / d + 1);
        let mbox = p.mbox_on(stream.device())?;
        let area = mbox.wrapping_byte_add(s.area);
        relay::take_numbered(ps.value.as_mut_ptr(), area.wrapping_byte_add(RESULTS), relay::packed_bytes(rows, d),
            area.wrapping_byte_add(NUMBER), area.wrapping_byte_add(MARK), mbox.wrapping_byte_add(pool::STOP), stream)?;
        Ok(relay::unpack(ps.key.as_mut_ptr(), ps.value.as_ptr(), rows, d, stream)?)
    }
}

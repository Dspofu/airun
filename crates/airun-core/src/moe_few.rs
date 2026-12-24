//! The MoE step of a pass of a few tokens (a decode step, a speculative
//! verify) whose experts live in VRAM, in RAM and maybe on a second GPU
//! (kernels/moe_few.cu).
//!
//! While the router's product runs, the rows it reads already leave for the
//! CPU and the pool (expert_pool.rs). Once the experts are known each of the
//! three computes its own, this GPU the shared expert too, in the same
//! kernels where they take its types; the answers of the other two come in
//! beside them, and all of it meets in the add to the residual.

use super::*;

/// The scratch of a GPU that computes its share of such a pass.
pub(super) struct MoeFew {
    /// The experts it computes, each with the tokens that take it.
    pub work: DeviceBuffer<u8>,
    /// Their SwiGLU outputs, quantized.
    pub hq: DeviceBuffer<u8>,
    /// On the GPU that runs the layers.
    home: Option<Home>,
}

/// What the GPU that runs the layers needs besides.
struct Home {
    /// The CPU's and the pool's sums.
    far: DeviceBuffer<f32>,
    /// The kernels of a shared expert that the routed ones' do not take along.
    shared: Stream,
    routed: airun_cuda::Event,
    answered: airun_cuda::Event,
    shared_done: airun_cuda::Event,
}

/// Rows still to be added to a feed-forward's output in xb2 (null: none).
pub(super) type More = [*const std::ffi::c_void; 3];

/// The most tokens a pass can have (MOE_FEW_TOKENS in moe_few.cuh).
pub(super) const TOKENS: usize = 8;

impl MoeFew {
    pub(super) fn new(s: &Stream, top_k: usize, ff: usize) -> Result<Self> {
        let device = s.device();
        Ok(Self {
            work: DeviceBuffer::zeroed(device, hybrid::moe_work_bytes().max(1), s)?,
            hq: DeviceBuffer::new(device, TOKENS * (top_k + 1) * ff.div_ceil(32) * Q8A_BYTES)?,
            home: None,
        })
    }

    /// The same for the GPU that runs the layers, of rows of `d` floats.
    pub(super) fn at_home(s: &Stream, top_k: usize, ff: usize, d: usize) -> Result<Self> {
        let (it, device) = (Self::new(s, top_k, ff)?, s.device());
        let home = Home {
            far: DeviceBuffer::new(device, 2 * TOKENS * d)?,
            shared: Stream::new(device)?,
            routed: airun_cuda::Event::new()?,
            answered: airun_cuda::Event::new()?,
            shared_done: airun_cuda::Event::new()?,
        };
        Ok(Self { home: Some(home), ..it })
    }
}

/// Bytes of 32 quantized activations (block_q8a in vecdotq.cuh).
const Q8A_BYTES: usize = 36;

/// AIRUN_NO_MOE_FEW=1 keeps these passes on the kernels per (token, expert)
/// pair, one launch after the other.
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_NO_MOE_FEW").as_deref() != Ok("1"))
}

impl Runtime {
    /// Whether layer `layer` of a pass of `n` tokens on shard `si` goes through
    /// [`Self::run_moe_few`]; its pool, if any, must go by the same answer.
    pub(super) fn takes_few(&self, si: usize, layer: usize, n: usize) -> bool {
        let cfg = &self.model.config;
        let (Some(moe), Some(m)) = (&cfg.moe, &self.states[si].moe) else { return false };
        // The MTP head's block is none of these layers.
        let Some(FfnWeights::Moe { gate_exps: g, up_exps: u, down_exps: d, .. }) =
            self.model.layers.get(layer).map(|l| &l.ffn) else { return false };
        enabled() && moe_overlap() && m.few.is_some()
            && m.cpu.as_ref().is_some_and(|cx| cx.keep == 0 && cx.serves(layer))
            && crate::moe_cpu::CpuExperts::takes(n, moe.n_experts_used)
            && [g, u, d].iter().all(|t| t.mapped.is_some())
            && g.kernel_type() == u.kernel_type() && g.expert_stride == u.expert_stride
            && hybrid::moe_few_takes(g.kernel_type(), d.kernel_type(), n, moe.n_experts_used, cfg.n_embd, moe.expert_ff)
    }

    /// The feed-forward of xb into xb2 and the rows it returns, which are to be
    /// added to those, for a pass [`Self::takes_few`] says yes to.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_moe_few(&self, si: usize, layer: usize, router: &GpuTensor, experts: [&GpuTensor; 3],
        shared: Option<&crate::model::SharedExpert>, n: usize, cfg: &Config) -> Result<More> {
        let bug = || CoreError::Other("a mixture-of-experts layer without its scratch; this is a bug".into());
        let st = &self.states[si];
        let (stream, side) = (&st.stream, &st.side);
        let moe = cfg.moe.as_ref().ok_or_else(bug)?;
        let m = st.moe.as_ref().ok_or_else(bug)?;
        let (few, cx) = (m.few.as_ref().ok_or_else(bug)?, m.cpu.as_ref().ok_or_else(bug)?);
        let home = few.home.as_ref().ok_or_else(bug)?;
        let (d, k, ff) = (cfg.n_embd, moe.n_experts_used, moe.expert_ff);
        let [gate, up, down] = experts;
        let mut tab = [std::ptr::null(); 3];
        for (at, t) in tab.iter_mut().zip(experts) {
            *at = t.mapped.as_ref().ok_or_else(bug)?.table.as_ptr();
        }
        let resident = gate.mapped.as_ref().ok_or_else(bug)?.resident.as_ptr();
        let (pool_seq, pool_mbox) = match self.pooled(si, layer) {
            Some((p, _)) => (p.seq_home.as_mut_ptr(), p.mbox_on(st.device)?),
            None => (std::ptr::null_mut(), std::ptr::null_mut()),
        };
        let local = st.layers.iter().position(|&l| l == layer);
        let post = hybrid::MoePost {
            ids: m.ids.as_ptr(),
            weights: m.weights.as_ptr(),
            resident,
            tab,
            moves: local.and_then(|i| m.moves.as_ref().map(|mv| mv.borrow().layer_ptr(i))).unwrap_or(std::ptr::null_mut()),
            counts: local.and_then(|i| m.counts.as_ref().map(|c| c.offset_ptr(i * moe.n_experts)))
                .unwrap_or(std::ptr::null_mut()),
            gse: gate.escale_ptr(),
            here: few.work.as_mut_ptr(),
            cpu_seq: cx.seq.as_mut_ptr(),
            cpu_mbox: cx.mbox_dev(),
            pool_seq,
            pool_mbox,
            layer: layer as i32,
            n_tokens: n as i32,
            top_k: k as i32,
            pad: 0,
        };

        // Beside the router: the rows leave ...
        st.fork.record(stream)?;
        side.wait_for(&st.fork)?;
        let along = shared.and_then(|s| taken_along(s, m, n, k, ff, d));
        // The mix's own blocks of them, if nothing before the next mix writes
        // others over those.
        let kept = st.q8act.mixed.get() && !takes_q8(router, n)
            && shared.is_none_or(|s| along.is_some() || shared_fused(st, s, n));
        let rows = if kept { st.q8act.buf.as_mut_ptr() } else { m.q8.as_mut_ptr() };
        if !kept {
            hybrid::moe_quantize_rows(st.xb.as_ptr(), rows, n, d, side)?;
        }
        hybrid::moe_ahead(&post, st.xb.as_ptr(), rows, d, side)?;
        matvec(router, &st.xb, &m.logits, n, &st.q8act, stream)?;
        // The ids and the requests. The scales of up and down ride on the
        // routing weights (see run_moe), which takes kernels of their own.
        let scaled = down.global_scale != 1.0 || up.expert_scale.is_some() || down.expert_scale.is_some();
        let fused = !scaled && moe.n_experts <= hybrid::MOE_ROUTE_EXPERTS;
        if !fused {
            hybrid::moe_router(m.logits.as_ptr(), m.ids.as_mut_ptr(), m.weights.as_mut_ptr(), n, moe.n_experts, k,
                moe.norm_topk, stream)?;
            if down.global_scale != 1.0 {
                ops::scale(m.weights.as_mut_ptr(), down.global_scale, n * k, stream)?;
            }
            if up.expert_scale.is_some() || down.expert_scale.is_some() {
                hybrid::moe_expert_scale(m.weights.as_mut_ptr(), m.ids.as_ptr(), up.escale_ptr(), down.escale_ptr(),
                    n * k, stream)?;
            }
        }
        hybrid::moe_route_few(&post, if fused { m.logits.as_ptr() } else { std::ptr::null() }, moe.n_experts,
            moe.norm_topk, stream)?;
        home.routed.record(stream)?;

        // A shared expert of its own starts with the routed ones, not beside
        // the choice, which everyone waits for: the product took all of the
        // memory's bandwidth from it (~9 us more). At the end of the layer it
        // waited for the routed experts to leave it the GPU: ~12 us more.
        let out = match (shared.filter(|_| along.is_none()), m.shared_out.as_ref()) {
            (Some(s), Some(out)) => {
                home.shared.wait_for(&home.routed)?;
                run_shared(st, m, s, out, n, d, &home.shared)?;
                home.shared_done.record(&home.shared)?;
                Some(out)
            }
            (Some(_), None) => return Err(bug()),
            (None, _) => None,
        };

        // The answers as they come, beside this GPU's part.
        side.wait_for(&home.routed)?;
        hybrid::moe_answers(&hybrid::MoeAsk {
            post,
            far: home.far.as_mut_ptr(),
            xq: rows,
            row_bytes: gate.row_bytes as u64,
            down_bytes: down.row_bytes as u64,
            scales: [gate.global_scale, up.global_scale],
            n_embd: d as i32,
            ff: ff as i32,
            gate: gate.kernel_type().0,
            down: down.kernel_type().0,
        }, side)?;
        home.answered.record(side)?;
        run_listed(few, [gate, up], rows, &m.h, n, k, ff, d, along.as_ref().map(|e| (e, st.xb.as_ptr())), stream)?;
        // This GPU waits for the others in two layers of three.
        let next = l2_ahead::meanwhile(st.l2_room, &self.spans_after(si, layer, n), 1 + i32::from(!pool_seq.is_null()));
        hybrid::moe_down_few(down.kernel_type(), few.work.as_ptr(), m.h.as_ptr(), few.hq.as_mut_ptr(),
            st.xb2.as_mut_ptr(), ff, d, n, k, down.row_bytes, true, along.as_ref(), next.as_ref(), stream)?;
        stream.wait_for(&home.answered)?;
        if out.is_some() {
            stream.wait_for(&home.shared_done)?;
        }
        Ok([home.far.as_ptr(), if pool_seq.is_null() { std::ptr::null() } else { home.far.offset_ptr(n * d) as *const _ },
            out.map_or(std::ptr::null(), |o| o.as_ptr())])
    }
}

/// The gate and up products of the experts in `few.work` with the quantized
/// `rows`, and their SwiGLU, into `h`; the down product comes after. `shared`:
/// as hybrid::moe_gate_up_few has it.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_listed(few: &MoeFew, [gate, up]: [&GpuTensor; 2], rows: *const std::ffi::c_void, h: &DeviceBuffer<f32>,
    n: usize, k: usize, ff: usize, d: usize, shared: Option<(&hybrid::MoeShared, *const std::ffi::c_void)>, s: &Stream)
    -> Result<()> {
    Ok(hybrid::moe_gate_up_few(gate.kernel_type(), few.work.as_mut_ptr(), rows, h.as_mut_ptr(), d, ff, n, k,
        gate.row_bytes, (gate.global_scale, up.global_scale), gate.escale_ptr(), shared, s)?)
}

/// The shared expert `s` for the routed experts' kernels to take along, if they
/// can: its seven launches on a stream of their own ended after theirs in a
/// third of Flash-Next's layers, ~14 us each time.
fn taken_along(s: &crate::model::SharedExpert, m: &MoeScratch, n: usize, k: usize, ff: usize, d: usize)
    -> Option<hybrid::MoeShared> {
    let (g, u, w, r) = (&s.gate, &s.up, &s.down, &s.router);
    let shapes = [(g, d, ff), (u, d, ff), (w, ff, d), (r, d, 1)];
    let takes = shapes.iter().all(|&(t, k, rows)| t.k == k && t.rows == rows && !on_cpu(t) && t.global_scale == 1.0
            && t.n_experts <= 1)
        && m.h.len() >= n * (k + 1) * ff
        && hybrid::moe_shared_takes(g.kernel_type(), u.kernel_type(), w.kernel_type(), r.kernel_type());
    takes.then(|| hybrid::MoeShared {
        at: [g, u, w].map(|t| t.ptr()),
        row_bytes: [g, u, w].map(|t| t.row_bytes as u64),
        router: r.ptr(),
        ty: [g, u, w].map(|t| t.kernel_type().0),
        router_bf16: i32::from(r.kernel_type().0 != 0),
    })
}

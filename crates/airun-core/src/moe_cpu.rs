//! A decode step's MoE experts that live in host memory, multiplied on the
//! CPU instead of copied to the GPU.
//!
//! With experts mapped in RAM, each decode layer copied the routed experts it
//! did not hold into VRAM before computing them. On Qwen4 Flash-Next on an
//! RTX 3060 (12 GB for a 78 GB model) half of the ten routed experts miss,
//! ~11 MB a layer: ~475 us at the 23 GB/s PCIe 4.0 x16 gives, 48 times a
//! token. The CPU reads the same bytes from DDR5 faster than that, and only
//! the activations cross PCIe.
//!
//! The GPU and this thread talk through a mailbox in mapped pinned memory, so
//! the decode stays one CUDA graph: after the router, `moe_cpu_post` writes the
//! input row, the listed experts' addresses (as the GPU's tables give them)
//! and their routing weights, then a sequence number. The leader thread here
//! spins on that number, multiplies (cpu::moe_experts, on the CPU pool) and
//! writes the weighted sum, then echoes the number. Meanwhile the GPU computes
//! the resident experts; `moe_cpu_wait` then spins until the echo and adds
//! the sum in. After 50 ms without an answer (the pool's threads descheduled
//! by other programs) it hands the request's experts back to the GPU, which
//! reads them from RAM in a pass after the wait, and the layers that follow
//! skip the CPU until it has caught up; the runtime reports how often.
//!
//! A prompt batch (grouped kernels) goes through the same mailbox number and
//! echo with its own area (`PromptLayout`): the GPU decides per host-side
//! expert of the batch whether the CPU or the link takes it
//! (moe_cpu_plan_kernel in moe.cu), weighing the CPU's measured cost (the
//! leader calibrates it at start and corrects it with every prompt request's
//! time, kept in the mailbox) against the expert's bytes at the GPU's
//! measured host-to-device bandwidth. It posts only the rows of the tokens
//! the CPU's experts need; the wait scales with the expected CPU time.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use airun_cuda::{DeviceBuffer, PinnedBuffer};
use airun_gguf::GgmlType;

use crate::error::{CoreError, Result};

// Mailbox layout, in bytes; mirrored by the MBOX_* defines in moe.cu. A
// request is one pass of up to TOKENS tokens: their rows, the experts the CPU
// takes (each listed once) and, per routed slot (token * top_k + j), which of
// them it is (-1: not the CPU's) and its weight.
const SEQ: usize = 0;
const LAYER: usize = 4;
const N: usize = 8;
/// Set by the leader: a request it could not serve; 0 while all is well.
const ERR: usize = 12;
/// Counted by the GPU: requests (layers) it computed itself, the CPU late.
const LATE: usize = 16;
const T: usize = 20;
const K: usize = 24;
/// 0: a pass of few tokens, in this layout; 1: a prompt batch, in the prompt
/// area (`Prompt`).
const MODE: usize = 28;
/// Set by the leader: the measured CPU time of a (token, expert) pair and
/// of an expert of a request, in ns, which the GPU's prompt plan weighs.
const PAIR_NS: usize = 32;
const EXPERT_NS: usize = 36;
/// A prompt request's pairs, and the host-side experts its batch routed to
/// (the CPU's or not) and their pairs.
const NP: usize = 40;
const HOST: usize = 44;
const HOSTP: usize = 48;
/// ERR and LATE for prompt requests.
const PERR: usize = 52;
const PLATE: usize = 56;
const ADDR: usize = 64;
const PE: usize = 3136;
const PW: usize = 3648;
/// The gate's scale of each listed expert (ModelOpt exports), else 1.
const GS: usize = 4160;
const DONE: usize = 4672;
const X: usize = 4736;
/// Experts one request can list, routed slots (tokens * top_k) and tokens it
/// can have.
pub const EXPERTS: usize = 128;
pub const SLOTS: usize = airun_cuda::hybrid::MOE_CPU_SLOTS;
pub const TOKENS: usize = airun_cuda::hybrid::MOE_CPU_TOKENS;
const _: () = assert!(PE == ADDR + 24 * EXPERTS && PW == PE + 4 * SLOTS && GS == PW + 4 * SLOTS
    && DONE == GS + 4 * EXPERTS && X == DONE + 64 && PLATE + 4 <= ADDR);

/// Prompt batches the CPU can take a share of: at most this many tokens
/// (PF_MAX_TOKENS in moe.cu).
const PROMPT_MAX_TOKENS: usize = 8192;

/// The CPU kernel's scratch a prompt request may need, which bounds its
/// pairs (and so its posted rows): the plan stops giving the CPU experts at
/// that many pairs. Without a bound the scratch followed the batch (~0.8 GiB
/// at 8192 tokens), kept for good by the leader thread.
const PROMPT_SCRATCH: usize = 32 << 20;

/// Bytes of the CPU kernel's scratch (cpu::moe_experts_scaled) per (token,
/// expert) pair at width `k` and expert width `ff`, its rows counted as
/// pairs (a request never has more rows than pairs).
fn scratch_per_pair(k: usize, ff: usize) -> usize {
    // pq, pd/pds, part; h, hq, hd/hs; q, d/ds.
    k + k / 4 + 4 * k + 4 * ff + ff + ff / 4 + k + k / 4
}

/// Pairs (and rows) one prompt request can hold: what PROMPT_SCRATCH
/// takes, at least 16 tokens' worth and at most the whole batch's.
fn prompt_cap_pairs(k: usize, ff: usize, top_k: usize, cap_tokens: usize) -> usize {
    (PROMPT_SCRATCH / scratch_per_pair(k, ff).max(1)).clamp(16 * top_k, (cap_tokens * top_k).max(16 * top_k))
}

/// RAM one GPU's prompt requests take besides the experts, for the planner:
/// the pinned prompt area and the leader's scratch. 0 when prompts stay on
/// the link (AIRUN_MOE_CPU=0, AIRUN_NO_MOE_CPU_PROMPT=1, or batches too
/// small for the grouped kernels).
pub fn prompt_host_bytes(n_embd: usize, ff: usize, n_experts: usize, top_k: usize, max_batch: usize) -> u64 {
    if !enabled() || !prompt_enabled() || max_batch < 16 || top_k == 0 {
        return 0;
    }
    let cap_tokens = max_batch.min(PROMPT_MAX_TOKENS);
    let pairs = prompt_cap_pairs(n_embd, ff, top_k, cap_tokens);
    let lay = PromptLayout::new(n_experts, pairs.min(cap_tokens), pairs, n_embd);
    (lay.bytes + pairs * scratch_per_pair(n_embd, ff)) as u64
}

/// Without prompt requests, the CPU cost factor goes most of the way back
/// to the calibration's in this long (see `leader`).
const FACTOR_DECAY_US: u64 = 8_000_000;

/// How long the leader keeps spinning after its last request before it
/// parks; a decode step's layers are well under a millisecond apart.
const HOT_US: u64 = 50_000;

/// Where one expert tensor's host-side experts are: their allocation's host
/// address, the address the GPU's table uses for the same bytes, its length,
/// and the tensor's type and expert size.
#[derive(Clone, Copy, Debug)]
pub struct TensorRef {
    pub ty: GgmlType,
    pub host: usize,
    pub dev: u64,
    pub len: usize,
    pub stride: usize,
}

impl TensorRef {
    /// The expert at table address `addr`, if it lies in this allocation.
    fn expert(&self, addr: u64) -> Option<&'static [u8]> {
        let off = addr.checked_sub(self.dev)? as usize;
        if off.checked_add(self.stride)? > self.len {
            return None;
        }
        // SAFETY: the range lies inside the pinned allocation, which outlives
        // the leader thread (the model owns it and drops the runtime first).
        Some(unsafe { std::slice::from_raw_parts((self.host + off) as *const u8, self.stride) })
    }
}

/// A MoE layer's three expert tensors.
#[derive(Clone, Copy, Debug)]
pub struct LayerRef {
    pub gate: TensorRef,
    pub up: TensorRef,
    pub down: TensorRef,
    /// The scales that go in before the SwiGLU, as the GPU's expert kernels
    /// apply them: the gate's and up's global ones (NVFP4 `.scale`
    /// sidecars) and whether the gate has one per expert (posted with each
    /// request). Up's and down's per-expert scales and down's global one are
    /// on the routing weights already. None: all 1.
    pub scales: Option<(f32, f32, bool)>,
}

/// Where a prompt request's arrays sit in the prompt area, in bytes, and
/// its capacities (see `MoeCpuPf` in moe.cu).
#[derive(Clone, Copy, Debug)]
struct PromptLayout {
    addr: usize,
    gs: usize,
    pe: usize,
    pr: usize,
    pw: usize,
    x: usize,
    y: usize,
    bytes: usize,
    n_experts: usize,
    /// Posted rows (never more than pairs).
    cap_rows: usize,
    cap_pairs: usize,
}

impl PromptLayout {
    fn new(n_experts: usize, cap_rows: usize, cap_pairs: usize, n_embd: usize) -> Self {
        let up = |v: usize| v.div_ceil(64) * 64;
        let addr = 0;
        let gs = up(addr + 24 * n_experts);
        let pe = up(gs + 4 * n_experts);
        let pr = up(pe + 4 * cap_pairs);
        let pw = up(pr + 4 * cap_pairs);
        let x = up(pw + 4 * cap_pairs);
        let y = up(x + 4 * cap_rows * n_embd);
        let bytes = up(y + 4 * cap_rows * n_embd);
        Self { addr, gs, pe, pr, pw, x, y, bytes, n_experts, cap_rows, cap_pairs }
    }
}

struct Shared {
    mbox: usize,
    /// The prompt area's host address and layout, when prompt batches post.
    prompt: Option<(usize, PromptLayout)>,
    /// Per model layer (indexed by the layer number the GPU posts).
    layers: Vec<Option<LayerRef>>,
    n_embd: usize,
    ff: usize,
    quit: AtomicBool,
    /// Microseconds since `t0` until which the leader spins.
    hot_until: AtomicU64,
    t0: std::time::Instant,
    park: Mutex<()>,
    wake: Condvar,
}

impl Shared {
    fn now_us(&self) -> u64 {
        self.t0.elapsed().as_micros() as u64
    }

    fn word(&self, at: usize) -> &AtomicU32 {
        // SAFETY: `at` is one of the u32 fields of the mailbox, 4-byte aligned
        // inside the pinned allocation that outlives this thread.
        unsafe { &*((self.mbox + at) as *const AtomicU32) }
    }

    fn read<T: Copy>(&self, at: usize) -> T {
        // SAFETY: as `word`; the GPU wrote the field before the sequence
        // number this thread acquired.
        unsafe { std::ptr::read_volatile((self.mbox + at) as *const T) }
    }

    /// Element `i` of the prompt area's array at byte offset `at`.
    fn pf_read<T: Copy>(&self, at: usize, i: usize) -> T {
        let (base, _) = self.prompt.expect("only prompt requests read the prompt area");
        // SAFETY: the callers bound i by the array's capacity; the GPU wrote
        // it before the sequence number this thread acquired.
        unsafe { std::ptr::read_volatile((base + at + i * std::mem::size_of::<T>()) as *const T) }
    }

    /// Serves a posted prompt request into the prompt area's result rows:
    /// (rows, pairs, experts), or None when it names a layer or an expert
    /// this side does not know.
    fn serve_prompt(&self) -> Option<(usize, usize, usize)> {
        let (base, lay) = self.prompt?;
        let layer = self.read::<i32>(LAYER);
        let n = (self.read::<i32>(N).max(0) as usize).min(lay.n_experts);
        let rows = (self.read::<i32>(T).max(0) as usize).min(lay.cap_rows);
        let np = (self.read::<i32>(NP).max(0) as usize).min(lay.cap_pairs);
        let lr = usize::try_from(layer).ok().and_then(|l| self.layers.get(l)).and_then(|l| l.as_ref())?;
        let mut set = Vec::with_capacity(n);
        for j in 0..n {
            let a = |t: usize| self.pf_read::<u64>(lay.addr, 3 * j + t);
            set.push((lr.gate.expert(a(0))?, lr.up.expert(a(1))?, lr.down.expert(a(2))?));
        }
        let scales = lr.scales.map(|(sg, su, per_expert)| {
            let gm: Vec<f32> = (0..n).map(|j| if per_expert { sg * self.pf_read::<f32>(lay.gs, j) } else { sg })
                .collect();
            (gm, su)
        });
        let mut pairs = Vec::with_capacity(np);
        for i in 0..np {
            let (e, r) = (self.pf_read::<i32>(lay.pe, i), self.pf_read::<i32>(lay.pr, i));
            if e < 0 || e as usize >= n || r < 0 || r as usize >= rows {
                return None;
            }
            pairs.push((e as usize, r as usize, self.pf_read::<f32>(lay.pw, i)));
        }
        let len = rows * self.n_embd;
        // SAFETY: both row blocks lie inside the prompt area; the GPU wrote
        // the input rows before the sequence number this thread acquired and
        // reads the result rows only after the echo.
        let (x, y) = unsafe {
            (std::slice::from_raw_parts((base + lay.x) as *const f32, len),
             std::slice::from_raw_parts_mut((base + lay.y) as *mut f32, len))
        };
        crate::cpu::moe_experts_scaled(lr.gate.ty, lr.down.ty, &set, &pairs, x, rows, self.n_embd, self.ff,
            scales.as_ref().map(|(gm, su)| (gm.as_slice(), *su)), y).ok()?;
        Some((rows, np, n))
    }

    fn set_cost(&self, pair_ns: f32, expert_ns: f32) {
        self.word(EXPERT_NS).store(expert_ns.to_bits(), Ordering::Relaxed);
        self.word(PAIR_NS).store(pair_ns.to_bits(), Ordering::Relaxed);
    }

    /// The CPU's time per (token, expert) pair and per expert, in ns, from
    /// a short run on a served layer's host-side experts: as many experts as
    /// it has up to 48 (past the CPU caches), one token each and then 16. The
    /// requests then correct it (see `leader`).
    fn calibrate(&self) -> Option<(f32, f32)> {
        let lr = self.layers.iter().flatten().next()?;
        let count = |t: &TensorRef| t.len / t.stride.max(1);
        let m = count(&lr.gate).min(count(&lr.up)).min(count(&lr.down)).min(48);
        if m < 8 {
            return None;
        }
        let at = |t: &TensorRef, j: usize| t.expert(t.dev + (j * t.stride) as u64);
        let mut set = Vec::with_capacity(m);
        for j in 0..m {
            set.push((at(&lr.gate, j)?, at(&lr.up, j)?, at(&lr.down, j)?));
        }
        const TOK: usize = 16;
        let x: Vec<f32> = (0..TOK * self.n_embd).map(|i| ((i * 7919 % 1013) as f32 / 1013.0 - 0.5) * 0.1).collect();
        let mut y = vec![0f32; TOK * self.n_embd];
        let mut time = |tok: usize| -> Option<f64> {
            let pairs: Vec<(usize, usize, f32)> = (0..m).flat_map(|j| (0..tok).map(move |t| (j, t, 1.0))).collect();
            let mut best = f64::MAX;
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                crate::cpu::moe_experts_scaled(lr.gate.ty, lr.down.ty, &set, &pairs, &x, tok, self.n_embd, self.ff,
                    None, &mut y).ok()?;
                best = best.min(t0.elapsed().as_nanos() as f64);
            }
            Some(best)
        };
        let one = time(1)?;
        let many = time(TOK)?;
        let pair = ((many - one) / (m * (TOK - 1)) as f64).max(1.0);
        let expert = ((one - m as f64 * pair) / m as f64).max(0.0);
        Some((pair as f32, expert as f32))
    }

    /// Serves the posted request into `y` (its tokens' rows): the number of
    /// tokens, or None when it names a layer or an expert this side does not
    /// know.
    fn serve(&self, y: &mut [f32], x: &mut Vec<f32>) -> Option<usize> {
        let layer = self.read::<i32>(LAYER);
        let n = (self.read::<i32>(N).max(0) as usize).min(EXPERTS);
        let tokens = (self.read::<i32>(T).max(0) as usize).min(TOKENS);
        let top_k = self.read::<i32>(K).max(1) as usize;
        let lr = usize::try_from(layer).ok().and_then(|l| self.layers.get(l)).and_then(|l| l.as_ref())?;
        let mut set = Vec::with_capacity(n);
        for j in 0..n {
            let a = |t: usize| self.read::<u64>(ADDR + 8 * (3 * j + t));
            set.push((lr.gate.expert(a(0))?, lr.up.expert(a(1))?, lr.down.expert(a(2))?));
        }
        // Each listed expert's gate multiplier, and up's.
        let scales = lr.scales.map(|(sg, su, per_expert)| {
            let gm: Vec<f32> = (0..n).map(|j| if per_expert { sg * self.read::<f32>(GS + 4 * j) } else { sg }).collect();
            (gm, su)
        });
        let mut pairs = Vec::with_capacity(n);
        for s in 0..(tokens * top_k).min(SLOTS) {
            let e = self.read::<i32>(PE + 4 * s);
            if e >= 0 {
                pairs.push((e as usize, s / top_k, self.read::<f32>(PW + 4 * s)));
            }
        }
        let len = tokens * self.n_embd;
        x.clear();
        x.resize(len, 0.0);
        // SAFETY: the rows lie inside the mailbox; the GPU wrote them before
        // the sequence number this thread acquired.
        unsafe { std::ptr::copy_nonoverlapping((self.mbox + X) as *const f32, x.as_mut_ptr(), len) };
        crate::cpu::moe_experts_scaled(lr.gate.ty, lr.down.ty, &set, &pairs, x, tokens, self.n_embd, self.ff,
            scales.as_ref().map(|(gm, su)| (gm.as_slice(), *su)), &mut y[..len]).ok()?;
        Some(tokens)
    }
}

fn leader(sh: Arc<Shared>) {
    let mut y = vec![0f32; TOKENS * sh.n_embd];
    let mut x = Vec::with_capacity(TOKENS * sh.n_embd);
    // AIRUN_MOE_CPU_STATS=1: every 480 requests, the mean time serving one,
    // the tokens it had and the experts it listed; every 96 prompt requests,
    // what they took of their batches' host-side experts.
    let stats = std::env::var("AIRUN_MOE_CPU_STATS").is_ok_and(|v| v.trim() == "1");
    // The prompt plan's costs: measured here first, then each prompt
    // request's time against what they predicted moves them (a running
    // factor), so other load on the CPU or a request mix unlike the
    // calibration's shows up in the next plans.
    let base = if sh.prompt.is_some() { sh.calibrate() } else { None };
    let mut factor = 1.0f32;
    // When the factor last moved: away from requests it drifts back to the
    // calibration (FACTOR_DECAY_US), so a high one that left the CPU too
    // little to measure is tried again.
    let mut moved_us = sh.now_us();
    if let Some((pair, expert)) = base {
        sh.set_cost(pair, expert);
        if stats {
            eprintln!("moe cpu: {:.1} us a (token, expert) pair, {:.1} us an expert (calibration)",
                pair / 1e3, expert / 1e3);
        }
    }
    let mut last = sh.word(DONE).load(Ordering::Acquire);
    let (mut served, mut busy_us, mut experts, mut tokens) = (0u64, 0u64, 0u64, 0u64);
    // Prompt requests: count, time, rows, pairs, experts, host experts and pairs offered.
    let mut pst = [0u64; 7];
    loop {
        if sh.quit.load(Ordering::Relaxed) {
            return;
        }
        let s = sh.word(SEQ).load(Ordering::Acquire);
        if s != last {
            let t = sh.now_us();
            if sh.read::<i32>(MODE) == 1 {
                let done = sh.serve_prompt();
                if done.is_none() {
                    sh.word(PERR).store(s.max(1), Ordering::Relaxed);
                    if let Some((b, lay)) = sh.prompt {
                        let rows = (sh.read::<i32>(T).max(0) as usize).min(lay.cap_rows);
                        // SAFETY: the result rows lie inside the prompt area.
                        unsafe { std::slice::from_raw_parts_mut((b + lay.y) as *mut f32, rows * sh.n_embd) }.fill(0.0);
                    }
                }
                sh.word(DONE).store(s, Ordering::Release);
                last = s;
                let now = sh.now_us();
                sh.hot_until.store(now + HOT_US, Ordering::Relaxed);
                crate::cpu::keep_hot(HOT_US);
                if let (Some((rows, np, n)), Some((pair, expert))) = (done, base) {
                    let took = (now - t) as f32 * 1e3;
                    let predicted = factor * (n as f32 * expert + np as f32 * pair);
                    // Every request corrects it, a small one by less (its
                    // time is mostly fixed costs).
                    if np > 0 && predicted > 0.0 {
                        let w = 0.25 * (np as f32 / 64.0).min(1.0);
                        factor = ((1.0 - w) * factor + w * factor * took / predicted).clamp(0.05, 50.0);
                        sh.set_cost(factor * pair, factor * expert);
                        moved_us = now;
                    }
                    if stats {
                        for (a, v) in pst.iter_mut().zip([1, now - t, rows as u64, np as u64, n as u64,
                            sh.read::<i32>(HOST).max(0) as u64, sh.read::<i32>(HOSTP).max(0) as u64]) {
                            *a += v;
                        }
                        if pst[0] % 96 == 0 {
                            let c = pst[0] as f64;
                            eprintln!("moe cpu prompt: {:.1} ms a request, {:.0} rows, {:.0} of {:.0} host-side experts \
                                       and {:.0} of {:.0} pairs each; {:.1} us a pair, {:.1} an expert (last 96)",
                                pst[1] as f64 / c / 1e3, pst[2] as f64 / c, pst[4] as f64 / c, pst[5] as f64 / c,
                                pst[3] as f64 / c, pst[6] as f64 / c, factor * pair / 1e3, factor * expert / 1e3);
                            pst = [0; 7];
                        }
                    }
                }
                continue;
            }
            if stats {
                experts += sh.read::<i32>(N).max(0) as u64;
                tokens += sh.read::<i32>(T).max(0) as u64;
            }
            let rows = sh.serve(&mut y, &mut x).unwrap_or_else(|| {
                sh.word(ERR).store(s.max(1), Ordering::Relaxed);
                let rows = (sh.read::<i32>(T).max(0) as usize).min(TOKENS);
                y[..rows * sh.n_embd].fill(0.0);
                rows
            });
            // SAFETY: the result rows lie inside the mailbox; the GPU reads
            // them only after the echo below.
            unsafe {
                std::ptr::copy_nonoverlapping(y.as_ptr(), (sh.mbox + X + 4 * TOKENS * sh.n_embd) as *mut f32,
                    rows * sh.n_embd);
            }
            sh.word(DONE).store(s, Ordering::Release);
            last = s;
            let now = sh.now_us();
            sh.hot_until.store(now + HOT_US, Ordering::Relaxed);
            crate::cpu::keep_hot(HOT_US);
            if stats {
                served += 1;
                busy_us += now - t;
                if served % 480 == 0 {
                    eprintln!("moe cpu: {:.0} us a request, {:.2} tokens and {:.2} experts each (last 480)",
                        busy_us as f64 / 480.0, tokens as f64 / 480.0, experts as f64 / 480.0);
                    (busy_us, experts, tokens) = (0, 0, 0);
                }
            }
            continue;
        }
        if let Some((pair, expert)) = base {
            let now = sh.now_us();
            if factor != 1.0 && now > moved_us + FACTOR_DECAY_US / 8 {
                // An eighth of the way back to 1 each FACTOR_DECAY_US / 8.
                factor = 1.0 + (factor - 1.0) * 0.875;
                if (factor - 1.0).abs() < 0.01 {
                    factor = 1.0;
                }
                sh.set_cost(factor * pair, factor * expert);
                moved_us = now;
            }
        }
        if sh.now_us() < sh.hot_until.load(Ordering::Relaxed) {
            std::hint::spin_loop();
            continue;
        }
        // Parked until the runtime kicks it before a decode step; the timeout
        // bounds what a missed kick costs.
        let g = sh.park.lock().unwrap();
        if sh.now_us() >= sh.hot_until.load(Ordering::Relaxed) {
            let _ = sh.wake.wait_timeout(g, std::time::Duration::from_millis(2)).unwrap();
        }
    }
}

/// A prompt batch's share of host-side experts for the CPU: the prompt area
/// in mapped host memory (`PromptLayout`) and the plan's device scratch.
struct Prompt {
    _area: PinnedBuffer<u8>,
    /// The largest batch it takes.
    cap_tokens: usize,
    area_dev: usize,
    lay: PromptLayout,
    /// This pass's residency map and the fallback pass's (u8 per expert each).
    maps: DeviceBuffer<u8>,
    /// Token -> posted row (cap_tokens), then posted row -> token (cap_rows).
    rows: DeviceBuffer<i32>,
    link_ns_per_byte: f32,
}

/// One GPU's mailbox and the thread that serves it.
pub struct CpuExperts {
    /// Kept alive for the GPU kernels and the leader, which use its addresses.
    _mbox: PinnedBuffer<u8>,
    /// The mailbox's device address (an integer, so the runtime stays Send).
    mbox_dev: usize,
    /// The request counter the GPU kernels keep, and whether the current
    /// layer skipped the CPU and how many more will after a timeout, then the
    /// prompt requests' state (six u32 on the device; see moe.cu).
    pub seq: DeviceBuffer<u32>,
    /// How many of a request's host-side experts the GPU keeps and copies
    /// (one i32 on the device, set by moe_cpu_post).
    pub n_copy: DeviceBuffer<i32>,
    /// The share of them the GPU keeps, in 256ths (AIRUN_MOE_GPU_SHARE).
    pub keep: u32,
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
    serves: Vec<bool>,
    prompt: Option<Prompt>,
}

/// What a prompt batch's CPU share needs to know of the GPU and the model:
/// the experts per layer and per token, the largest batch and the GPU's
/// measured host-to-device bandwidth. No bandwidth (not measured): prompt
/// batches stay on the link.
pub struct PromptShape {
    pub n_experts: usize,
    pub top_k: usize,
    pub max_batch: usize,
    pub h2d_gbps: Option<f64>,
}

impl CpuExperts {
    /// A mailbox on `device` for the layers in `layers` (`None` where the
    /// layer is not served). `n_embd` and `ff` are the experts' shape.
    pub fn new(device: i32, layers: Vec<Option<LayerRef>>, n_embd: usize, ff: usize, shape: &PromptShape,
               stream: &airun_cuda::stream::Stream) -> Result<Self> {
        let bytes = X + 2 * TOKENS * 4 * n_embd;
        let mut mbox = PinnedBuffer::<u8>::new(bytes)?;
        mbox.as_mut_slice().fill(0);
        let mbox_dev = mbox.device_ptr(device)? as usize;
        let seq = DeviceBuffer::<u32>::zeroed(device, 6, stream)?;
        let n_copy = DeviceBuffer::<i32>::zeroed(device, 1, stream)?;
        let prompt = match shape.h2d_gbps {
            Some(gbps) if prompt_enabled() && gbps > 0.0 && shape.max_batch >= 2 && shape.top_k > 0
                && shape.n_experts > 0 && shape.n_experts <= 1024 => {
                let cap_tokens = shape.max_batch.min(PROMPT_MAX_TOKENS);
                let pairs = prompt_cap_pairs(n_embd, ff, shape.top_k, cap_tokens);
                let lay = PromptLayout::new(shape.n_experts, pairs.min(cap_tokens), pairs, n_embd);
                let area = PinnedBuffer::<u8>::new(lay.bytes)?;
                let area_dev = area.device_ptr(device)? as usize;
                Some(Prompt {
                    _area: area,
                    area_dev,
                    lay,
                    maps: DeviceBuffer::zeroed(device, 2 * shape.n_experts, stream)?,
                    rows: DeviceBuffer::zeroed(device, cap_tokens + lay.cap_rows, stream)?,
                    cap_tokens,
                    link_ns_per_byte: (1.0 / gbps) as f32,
                })
            }
            _ => None,
        };
        stream.synchronize()?;
        let serves = layers.iter().map(Option::is_some).collect();
        let shared = Arc::new(Shared {
            mbox: mbox.as_raw() as usize,
            prompt: prompt.as_ref().map(|p| (p._area.as_raw() as usize, p.lay)),
            layers,
            n_embd,
            ff,
            quit: AtomicBool::new(false),
            hot_until: AtomicU64::new(0),
            t0: std::time::Instant::now(),
            park: Mutex::new(()),
            wake: Condvar::new(),
        });
        // Two thirds of the logical cores (with the leader), the rest left to
        // the thread driving the GPU and the system: on an i7-13700 (8 P-cores
        // with two threads, 8 E-cores) 16 gave 26.9 tok/s on Qwen4 Flash-Next
        // where 12 gave 23.9.
        crate::cpu::set_default_threads((std::thread::available_parallelism().map_or(8, |n| n.get()) * 2 / 3).max(2));
        let sh = Arc::clone(&shared);
        let thread = std::thread::Builder::new().name("airun-moe-cpu".into()).spawn(move || leader(sh))
            .map_err(|e| CoreError::Other(format!("cannot start the CPU expert thread ({e}); set AIRUN_MOE_CPU=0")))?;
        Ok(Self { _mbox: mbox, mbox_dev, seq, n_copy, keep: gpu_keep(), shared, thread: Some(thread), serves, prompt })
    }

    /// Whether a prompt batch of `n` tokens can hand host-side experts of
    /// layer `layer` to the CPU ([`Self::prompt_request`]).
    pub fn takes_prompt(&self, layer: usize, n: usize) -> bool {
        self.serves(layer) && self.prompt.as_ref().is_some_and(|p| n >= 1 && n <= p.cap_tokens)
    }

    /// The measured CPU time, in ns, of an expert and of a (token, expert)
    /// pair of a prompt batch of `n` tokens; None when layer `layer`'s do not
    /// come here or nothing is measured yet.
    pub fn prompt_costs(&self, layer: usize, n: usize) -> Option<(f64, f64)> {
        let ns = |at: usize| f64::from(f32::from_bits(self.shared.word(at).load(Ordering::Relaxed)));
        let (expert, pair) = (ns(EXPERT_NS), ns(PAIR_NS));
        (self.takes_prompt(layer, n) && pair > 0.0).then_some((expert, pair))
    }

    /// The prompt request's addresses and sizes for the kernels
    /// (hybrid::moe_cpu_pf_post) for a layer whose experts are
    /// `expert_bytes` each (gate, up and down); its maps are `res` and `fb`
    /// there.
    pub fn prompt_request(&self, expert_bytes: usize) -> Option<airun_cuda::hybrid::MoeCpuPf> {
        let p = self.prompt.as_ref()?;
        let at = |off: usize| (p.area_dev + off) as *mut std::ffi::c_void;
        let n_experts = p.lay.n_experts;
        Some(airun_cuda::hybrid::MoeCpuPf {
            mbox: self.mbox_dev(),
            addr: at(p.lay.addr),
            gs: at(p.lay.gs),
            pe: at(p.lay.pe),
            pr: at(p.lay.pr),
            pw: at(p.lay.pw),
            x: at(p.lay.x),
            y: at(p.lay.y),
            res: p.maps.as_mut_ptr(),
            fb: p.maps.offset_ptr(n_experts),
            rowmap: p.rows.as_mut_ptr(),
            rowtok: p.rows.offset_ptr(p.cap_tokens),
            seq: self.seq.as_mut_ptr(),
            cap_tokens: p.cap_tokens as i32,
            cap_pairs: p.lay.cap_pairs as i32,
            link_ns_per_byte: p.link_ns_per_byte,
            expert_bytes: expert_bytes as f32,
        })
    }

    /// The measured CPU time, in ns, of one decode miss: an expert of a
    /// request and its one (token, expert) pair; 0 before it is measured.
    pub fn miss_ns(&self) -> f32 {
        f32::from_bits(self.shared.word(EXPERT_NS).load(Ordering::Relaxed))
            + f32::from_bits(self.shared.word(PAIR_NS).load(Ordering::Relaxed))
    }

    /// Whether model layer `layer`'s host-side experts go through here.
    pub fn serves(&self, layer: usize) -> bool {
        self.serves.get(layer).copied().unwrap_or(false)
    }

    /// Whether a pass of `n` tokens routed to `top_k` experts each fits one
    /// request.
    pub fn takes(n: usize, top_k: usize) -> bool {
        n >= 1 && n <= TOKENS && n * top_k <= SLOTS
    }

    /// The mailbox's device address, for the kernels.
    pub fn mbox_dev(&self) -> *mut std::ffi::c_void {
        self.mbox_dev as *mut std::ffi::c_void
    }

    /// Keeps the leader (and the CPU pool) spinning for the decode step about
    /// to be queued, so the first layer's request finds it awake.
    pub fn kick(&self) {
        let sh = &self.shared;
        sh.hot_until.store(sh.now_us() + HOT_US, Ordering::Relaxed);
        crate::cpu::keep_hot(HOT_US);
        let _g = sh.park.lock().unwrap();
        sh.wake.notify_all();
    }

    /// A request the leader could not serve, if any since the last call.
    pub fn take_error(&self) -> Option<u32> {
        let e = self.shared.word(ERR).swap(0, Ordering::Relaxed);
        (e != 0).then_some(e)
    }

    /// Layers the GPU computed itself since the last call, the CPU late.
    pub fn take_late(&self) -> u32 {
        self.shared.word(LATE).swap(0, Ordering::Relaxed)
    }

    /// [`Self::take_error`] and [`Self::take_late`] for prompt requests.
    pub fn take_prompt_error(&self) -> Option<u32> {
        let e = self.shared.word(PERR).swap(0, Ordering::Relaxed);
        (e != 0).then_some(e)
    }

    pub fn take_prompt_late(&self) -> u32 {
        self.shared.word(PLATE).swap(0, Ordering::Relaxed)
    }

}


impl Drop for CpuExperts {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::Relaxed);
        {
            let _g = self.shared.park.lock().unwrap();
            self.shared.wake.notify_all();
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The share of a decode layer's host-side experts that is still copied to
/// the GPU over PCIe while the CPU computes the rest, so both ways into RAM
/// are busy: AIRUN_MOE_GPU_SHARE (0..1), in 256ths.
fn gpu_keep() -> u32 {
    let share = std::env::var("AIRUN_MOE_GPU_SHARE").ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(0.0);
    (share.clamp(0.0, 1.0) * 256.0).round() as u32
}

/// AIRUN_NO_MOE_CPU_PROMPT=1 keeps every host-side expert of a prompt batch
/// on the link (the CPU takes none of them).
pub fn prompt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("AIRUN_NO_MOE_CPU_PROMPT").is_ok_and(|v| v.trim() != "0"))
}

/// AIRUN_MOE_CPU=0 keeps decode's host-side experts on the copy to VRAM.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_MOE_CPU").as_deref() != Ok("0"))
}

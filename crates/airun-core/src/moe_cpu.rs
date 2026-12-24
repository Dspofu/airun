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
//! Types that kernels/moe_few.cu takes go through its kernels instead, in the
//! same mailbox (mode 2, moe_few.rs): a pass's rows are here before its experts
//! are chosen, and the leader has decoded the ones it expects by then
//! (cpu/ahead.rs).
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

use crate::cpu::ahead::{Ahead, Expert, Router};
use crate::error::{CoreError, Result};

// Mailbox layout, in bytes; mirrored by the MBOX_* defines in moe.cu. A
// request is one pass of up to TOKENS tokens: their rows, the experts the CPU
// takes (each listed once) and, per routed slot (token * top_k + j), which of
// them it is (-1: not the CPU's) and its weight.
const SEQ: usize = 0;
const LAYER: usize = 4;
/// The experts listed; in mode 2, the pass.
const N: usize = 8;
/// 0: a pass of few tokens, in this layout; 1: a prompt batch, in the prompt
/// area (`Prompt`); 2: a pass of few tokens from moe_few.cu, with its tokens
/// and top_k in the next two bytes and a record per routed slot at ADDR.
///
/// Such a record ([`Slot`]) and the first 16 bytes here are one store each and
/// tell by themselves whether they are there, as an NVMe drive's completions
/// do: the GPU sends them without waiting for one another.
const MODE: usize = 12;
/// Counted by the GPU: requests (layers) it computed itself, the CPU late.
const LATE: usize = 16;
/// Tokens (rows) and top_k of a request in mode 0 or 1. One in mode 2 leaves
/// here what the last of those wrote.
const T: usize = 20;
const K: usize = 24;
/// Set by the leader: a request it could not serve; 0 while all is well.
const ERR: usize = 28;
/// The last pass whose rows are there, for mode 2.
const ROWED: usize = 60;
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
    // An upper bound: the rows and h packed to int8, h itself and each
    // thread's output rows come to about a third of it.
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
#[derive(Clone, Debug)]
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
    /// The gate's scale per expert, if it has them, for the requests that name
    /// their experts (mode 2).
    pub gate_scales: Option<Vec<f32>>,
}

/// What a request had, or why it could not be served.
type Served<T> = std::result::Result<T, String>;

fn not_in_ram(layer: usize, addr: u64) -> String {
    format!("layer {layer} asks for an expert at {addr:#x}, where RAM holds none of its own")
}

impl LayerRef {
    /// The expert whose gate, up and down are at these table addresses.
    fn expert(&self, [gate, up, down]: [u64; 3]) -> Option<Expert<'static>> {
        Some((self.gate.expert(gate)?, self.up.expert(up)?, self.down.expert(down)?))
    }

    /// The three parts of the expert whose gate is at table address `addr`:
    /// they are at the same place in each tensor's allocation.
    fn expert_at(&self, addr: u64) -> Option<(&'static [u8], &'static [u8], &'static [u8])> {
        let off = addr.checked_sub(self.gate.dev)? as usize;
        if !off.is_multiple_of(self.gate.stride) {
            return None;
        }
        self.copy(off / self.gate.stride)
    }

    /// The three parts of host copy `j`.
    fn copy(&self, j: usize) -> Option<Expert<'static>> {
        let at = |t: &TensorRef| t.expert(t.dev + (j * t.stride) as u64);
        Some((at(&self.gate)?, at(&self.up)?, at(&self.down)?))
    }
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
    /// What it takes to guess a layer's experts from the rows of the one
    /// before.
    outlook: Option<Outlook>,
    n_embd: usize,
    ff: usize,
    quit: AtomicBool,
    /// Microseconds since `t0` until which the leader spins.
    hot_until: AtomicU64,
    t0: std::time::Instant,
    /// Why the last request that could not be served could not.
    why: Mutex<String>,
    park: Mutex<()>,
    wake: Condvar,
}

impl Shared {
    fn now_us(&self) -> u64 {
        self.t0.elapsed().as_micros() as u64
    }

    /// Notes in `word` (ERR or PERR) that request `seq` was not served.
    fn failed(&self, word: usize, seq: u32, why: String) {
        *self.why.lock().unwrap_or_else(|e| e.into_inner()) = why;
        self.word(word).store(seq.max(1), Ordering::Release);
    }

    /// The failure noted in `word` since the last call, for a message.
    fn failure(&self, word: usize) -> Option<String> {
        // Looked at first: the leader waits on this cache line.
        if self.word(word).load(Ordering::Acquire) == 0 {
            return None;
        }
        let seq = self.word(word).swap(0, Ordering::Acquire);
        Some(format!("{seq} ({})", self.why.lock().unwrap_or_else(|e| e.into_inner())))
    }

    /// The count in `word` (LATE or PLATE) since the last call.
    fn counted(&self, word: usize) -> u32 {
        if self.word(word).load(Ordering::Relaxed) == 0 { 0 } else { self.word(word).swap(0, Ordering::Relaxed) }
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
    /// (rows, pairs, experts).
    fn serve_prompt(&self) -> Served<(usize, usize, usize)> {
        let (base, lay) = self.prompt.ok_or("prompts have no area here")?;
        let layer = self.read::<u32>(LAYER) as usize;
        let n = (self.read::<i32>(N).max(0) as usize).min(lay.n_experts);
        let rows = (self.read::<i32>(T).max(0) as usize).min(lay.cap_rows);
        let np = (self.read::<i32>(NP).max(0) as usize).min(lay.cap_pairs);
        let lr = self.layer(layer)?;
        let mut set = Vec::with_capacity(n);
        for j in 0..n {
            let a: [u64; 3] = std::array::from_fn(|t| self.pf_read(lay.addr, 3 * j + t));
            set.push(lr.expert(a).ok_or_else(|| not_in_ram(layer, a[0]))?);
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
                return Err(format!("layer {layer} asks for expert {e} of {n} and row {r} of {rows}"));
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
            scales.as_ref().map(|(gm, su)| (gm.as_slice(), *su)), y).map_err(|e| e.to_string())?;
        Ok((rows, np, n))
    }

    /// Room for the experts the leader makes ready ahead of the requests, if
    /// it can guess any.
    fn sight(&self) -> Option<Ahead> {
        self.outlook.as_ref()?;
        /// Most experts a layer: those past the few likeliest are asked for too
        /// seldom to be worth their bytes.
        const EXPERTS: usize = 6;
        Some(Ahead::new(self.n_embd, self.ff, EXPERTS))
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

    /// The input rows and result rows of a request of `tokens` tokens, in the
    /// mailbox, and the floats of each. They are the leader's from the sequence
    /// number it acquired until its echo: the GPU posts nothing while a request
    /// is unanswered, not even after giving up on one, and reads the result
    /// rows only after the echo.
    fn rows(&self, tokens: usize) -> (*const f32, *mut f32, usize) {
        let at = self.mbox + X;
        (at as *const f32, (at + 4 * TOKENS * self.n_embd) as *mut f32, tokens.min(TOKENS) * self.n_embd)
    }

    fn layer(&self, layer: usize) -> Served<&LayerRef> {
        self.layers.get(layer).and_then(Option::as_ref).ok_or_else(|| format!("layer {layer} is not the CPU's"))
    }

    /// Serves the posted request, and says how many tokens and experts it had.
    fn serve(&self, sight: &mut Sight) -> Served<(usize, usize)> {
        let mode = self.read::<u32>(MODE);
        sight.at = None;
        if mode & 0xff == 2 {
            return self.serve_slots((mode >> 8 & 0xff) as usize, (mode >> 16 & 0xff) as usize, sight);
        }
        let layer = self.read::<u32>(LAYER) as usize;
        let n = (self.read::<i32>(N).max(0) as usize).min(EXPERTS);
        let tokens = (self.read::<i32>(T).max(0) as usize).min(TOKENS);
        let top_k = self.read::<i32>(K).max(1) as usize;
        let lr = self.layer(layer)?;
        let mut set = Vec::with_capacity(n);
        for j in 0..n {
            let a: [u64; 3] = std::array::from_fn(|t| self.read(ADDR + 8 * (3 * j + t)));
            set.push(lr.expert(a).ok_or_else(|| not_in_ram(layer, a[0]))?);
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
        self.multiply(lr, &set, &pairs, tokens, scales, None)
    }

    /// The request's sums. The rows in place: copying them out and the sums
    /// back in was 4 us of a request of ~100, on this thread alone while the
    /// others waited.
    fn multiply(&self, lr: &LayerRef, set: &[(&[u8], &[u8], &[u8])], pairs: &[(usize, usize, f32)], tokens: usize,
                scales: Option<(Vec<f32>, f32)>, ahead: Option<(&mut Ahead, bool, &mut Seen)>) -> Served<(usize, usize)> {
        let (x, y, len) = self.rows(tokens);
        // SAFETY: two blocks inside the mailbox, apart, and the leader's until
        // its echo (see `rows`).
        let (x, y) = unsafe { (std::slice::from_raw_parts(x, len), std::slice::from_raw_parts_mut(y, len)) };
        let scales = scales.as_ref().map(|(gm, su)| (gm.as_slice(), *su));
        if let Some((ahead, fresh, seen)) = ahead {
            let (ready, all) = ahead.request((lr.gate.ty, lr.down.ty), set, pairs, x, tokens, scales, fresh, y)
                .map_err(|e| e.to_string())?;
            seen.chunks.0 += ready as u64;
            seen.chunks.1 += all as u64;
        } else {
            crate::cpu::moe_experts_scaled(lr.gate.ty, lr.down.ty, set, pairs, x, tokens, self.n_embd, self.ff,
                scales, y).map_err(|e| e.to_string())?;
        }
        Ok((tokens, set.len()))
    }

    /// Waits until the mailbox's word at `at` counts `pass` (in its lower 31
    /// bits), and false if it has gone on to a later one: the GPU then gave up
    /// on this request long ago.
    fn await_pass(&self, at: usize, pass: u32, marked: u32) -> bool {
        loop {
            let v = self.word(at).load(Ordering::Acquire);
            let ahead = v.wrapping_sub(pass) & 0x7fff_ffff;
            if v & marked == marked && ahead < 0x4000_0000 {
                return ahead == 0;
            }
            if self.quit.load(Ordering::Relaxed) {
                return false;
            }
            std::hint::spin_loop();
        }
    }

    /// [`Self::serve`] for a request in mode 2.
    fn serve_slots(&self, tokens: usize, top_k: usize, sight: &mut Sight) -> Served<(usize, usize)> {
        let (layer, pass) = (self.read::<u32>(LAYER) as usize, self.read::<u32>(N));
        let lr = self.layer(layer)?;
        let slots = tokens * top_k;
        if tokens > TOKENS || slots > SLOTS {
            return Err(format!("{tokens} tokens of {top_k} experts each do not fit a request"));
        }
        sight.at = Some(At { pass, layer, tokens, top_k });
        sight.asked.clear();
        let (mut set, mut at, mut gm) = (Vec::with_capacity(slots), Vec::with_capacity(slots), Vec::new());
        let mut pairs = Vec::with_capacity(slots);
        for s in 0..slots {
            let slot = ADDR + s * std::mem::size_of::<Slot>();
            if !self.await_pass(slot + std::mem::offset_of!(Slot, mark), pass, 1 << 31) {
                return Ok((0, 0));
            }
            let Slot { weight, at: place, .. } = self.read::<Slot>(slot);
            if place == 0 {
                continue;
            }
            sight.asked.push((s / top_k, (place >> 48) as usize));
            let j = match at.iter().position(|&a| a == place) {
                Some(j) => j,
                None => {
                    let (e, addr) = ((place >> 48) as usize, place & ((1 << 48) - 1));
                    set.push(lr.expert_at(addr).ok_or_else(|| not_in_ram(layer, addr))?);
                    if let Some((sg, _, _)) = lr.scales {
                        let own = lr.gate_scales.as_ref().map_or(Some(1.0), |g| g.get(e).copied());
                        gm.push(sg * own.ok_or_else(|| format!("layer {layer} has no expert {e}"))?);
                    }
                    at.push(place);
                    at.len() - 1
                }
            };
            pairs.push((j, s / top_k, weight));
        }
        // The rows left first, so this hardly ever waits.
        if !self.await_pass(ROWED, pass, 0) {
            return Ok((0, 0));
        }
        // What was made ready for this very layer of this pass is as good as
        // the experts in RAM: moves only write where no expert is, and a place
        // that one left is empty for the whole pass.
        let fresh = sight.ready_for == Some((pass, layer));
        let Sight { ahead, seen, .. } = sight;
        let ahead = ahead.as_mut().map(|a| (a, fresh, seen));
        self.multiply(lr, &set, &pairs, tokens, lr.scales.map(|(_, su, _)| (gm, su)), ahead)
    }

    /// The pass whose rows are there though the GPU asked nothing for it: it
    /// says so slot by slot. None while a request may still come.
    fn unasked(&self, sight: &mut Sight) -> Option<()> {
        let out = self.outlook.as_ref()?;
        let was = sight.at?;
        let pass = self.word(ROWED).load(Ordering::Acquire);
        let on = pass.wrapping_sub(was.pass) & 0x7fff_ffff;
        if on == 0 || on as usize > out.order.len() {
            return None;
        }
        // The slots of a pass come all at once, in any order.
        let marked = |s: usize| self.read::<Slot>(ADDR + s * std::mem::size_of::<Slot>());
        let mark = pass | 1 << 31;
        let slots = (0..SLOTS).take_while(|&s| marked(s).mark == mark).count();
        if slots == 0 || slots % was.top_k != 0 || (0..slots).any(|s| marked(s).at != 0) {
            return None;
        }
        let i = out.order.iter().position(|&l| l == was.layer)?;
        let layer = out.order[(i + on as usize) % out.order.len()];
        sight.at = Some(At { pass, layer, tokens: slots / was.top_k, top_k: was.top_k });
        sight.asked.clear();
        sight.seen.unasked += 1;
        Some(())
    }

    /// After the pass at `sight.at` has what it asked for: counts how the guess
    /// for it did, then guesses the experts of the next layer and has them made
    /// ready, until that layer's rows or a request (another number than `seq`)
    /// come.
    fn look_ahead(&self, sight: &mut Sight, seq: u32) {
        let (Some(out), Some(at)) = (&self.outlook, sight.at) else { return };
        let Sight { ahead: Some(ahead), guess, asked, ready_for, rows, seen, .. } = sight else { return };
        let began = std::time::Instant::now();
        if *ready_for == Some((at.pass, at.layer)) {
            guess.learn(asked);
        }
        *ready_for = None;
        guess.open.clear();
        let Some(next) = out.order.iter().position(|&l| l == at.layer).and_then(|i| out.order.get(i + 1)).copied()
            else { return };
        let (Some(router), Some(Some(lr))) = (&out.routers[next], self.layers.get(next)) else { return };
        let stop = || self.word(SEQ).load(Ordering::Relaxed) != seq || self.word(ROWED).load(Ordering::Relaxed) != at.pass;
        // The rows as they are now: the next layer's are written over them.
        rows.clear();
        rows.resize(at.tokens * self.n_embd, 0.0);
        // SAFETY: inside the mailbox; torn by a GPU that has gone on, they are a
        // bad guess and no more.
        unsafe { std::ptr::copy_nonoverlapping((self.mbox + X) as *const f32, rows.as_mut_ptr(), rows.len()) };
        if stop() {
            return;
        }
        let cap = ahead.cap();
        let first = next * out.n_experts;
        ahead.prepare((lr.gate.ty, lr.down.ty), router, rows, at.tokens, &stop, &mut |scores: &[f32]| {
            guess.choose(scores, at.top_k, &out.places[first..first + out.n_experts],
                &out.uses[first..first + out.n_experts], cap).into_iter()
                .filter_map(|j| lr.copy(j as usize)).collect()
        });
        *ready_for = Some((at.pass.wrapping_add(1), next));
        seen.looks += 1;
        let (ready, of) = ahead.ready();
        seen.ready += ready;
        seen.guessed += of as u64;
        seen.ns += began.elapsed().as_nanos() as u64;
        seen.cut_short += u64::from(stop());
    }
}

/// What the look-ahead did, for AIRUN_MOE_CPU_STATS.
#[derive(Default)]
struct Seen {
    /// Gate/up chunks that were ready when asked for, of all.
    chunks: (u64, u64),
    unasked: u64,
    looks: u64,
    /// Experts made ready (threads' parts added up) and guessed, and the time.
    ready: f64,
    guessed: u64,
    ns: u64,
    cut_short: u64,
}

/// What it takes to guess a layer's experts ([`Shared::look_ahead`]).
struct Outlook {
    /// By model layer, for the layers served here.
    routers: Vec<Option<Router>>,
    /// Those layers, in the order of a pass.
    order: Vec<usize>,
    n_experts: usize,
    /// By layer and expert: the index of its host copy if a request can name
    /// it, else NOT_HERE.
    places: Vec<AtomicU32>,
    /// ... and how much the text has been using it, 1 being the average (f32).
    uses: Vec<AtomicU32>,
}

const NOT_HERE: u32 = u32::MAX;

impl Outlook {
    /// None when it is switched off or no two layers can use it.
    fn new(layers: &[Option<LayerRef>], n_embd: usize, n_experts: usize, router: &dyn Fn(usize) -> Option<Vec<f32>>)
        -> Option<Self> {
        if std::env::var("AIRUN_NO_CPU_AHEAD").is_ok_and(|v| v.trim() == "1") {
            return None;
        }
        let order: Vec<usize> = (0..layers.len()).filter(|&l| layers[l].is_some()).collect();
        let mut routers: Vec<Option<Router>> = layers.iter().map(|_| None).collect();
        for &l in order.iter().skip(1) {
            routers[l] = router(l).and_then(|w| Router::new(&w, n_embd)).filter(|r| r.experts() == n_experts);
        }
        let words = |v: u32| (0..layers.len() * n_experts).map(|_| AtomicU32::new(v)).collect();
        routers.iter().any(Option::is_some)
            .then(|| Self { routers, order, n_experts, places: words(NOT_HERE), uses: words(0) })
    }
}

/// The pass the leader is at.
#[derive(Clone, Copy)]
struct At {
    pass: u32,
    layer: usize,
    tokens: usize,
    top_k: usize,
}

/// What the leader keeps between the requests of a step.
#[derive(Default)]
struct Sight {
    ahead: Option<Ahead>,
    guess: Guess,
    /// Nothing right after a request in another mode.
    at: Option<At>,
    /// The (token, expert) pairs it asked for.
    asked: Vec<(usize, usize)>,
    /// The pass and layer `ahead` holds experts for.
    ready_for: Option<(u32, usize)>,
    rows: Vec<f32>,
    seen: Seen,
}

/// Guesses the experts of a layer from its router's scores for the rows of the
/// layer before.
///
/// On Qwen4 Flash-Next those name two thirds of a token's experts. How often a
/// guess is right hangs on how high it ranks and on how much the text has been
/// using the expert, so both are counted as the requests come in.
struct Guess {
    /// By rank and use: how many were right, of how many.
    table: [[(f32, f32); USES.len() + 1]; RANKS],
    /// The last guesses: token, expert, and their cell of the table.
    open: Vec<(usize, usize, usize, usize)>,
}

/// Ranks a token's experts are guessed among, in fifths of its top_k.
const RANKS: usize = 12;
/// Where the cells of an expert's use begin, 1 being the average expert's.
const USES: [f32; 8] = [0.013, 0.065, 0.2, 0.45, 0.8, 1.3, 2.0, 3.3];
/// The least likely guess worth the work.
const LIKELY: f32 = 0.1;

impl Default for Guess {
    fn default() -> Self {
        // As if two guesses had been seen in each cell, half of a right one
        // between them.
        Self { table: [[(0.6, 2.0); USES.len() + 1]; RANKS], open: Vec::new() }
    }
}

impl Guess {
    /// The host copies of the experts to make ready, the likeliest first.
    fn choose(&mut self, scores: &[f32], top_k: usize, places: &[AtomicU32], uses: &[AtomicU32], cap: usize) -> Vec<u32> {
        let n = places.len();
        self.open.clear();
        // By expert: its host copy and the chance that no token takes it.
        let mut found: Vec<(usize, u32, f32)> = Vec::with_capacity(RANKS * top_k);
        let many = (RANKS * top_k / 5).clamp(1, n);
        let mut ids: Vec<u32> = Vec::with_capacity(n);
        for (t, row) in scores.chunks_exact(n).enumerate() {
            ids.clear();
            ids.extend(0..n as u32);
            let by = |a: &u32, b: &u32| row[*b as usize].total_cmp(&row[*a as usize]);
            ids.select_nth_unstable_by(many - 1, by);
            ids[..many].sort_unstable_by(by);
            for (rank, &e) in ids[..many].iter().enumerate() {
                let e = e as usize;
                let copy = places[e].load(Ordering::Relaxed);
                if copy == NOT_HERE {
                    continue;
                }
                let r = (rank * 5 / top_k).min(RANKS - 1);
                let used = f32::from_bits(uses[e].load(Ordering::Relaxed));
                let u = USES.iter().take_while(|&&b| used >= b).count();
                let (right, seen) = self.table[r][u];
                self.open.push((t, e, r, u));
                let miss = 1.0 - right / seen;
                match found.iter_mut().find(|f| f.0 == e) {
                    Some(f) => f.2 *= miss,
                    None => found.push((e, copy, miss)),
                }
            }
        }
        found.retain(|f| f.2 <= 1.0 - LIKELY);
        found.sort_by(|a, b| a.2.total_cmp(&b.2));
        found.truncate(cap);
        found.into_iter().map(|f| f.1).collect()
    }

    /// Counts the last guesses against the (token, expert) pairs that were
    /// asked for.
    fn learn(&mut self, asked: &[(usize, usize)]) {
        for (t, e, r, u) in self.open.drain(..) {
            let (right, seen) = &mut self.table[r][u];
            *right += f32::from(u8::from(asked.contains(&(t, e))));
            *seen += 1.0;
            if *seen > 1e5 {
                (*right, *seen) = (*right / 2.0, *seen / 2.0);
            }
        }
    }
}

/// A routed slot of a request in mode 2 (CpuSlot in mailbox.cuh).
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Slot {
    weight: f32,
    /// The pass it is of, with the top bit set.
    mark: u32,
    /// Its expert's gate as the GPU's table gives it, the expert in the top 16
    /// bits; 0 for one that is not the CPU's.
    at: u64,
}

fn leader(sh: Arc<Shared>) {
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
    let mut sight = Sight { ahead: sh.sight(), ..Default::default() };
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
                let done = sh.serve_prompt().map_err(|why| sh.failed(PERR, s, why)).ok();
                if done.is_none() {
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
            let had = sh.serve(&mut sight).map_err(|why| sh.failed(ERR, s, why)).ok();
            if had.is_none() {
                let (_, y, len) = sh.rows(TOKENS);
                // SAFETY: the result rows are the leader's until its echo.
                unsafe { std::slice::from_raw_parts_mut(y, len) }.fill(0.0);
            }
            sh.word(DONE).store(s, Ordering::Release);
            last = s;
            let now = sh.now_us();
            sh.hot_until.store(now + HOT_US, Ordering::Relaxed);
            crate::cpu::keep_hot(HOT_US);
            if stats {
                let (rows, listed) = had.unwrap_or_default();
                tokens += rows as u64;
                experts += listed as u64;
                served += 1;
                busy_us += now - t;
                if served % 480 == 0 {
                    eprintln!("moe cpu: {:.0} us a request, {:.2} tokens and {:.2} experts each (last 480)",
                        busy_us as f64 / 480.0, tokens as f64 / 480.0, experts as f64 / 480.0);
                    let w = std::mem::take(&mut sight.seen);
                    if w.looks > 0 {
                        let n = w.looks as f64;
                        eprintln!("moe cpu ahead: {:.0}% of the requests' rows ready; {:.2} of {:.2} guessed experts a \
                                   layer in {:.0} us, {:.0}% cut short; {} layers asked nothing",
                            100.0 * w.chunks.0 as f64 / w.chunks.1.max(1) as f64, w.ready / n, w.guessed as f64 / n,
                            w.ns as f64 / n / 1e3, 100.0 * w.cut_short as f64 / n, w.unasked);
                    }
                    (busy_us, experts, tokens) = (0, 0, 0);
                }
            }
            sh.look_ahead(&mut sight, s);
            continue;
        }
        if sh.unasked(&mut sight).is_some() {
            sh.look_ahead(&mut sight, s);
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
            // The time limit bounds what a GPU write that does not end the wait
            // would cost.
            let seq = sh.word(SEQ);
            crate::cpu::wait_for_write(seq, 1_000, || seq.load(Ordering::Acquire) == last);   // and ROWED beside it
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
    /// layer skipped the CPU and how many more will after a timeout, the
    /// prompt requests' state (three; see moe.cu), and the passes of moe_few.cu
    /// whose rows were sent and whose experts were chosen: eight u32.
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
    /// `router` gives a layer's router as rows of `n_embd` floats, to guess
    /// experts by.
    pub fn new(device: i32, layers: Vec<Option<LayerRef>>, n_embd: usize, ff: usize, shape: &PromptShape,
               router: &dyn Fn(usize) -> Option<Vec<f32>>, stream: &airun_cuda::stream::Stream) -> Result<Self> {
        let bytes = X + 2 * TOKENS * 4 * n_embd;
        let mut mbox = PinnedBuffer::<u8>::new(bytes)?;
        mbox.as_mut_slice().fill(0);
        let mbox_dev = mbox.device_ptr(device)? as usize;
        let seq = DeviceBuffer::<u32>::zeroed(device, airun_cuda::hybrid::MOE_CPU_WORDS, stream)?;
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
        // Two thirds of the logical cores (with the leader), the rest left to
        // the thread driving the GPU and the system: on an i7-13700 (8 P-cores
        // with two threads, 8 E-cores) 16 gave 26.9 tok/s on Qwen4 Flash-Next
        // where 12 gave 23.9.
        crate::cpu::set_default_threads((std::thread::available_parallelism().map_or(8, |n| n.get()) * 2 / 3).max(2));
        let outlook = Outlook::new(&layers, n_embd, shape.n_experts, router);
        let shared = Arc::new(Shared {
            mbox: mbox.as_raw() as usize,
            prompt: prompt.as_ref().map(|p| (p._area.as_raw() as usize, p.lay)),
            layers,
            outlook,
            n_embd,
            ff,
            quit: AtomicBool::new(false),
            hot_until: AtomicU64::new(0),
            t0: std::time::Instant::now(),
            why: Mutex::default(),
            park: Mutex::new(()),
            wake: Condvar::new(),
        });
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

    /// Where layer `layer`'s experts are from now on, and how much the text
    /// uses each (1: as much as the average one). An expert that leaves its
    /// host copy must be out of here before anything else is written there.
    pub fn set_experts(&self, layer: usize, of: impl Iterator<Item = (Option<usize>, f32)>) {
        let Some(out) = self.shared.outlook.as_ref().filter(|_| self.serves(layer)) else { return };
        let at = layer * out.n_experts..(layer + 1) * out.n_experts;
        for ((place, uses), (copy, used)) in out.places[at.clone()].iter().zip(&out.uses[at]).zip(of) {
            place.store(copy.map_or(NOT_HERE, |j| j as u32), Ordering::Relaxed);
            uses.store(used.to_bits(), Ordering::Relaxed);
        }
    }

    /// One of them: expert `e` now is at host copy `copy`, or at none.
    pub fn set_expert(&self, layer: usize, e: usize, copy: Option<usize>) {
        if let Some(out) = self.shared.outlook.as_ref().filter(|o| self.serves(layer) && e < o.n_experts) {
            out.places[layer * out.n_experts + e].store(copy.map_or(NOT_HERE, |j| j as u32), Ordering::Release);
        }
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

    /// A request the leader could not serve, if any since the last call: its
    /// number and why.
    pub fn take_error(&self) -> Option<String> {
        self.shared.failure(ERR)
    }

    /// Layers the GPU computed itself since the last call, the CPU late.
    pub fn take_late(&self) -> u32 {
        self.shared.counted(LATE)
    }

    /// [`Self::take_error`] and [`Self::take_late`] for prompt requests.
    pub fn take_prompt_error(&self) -> Option<String> {
        self.shared.failure(PERR)
    }

    pub fn take_prompt_late(&self) -> u32 {
        self.shared.counted(PLATE)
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

#[cfg(test)]
mod tests {
    use super::*;

    const K: usize = 256;
    const FF: usize = 64;
    const HELD: usize = 12;
    const TOKENS: usize = 3;
    const TOP_K: usize = 5;
    /// Where the GPU would have the three tensors.
    const DEV: [u64; 3] = [0x7000_0000_0000, 0x7100_0000_0000, 0x7200_0000_0000];

    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct Line([u8; 64]);

    /// A mailbox and a layer of experts, without a GPU.
    struct Bench {
        sh: Shared,
        mbox: Vec<Line>,
        _experts: [Vec<u8>; 3],
    }

    fn bench(gate_scales: Option<Vec<f32>>) -> Bench {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let stride = K * FF / 32 * 18;
        let experts: [Vec<u8>; 3] = std::array::from_fn(|_| (0..HELD * stride / 18).flat_map(|_| {
            let mut b = [0u8; 18];
            b.iter_mut().for_each(|b| *b = next() as u8);
            b[..2].copy_from_slice(&half::f16::from_f32(0.002).to_bits().to_le_bytes());
            b
        }).collect());
        let t = |i: usize| TensorRef { ty: GgmlType::IQ4_NL, host: experts[i].as_ptr() as usize, dev: DEV[i],
            len: experts[i].len(), stride };
        let layer = LayerRef { gate: t(0), up: t(1), down: t(2),
            scales: gate_scales.as_ref().map(|_| (0.5, 2.0, true)), gate_scales };
        let mbox = vec![Line([0; 64]); (X + 2 * super::TOKENS * 4 * K).div_ceil(64)];
        let sh = Shared {
            mbox: mbox.as_ptr() as usize,
            prompt: None,
            layers: vec![None, Some(layer)],
            outlook: None,
            n_embd: K,
            ff: FF,
            quit: AtomicBool::new(false),
            hot_until: AtomicU64::new(0),
            t0: std::time::Instant::now(),
            why: Mutex::default(),
            park: Mutex::new(()),
            wake: Condvar::new(),
        };
        let b = Bench { sh, mbox, _experts: experts };
        for i in 0..TOKENS * K {
            b.put(X + 4 * i, (next() % 2001) as f32 / 1000.0 - 1.0);
        }
        b
    }

    impl Bench {
        fn put<T: Copy>(&self, at: usize, v: T) {
            assert!(at + std::mem::size_of::<T>() <= self.mbox.len() * 64);
            // SAFETY: inside the mailbox, which only this test's threads use,
            // each its own fields.
            unsafe { ((self.sh.mbox + at) as *mut T).write_volatile(v) };
        }

        fn sums(&self) -> Vec<f32> {
            (0..TOKENS * K).map(|i| self.sh.read(X + 4 * (super::TOKENS * K + i))).collect()
        }

        /// The routed slots: (expert, its place in RAM or none, weight).
        fn slots() -> Vec<(usize, Option<usize>, f32)> {
            (0..TOKENS * TOP_K).map(|s| (s * 7 % 12, s * 7 % 12, 0.1 + s as f32 / 50.0))
                .map(|(e, p, w)| (e + 20, (p % 4 != 1).then_some((p * 5 + 2) % HELD), w)).collect()
        }

        /// The request in slots, as moe_route_few_kernel stores it.
        fn ask(&self, pass: u32, slots: &[usize]) {
            for (s, (e, place, weight)) in Self::slots().into_iter().enumerate().filter(|(s, _)| slots.contains(s)) {
                let stride = self.sh.layers[1].as_ref().unwrap().gate.stride;
                let at = place.map_or(0, |j| (DEV[0] + (j * stride) as u64) | (e as u64) << 48);
                self.put(ADDR + 16 * s, weight);
                self.put(ADDR + 16 * s + 8, at);
                self.sh.word(ADDR + 16 * s + 4).store(pass | 1 << 31, Ordering::Release);
            }
        }

        fn head(&self, pass: u32) {
            self.put(LAYER, 1u32);
            self.put(N, pass);
            self.put(MODE, 2 | (TOKENS as u32) << 8 | (TOP_K as u32) << 16);
        }
    }

    /// A request in slots gives the sums of the same one in the other layout.
    #[test]
    fn slots_ask_for_the_listed_experts() {
        for gate_scales in [None, Some((0..40).map(|e| 0.5 + e as f32 / 40.0).collect::<Vec<_>>())] {
            let b = bench(gate_scales.clone());
            let mut listed: Vec<usize> = Vec::new();
            for (s, (e, place, weight)) in Bench::slots().into_iter().enumerate() {
                let c = place.map_or(-1, |j| listed.iter().position(|&l| l == j).unwrap_or_else(|| {
                    let stride = K * FF / 32 * 18;
                    for (t, dev) in DEV.iter().enumerate() {
                        b.put(ADDR + 8 * (3 * listed.len() + t), dev + (j * stride) as u64);
                    }
                    b.put(GS + 4 * listed.len(), gate_scales.as_ref().map_or(1.0, |g| g[e]));
                    listed.push(j);
                    listed.len() - 1
                }) as i32);
                b.put(PE + 4 * s, c);
                b.put(PW + 4 * s, weight);
            }
            for (at, v) in [(LAYER, 1), (N, listed.len()), (T, TOKENS), (super::K, TOP_K), (MODE, 0)] {
                b.put(at, v as i32);
            }
            assert_eq!(b.sh.serve(&mut Sight::default()), Ok((TOKENS, listed.len())));
            let want = b.sums();
            assert!(want.iter().any(|v| v.abs() > 1e-3));

            // The pieces in any order, the rows last, some of them late, after a
            // prompt of a single row.
            b.put(T, 1i32);
            let (pass, all) = (7u32, (0..TOKENS * TOP_K).collect::<Vec<_>>());
            b.ask(pass - 1, &all);
            b.head(pass);
            (0..TOKENS * K).for_each(|i| b.put(X + 4 * (super::TOKENS * K + i), f32::NAN));
            b.ask(pass, &[3, 11, 0]);
            let had = std::thread::scope(|s| {
                let had = s.spawn(|| b.sh.serve(&mut Sight::default()));
                std::thread::sleep(std::time::Duration::from_millis(5));
                b.ask(pass, &all);
                b.sh.word(ROWED).store(pass, Ordering::Release);
                had.join().unwrap()
            });
            assert_eq!(had, Ok((TOKENS, listed.len())));
            assert_eq!(b.sums(), want);
        }
    }

    /// One the GPU gave up on, whose slots are another pass's by now, is left
    /// alone; so is a wrapped count told from an old one.
    #[test]
    fn a_request_given_up_ends() {
        let b = bench(None);
        let all: Vec<usize> = (0..TOKENS * TOP_K).collect();
        for (pass, now) in [(7u32, 9u32), (0x7fff_ffff, 0x8000_0001)] {
            b.head(pass);
            b.ask(now, &all);
            b.sh.word(ROWED).store(pass, Ordering::Release);
            assert_eq!(b.sh.serve(&mut Sight::default()), Ok((0, 0)));
            b.ask(pass, &all);
            b.sh.word(ROWED).store(now, Ordering::Release);
            assert_eq!(b.sh.serve(&mut Sight::default()), Ok((0, 0)));
        }
    }

    /// One that cannot be served says so once, and why.
    #[test]
    fn a_failure_is_told_once() {
        let b = bench(None);
        b.head(1);
        b.put(LAYER, 0u32);
        let why = b.sh.serve(&mut Sight::default()).unwrap_err();
        assert_eq!(why, "layer 0 is not the CPU's");
        assert_eq!(b.sh.failure(ERR), None);
        b.sh.failed(ERR, 160, why);
        assert_eq!(b.sh.failure(ERR).as_deref(), Some("160 (layer 0 is not the CPU's)"));
        assert_eq!(b.sh.failure(ERR), None);
    }
}

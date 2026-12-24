//! Matmuls on the CPU, for layers whose weights stay in RAM.
//!
//! A layer the GPUs cannot hold used to be copied into VRAM before it ran,
//! every token: on an RTX 5060 behind a PCIe 3.0 x1 link (~0.8 GB/s) the
//! Qwen3.8-27B's 47 such layers (9.4 GiB) took 11 s a token. The CPU reads
//! the same weights from DDR5 at tens of GB/s, so those layers' matrices are
//! multiplied here instead and only the activations (a few KiB a token) cross
//! the bus; everything else in the layer still runs on the GPU.
//!
//! The arithmetic follows the GPU's integer path: activations quantized to
//! int8 per 32 values with an f32 scale, weights decoded to small integers,
//! integer dot products scaled per block.

use std::cell::{RefCell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use airun_gguf::GgmlType;

use crate::error::{CoreError, Result};

pub mod ahead;

// --- thread pool -------------------------------------------------------------

/// The chunk numbers of a job, handed out in order to whichever thread asks.
pub struct Chunks<'a> {
    next: &'a AtomicUsize,
    n: usize,
    /// Which of the pool's threads this is, the same in every job: 0 for the
    /// job's caller.
    thread: usize,
}

impl Chunks<'_> {
    pub fn take(&self) -> Option<usize> {
        // Each thread asks past the end once: no overflow.
        Some(self.next.fetch_add(1, Ordering::Relaxed)).filter(|&i| i < self.n)
    }

    /// A chunk to do after the one in hand, so that what it reads can be
    /// fetched meanwhile; none once at most `rest` are left. Those go to
    /// whichever thread is free: one that held two at the end would keep the
    /// others waiting for it.
    pub fn take_ahead(&self, rest: usize) -> Option<usize> {
        if self.next.load(Ordering::Relaxed) + rest >= self.n { None } else { self.take() }
    }
}

/// The work of one call: `f(chunks)` once on every thread that joins it, `n`
/// chunks between them.
struct Job {
    f: *const (dyn Fn(&Chunks) + Sync),
    n: usize,
}

/// A value alone on its cache lines (two: Intel's prefetcher fetches them in
/// pairs), so that writes to what lies beside it neither slow its readers nor
/// wake a [`wait_for_write`] on it.
#[repr(align(128))]
struct Apart<T>(T);

struct Shared {
    /// The open job's number, 0 between jobs. The workers wait on it.
    open: Apart<AtomicU64>,
    /// The open job. `run_chunks` writes it while no worker is inside one; a
    /// worker reads it once inside.
    job: Apart<UnsafeCell<Option<Job>>>,
    /// The open job's next chunk.
    next: Apart<AtomicUsize>,
    /// Whether each worker is inside a job.
    inside: Vec<Apart<AtomicBool>>,
    /// Workers asleep on `wake`, or about to be.
    sleepers: AtomicUsize,
    wake: Condvar,
    sleep: Mutex<()>,
}
// SAFETY: `job` is written only while no worker reads it (see its comment),
// and its closure is Sync and outlives the job: `run_chunks` returns only once
// every worker has left.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// Wakes the workers that sleep, if any do. One counts itself in `sleepers`
    /// before its last look at `open` (and at the hot time), and callers write
    /// those before they come here: one of the two sees the other. No system
    /// call when nobody sleeps, which is every job of a decode step.
    fn wake_sleepers(&self) {
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            drop(self.sleep.lock().unwrap_or_else(|e| e.into_inner()));
            self.wake.notify_all();
        }
    }
}

/// Persistent threads that split a job into chunks dynamically (a fast core
/// takes more of them), waiting awake for a while between jobs: a decode step
/// runs a few hundred matmuls, too many to pay a wake-up from sleep for each.
pub struct Pool {
    shared: Arc<Shared>,
    /// The last job's number. Held for the length of a job: the CPU expert
    /// thread (moe_cpu.rs) and the thread driving the GPU may both come here,
    /// and the threads do one job at a time.
    last: Mutex<u64>,
}

/// Stops this core for a moment, in a loop that waits for another thread (or
/// the GPU) to write `word`: until the word's cache line is written, for `ns`
/// nanoseconds at most, or for no reason at all, so the caller looks again.
/// `waiting` is asked once more after the line is being watched: a write
/// just before it would otherwise go unnoticed.
///
/// With WAITPKG (Intel from Alder Lake on) that is umonitor/umwait, a light
/// sleep that ends as soon after the write as a loop of `pause` sees it
/// (0.04-0.2 us on an i7-13700) and takes far less power. The pool's threads
/// wait for about half of a decode step, and on a CPU at its sustained power
/// limit, where long decodes run, what the waiting cores burn is taken from
/// the clocks of the working ones. Elsewhere it is one `pause`.
#[inline]
pub(crate) fn wait_for_write<T>(word: &T, ns: u64, waiting: impl Fn() -> bool) {
    #[cfg(target_arch = "x86_64")]
    if let Some(per_ns) = waitpkg() {
        // SAFETY: WAITPKG was detected; umonitor only names an address this
        // reference keeps valid, umwait only stops this thread for a while.
        // umwait takes its time limit as a time-stamp count in edx:eax.
        unsafe {
            std::arch::asm!("umonitor {p}", p = in(reg) word as *const T, options(nostack, preserves_flags));
            if waiting() {
                let end = std::arch::x86_64::_rdtsc() + (ns as f64 * per_ns) as u64;
                std::arch::asm!("umwait {c02:e}", c02 = in(reg) 0u32, in("edx") (end >> 32) as u32,
                    in("eax") end as u32, options(nostack));
            }
        }
        return;
    }
    let _ = (word, ns, waiting);
    std::hint::spin_loop();
}

/// Time-stamp counts per nanosecond where the CPU has WAITPKG, else None.
#[cfg(target_arch = "x86_64")]
fn waitpkg() -> Option<f64> {
    static PER_NS: OnceLock<Option<f64>> = OnceLock::new();
    *PER_NS.get_or_init(|| {
        use std::arch::x86_64::{__cpuid_count, __get_cpuid_max, _rdtsc};
        // SAFETY: CPUID and RDTSC exist on every x86-64 CPU; leaf 7 is read
        // only where there is one.
        unsafe {
            if __get_cpuid_max(0).0 < 7 || __cpuid_count(7, 0).ecx >> 5 & 1 == 0 {
                return None;
            }
            // Timed rather than read from CPUID, where virtual machines and
            // some CPUs leave the frequency out.
            let (t0, c0) = (std::time::Instant::now(), _rdtsc());
            while t0.elapsed().as_micros() < 200 {
                std::hint::spin_loop();
            }
            Some((_rdtsc() - c0) as f64 / t0.elapsed().as_nanos() as f64)
        }
    })
}

/// How long an idle worker spins before it sleeps: AIRUN_CPU_SPIN_US, else
/// 200 us. Longer is much worse: at 5 ms the 27B Q4_K_M with 7.5 GB in RAM
/// went from 3.0 to 0.9 tok/s, 23 spinning threads starving the thread that
/// drives the GPU and copies the activations.
fn spin() -> std::time::Duration {
    static SPIN: OnceLock<std::time::Duration> = OnceLock::new();
    *SPIN.get_or_init(|| std::time::Duration::from_micros(std::env::var("AIRUN_CPU_SPIN_US").ok()
        .and_then(|v| v.trim().parse().ok()).unwrap_or(200)))
}

/// Below this many weight bytes a matmul runs on the calling thread alone:
/// waking the pool costs more than the work (a 138 KB delta-net projection
/// took 205 us across the pool).
const SMALL_MATMUL: usize = 1 << 20;

/// `f(i)` for i in 0..n: on the pool, or here when the matmul is small.
fn run_sized(n: usize, bytes: usize, f: &(dyn Fn(usize) + Sync + '_)) {
    if bytes < SMALL_MATMUL {
        (0..n).for_each(f);
    } else {
        pool().run(n, f);
    }
}

impl Pool {
    fn new(threads: usize) -> Self {
        keep_full_speed();
        let workers = threads.saturating_sub(1);
        let shared = Arc::new(Shared {
            open: Apart(AtomicU64::new(0)),
            job: Apart(UnsafeCell::new(None)),
            next: Apart(AtomicUsize::new(0)),
            inside: (0..workers).map(|_| Apart(AtomicBool::new(false))).collect(),
            sleepers: AtomicUsize::new(0),
            wake: Condvar::new(),
            sleep: Mutex::new(()),
        });
        for id in 0..workers {
            let shared = Arc::clone(&shared);
            std::thread::Builder::new().name(format!("airun-cpu-{id}")).spawn(move || worker(&shared, id))
                .expect("spawning a CPU matmul thread");
        }
        Self { shared, last: Mutex::new(0) }
    }

    /// The threads that share a job, the caller's included.
    pub fn threads(&self) -> usize {
        self.shared.inside.len() + 1
    }

    /// Calls `f(i)` for every i in 0..n across the threads and this one.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync + '_)) {
        self.run_chunks(n, &|chunks| {
            while let Some(i) = chunks.take() {
                f(i);
            }
        });
    }

    /// Calls `f` once on each thread that joins the job, this one included; `f`
    /// takes chunks of 0..n until there are none and must do each one it takes.
    /// For work that wants to know its next chunk before it is done with one.
    pub fn run_chunks(&self, n: usize, f: &(dyn Fn(&Chunks) + Sync + '_)) {
        let s = &*self.shared;
        if n <= 1 || s.inside.is_empty() {
            f(&Chunks { next: &AtomicUsize::new(0), n, thread: 0 });
            return;
        }
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        *last += 1;
        // SAFETY: only the lifetime is erased; `Close` keeps this call from
        // ending before every worker has left the job.
        let job = Job { f: unsafe { std::mem::transmute::<&(dyn Fn(&Chunks) + Sync), *const (dyn Fn(&Chunks) + Sync)>(f) }, n };
        // SAFETY: no job is open and the last one's `Close` saw every worker
        // out, so nobody reads the cell.
        unsafe { *s.job.0.get() = Some(job) };
        s.next.0.store(0, Ordering::Relaxed);
        let open = Close(s);
        s.open.0.store(*last, Ordering::SeqCst);
        s.wake_sleepers();
        f(&Chunks { next: &s.next.0, n, thread: 0 });
        drop(open);
    }
}

/// Closes the open job when dropped, however its caller leaves it (a panic in
/// the work too), and waits for the workers still inside. One that comes late
/// finds the job closed and does not enter.
struct Close<'a>(&'a Shared);

impl Drop for Close<'_> {
    fn drop(&mut self) {
        self.0.open.0.store(0, Ordering::SeqCst);
        for inside in &self.0.inside {
            while inside.0.load(Ordering::SeqCst) {
                wait_for_write(&inside.0, 1_000, || inside.0.load(Ordering::SeqCst));
            }
        }
    }
}

/// Microseconds on [`clock_us`] until which idle workers keep spinning.
static HOT_UNTIL_US: AtomicU64 = AtomicU64::new(0);

fn clock_us() -> u64 {
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// Keeps the pool's idle workers spinning for the next `us` microseconds
/// instead of sleeping after [`spin`]: the CPU experts of a decode step
/// (moe_cpu.rs) come a few hundred microseconds apart, layer after layer,
/// and a wake-up from sleep cost more than the work.
pub fn keep_hot(us: u64) {
    HOT_UNTIL_US.fetch_max(clock_us() + us, Ordering::SeqCst);
    if let Some(p) = POOL.get() {
        p.shared.wake_sleepers();
    }
}

fn hot() -> bool {
    clock_us() < HOT_UNTIL_US.load(Ordering::SeqCst)
}

/// Opts the process out of Windows 11's power throttling (EcoQoS). A console
/// process without a foreground window is throttled a few seconds after it
/// starts: its threads go to the E-cores at a capped clock. On an i7-13700
/// a decode step's CPU experts (moe_cpu.rs) went from ~0.26 to ~3.6 ms a
/// layer once that kicked in, and plain reads of RAM from 67 to 9 GB/s
/// (tests/cpu_bench.rs, rounds and raw, with AIRUN_BENCH_WAIT_S=6); the host
/// side of every decode step (sampling, PLE reads, graph launches) ran at that
/// clock too. Called once at startup; a no-op elsewhere.
pub fn keep_full_speed() {
    #[cfg(windows)]
    {
        static ONCE: OnceLock<()> = OnceLock::new();
        ONCE.get_or_init(|| {
            #[repr(C)]
            struct PowerThrottlingState {
                version: u32,
                control_mask: u32,
                state_mask: u32,
            }
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn GetCurrentProcess() -> *mut std::ffi::c_void;
                fn SetProcessInformation(process: *mut std::ffi::c_void, class: i32, info: *const std::ffi::c_void,
                                         size: u32) -> i32;
            }
            // PROCESS_POWER_THROTTLING_CURRENT_VERSION, the EXECUTION_SPEED
            // bit under control and cleared: never throttle execution speed.
            let state = PowerThrottlingState { version: 1, control_mask: 1, state_mask: 0 };
            // SAFETY: class 4 is ProcessPowerThrottling, whose information is a
            // PROCESS_POWER_THROTTLING_STATE of that size; the pseudo-handle
            // needs no closing. A failure (older Windows) leaves things as they were.
            unsafe {
                SetProcessInformation(GetCurrentProcess(), 4, &state as *const PowerThrottlingState as *const _,
                    std::mem::size_of::<PowerThrottlingState>() as u32);
            }
        });
    }
}

/// Sets flush-to-zero and denormals-are-zero for this thread's SSE/AVX
/// arithmetic. A subnormal operand or result costs a microcode assist on
/// x86, ~18x an ordinary multiply-add (tests/cpu_bench.rs, exp_cost); a
/// block's tiny scale times a tiny activation scale can reach one. Anything
/// that small is far below the int8 rounding already in the products.
pub fn flush_denormals() {
    #[cfg(target_arch = "x86_64")]
    {
        let mut csr: u32 = 0;
        // SAFETY: stmxcsr/ldmxcsr only read and write this thread's MXCSR;
        // bits 15 (FTZ) and 6 (DAZ) change no exception masks.
        unsafe {
            std::arch::asm!("stmxcsr [{p}]", p = in(reg) &mut csr, options(nostack));
            csr |= 0x8040;
            std::arch::asm!("ldmxcsr [{p}]", p = in(reg) &csr, options(nostack));
        }
    }
}

fn worker(shared: &Shared, id: usize) {
    flush_denormals();
    let (open, inside) = (&shared.open.0, &shared.inside[id].0);
    let mut seen = 0u64;
    loop {
        // Awake for a while, then asleep until the next job.
        let start = std::time::Instant::now();
        let none = |n: u64| n == 0 || n == seen;
        let mut number = open.load(Ordering::Acquire);
        while none(number) {
            if start.elapsed() > spin() && !hot() {
                let g = shared.sleep.lock().unwrap_or_else(|e| e.into_inner());
                shared.sleepers.fetch_add(1, Ordering::SeqCst);
                if none(open.load(Ordering::SeqCst)) && !hot() {
                    let _g = shared.wake.wait_timeout(g, std::time::Duration::from_millis(50));
                }
                shared.sleepers.fetch_sub(1, Ordering::SeqCst);
            } else {
                wait_for_write(open, 50_000, || none(open.load(Ordering::Acquire)));
            }
            number = open.load(Ordering::Acquire);
        }
        seen = number;
        // Inside first, then a second look: a caller closing the job either
        // is seen here or sees this thread inside and waits for it.
        inside.store(true, Ordering::SeqCst);
        if open.load(Ordering::SeqCst) == number {
            // SAFETY: the job is open and stays until this thread is out; its
            // cell was written before `open`.
            if let Some(job) = unsafe { &*shared.job.0.get() } {
                // SAFETY: the closure outlives the job (see Shared).
                let f = unsafe { &*job.f };
                f(&Chunks { next: &shared.next.0, n: job.n, thread: id + 1 });
            }
        }
        inside.store(false, Ordering::Release);
    }
}

/// The process's CPU matmul threads: AIRUN_CPU_THREADS, else one per logical
/// core (on a 13700, 8 P-cores x 2 + 8 E-cores).
pub fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        let all = std::thread::available_parallelism().map_or(4, |n| n.get());
        let n = std::env::var("AIRUN_CPU_THREADS").ok().and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| match DEFAULT_THREADS.load(Ordering::Relaxed) {
                0 => all,
                d => d.min(all),
            });
        Pool::new(n.max(1))
    })
}

static POOL: OnceLock<Pool> = OnceLock::new();

/// The pool's size when AIRUN_CPU_THREADS is not set, if set before the pool
/// first runs (0: one per logical core).
static DEFAULT_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Sizes the pool for work that spins between short jobs (moe_cpu.rs): a
/// thread per logical core, all spinning, left none to the thread driving
/// the GPU or to the rest of the machine, and a preempted worker holds up
/// the whole job.
pub fn set_default_threads(n: usize) {
    DEFAULT_THREADS.store(n, Ordering::Relaxed);
}

/// Whether some layer's matmuls run here (set once at load); the runtime then
/// issues those passes without CUDA graphs, which cannot hold host work.
static IN_USE: AtomicBool = AtomicBool::new(false);

pub fn set_in_use() {
    IN_USE.store(true, Ordering::Relaxed);
}

pub fn in_use() -> bool {
    IN_USE.load(Ordering::Relaxed)
}

/// Whether the forward pass under way multiplies the RAM layers here: one of
/// at most AIRUN_CPU_MAX_TOKENS (64) tokens. A longer one (a prompt chunk)
/// copies them into VRAM as before: the CPU kernel is compute-bound at many
/// tokens, while the copy costs the same for any batch -- on PCIe 3.0 x1 the
/// 27B's 47 RAM layers break even at ~150 tokens.
static PASS: AtomicBool = AtomicBool::new(false);

pub fn set_pass(n_tokens: usize) {
    static MAX: OnceLock<usize> = OnceLock::new();
    let max = *MAX.get_or_init(|| std::env::var("AIRUN_CPU_MAX_TOKENS").ok()
        .and_then(|v| v.trim().parse().ok()).unwrap_or(64));
    PASS.store(in_use() && n_tokens <= max, Ordering::Relaxed);
}

pub fn pass_on_cpu() -> bool {
    PASS.load(Ordering::Relaxed) && !RESIDENT.load(Ordering::Relaxed)
}

/// Whether the layer running now is a RAM layer whose weights are already in
/// its GPU's staging VRAM (the last one a prompt chunk copied there): it then
/// runs on the GPU even in a CPU pass. The staging buffer would otherwise sit
/// idle while decoding.
static RESIDENT: AtomicBool = AtomicBool::new(false);

pub fn set_layer_resident(resident: bool) {
    RESIDENT.store(resident, Ordering::Relaxed);
}

// --- activations ---------------------------------------------------------------

/// `x` (n_tokens x k floats) as int8 per 32 values with one f32 scale each,
/// as the GPU's quantize_act does.
fn quantize(x: &[f32], q: &mut Vec<i8>, d: &mut Vec<f32>) {
    quantize_sums(x, q, d, None);
}

/// [`quantize`], plus each block's sum of int8 values in `sums`: what the
/// K-quants' per-block minimum multiplies.
fn quantize_sums(x: &[f32], q: &mut Vec<i8>, d: &mut Vec<f32>, mut sums: Option<&mut Vec<i32>>) {
    q.resize(x.len(), 0);
    d.resize(x.len() / 32, 0.0);
    if let Some(s) = sums.as_deref_mut() {
        s.resize(x.len() / 32, 0);
    }
    for (b, (xs, qs)) in x.chunks_exact(32).zip(q.chunks_exact_mut(32)).enumerate() {
        let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = amax / 127.0;
        d[b] = scale;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut sum = 0i32;
        for (o, v) in qs.iter_mut().zip(xs) {
            *o = (v * inv).round() as i8;
            sum += i32::from(*o);
        }
        if let Some(s) = sums.as_deref_mut() {
            s[b] = sum;
        }
    }
}

/// One token's activations as the AVX2 row kernels read them: its int8
/// values, each 32's scale, and that scale times their int8 sum (what the
/// K-quants' per-block minimums multiply).
#[derive(Clone, Copy)]
struct Tok {
    q: *const i8,
    d: *const f32,
    ds: *const f32,
}

impl Tok {
    /// Token `t` of activations `k` values apart.
    fn at(q: &[i8], d: &[f32], ds: &[f32], k: usize, t: usize) -> Tok {
        let (q, d, ds) = (&q[t * k..(t + 1) * k], &d[t * k / 32..(t + 1) * k / 32], &ds[t * k / 32..(t + 1) * k / 32]);
        Tok { q: q.as_ptr(), d: d.as_ptr(), ds: ds.as_ptr() }
    }

    /// Tokens `t0..t0 + m` (m <= 4), the last one repeated past `m`.
    fn four(q: &[i8], d: &[f32], ds: &[f32], k: usize, t0: usize, m: usize) -> [Tok; 4] {
        std::array::from_fn(|i| Tok::at(q, d, ds, k, t0 + i.min(m - 1)))
    }
}

/// How far ahead of the block in use the kernels prefetch, in bytes.
fn prefetch_distance() -> usize {
    static D: OnceLock<usize> = OnceLock::new();
    *D.get_or_init(|| std::env::var("AIRUN_CPU_PREFETCH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Whether the AVX2 integer kernels can run here. Every CPU with AVX2 has FMA
/// and F16C too; the kernels use all three.
fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether the experts' AVX-VNNI kernels can run here; AIRUN_NO_VNNI=1 keeps
/// the AVX2 ones.
fn has_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| has_avx2() && vnni::detected()
            && !std::env::var("AIRUN_NO_VNNI").is_ok_and(|v| v.trim() != "0"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The ggml block types with an AVX2 integer kernel here, and their
/// elements per block.
fn int_kernel(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => Some(256),
        GgmlType::IQ4_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::IQ3_S => Some(256),
        GgmlType::Q8_0 | GgmlType::IQ4_NL => Some(32),
        GgmlType::Q2_0 => Some(64),
        _ => None,
    }
}


/// The eight signs of each 7-bit IQ sign code (the eighth is the parity, as
/// ksigns_iq2xs), as +1/-1 bytes for `_mm256_sign_epi8`.
fn ksigns64() -> &'static [u64; 128] {
    static T: OnceLock<[u64; 128]> = OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| {
        let s = airun_gguf::dequant::ksigns_iq2xs(i as u8);
        (0..8).fold(0u64, |acc, j| acc | (if s >> j & 1 == 1 { 0xFFu64 } else { 0x01 }) << (8 * j))
    }))
}

thread_local! {
    static ROW: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// AIRUN_CPU_STATS=1: every 1000 matmuls, the time spent in them and the
/// weight bytes they read, so a slow decode shows whether the CPU kernels or
/// the round trips around them take the time.
struct Stats(Option<(std::time::Instant, u64)>);

static STAT_NS: AtomicU64 = AtomicU64::new(0);
static STAT_BYTES: AtomicU64 = AtomicU64::new(0);
static STAT_CALLS: AtomicU64 = AtomicU64::new(0);
static STAT_SINCE: Mutex<Option<std::time::Instant>> = Mutex::new(None);

impl Stats {
    fn start(bytes: usize) -> Self {
        static ON: OnceLock<bool> = OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("AIRUN_CPU_STATS").is_ok_and(|v| v == "1"));
        Stats(on.then(|| (std::time::Instant::now(), bytes as u64)))
    }
}

impl Drop for Stats {
    fn drop(&mut self) {
        let Some((t, bytes)) = self.0 else { return };
        let ns = STAT_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed) + t.elapsed().as_nanos() as u64;
        let b = STAT_BYTES.fetch_add(bytes, Ordering::Relaxed) + bytes;
        let calls = STAT_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        if calls % 1000 == 0 {
            let mut since = STAT_SINCE.lock().unwrap();
            let wall = since.map_or(0.0, |s| s.elapsed().as_secs_f64());
            *since = Some(std::time::Instant::now());
            eprintln!("cpu stats: {calls} matmuls, {:.0} ms in them ({:.1} GB/s), {:.0} ms wall since the last report",
                ns as f64 / 1e6, b as f64 / ns as f64, wall * 1e3);
            STAT_NS.store(0, Ordering::Relaxed);
            STAT_BYTES.store(0, Ordering::Relaxed);
        }
    }
}

struct Ptr<T>(*mut T);
// SAFETY: every chunk writes a disjoint set of output elements.
unsafe impl<T> Send for Ptr<T> {}
unsafe impl<T> Sync for Ptr<T> {}

/// `y[t][r] = sum_i w[r][i] * x[t][i]` for `rows` rows of `row_bytes` bytes of
/// type `ty` (`k` elements each) against `n` tokens, all on the CPU threads.
pub fn matvec(ty: GgmlType, w: &[u8], row_bytes: usize, k: usize, rows: usize, x: &[f32], n: usize,
              y: &mut [f32]) -> Result<()> {
    if x.len() < n * k || y.len() < n * rows || w.len() < rows * row_bytes {
        return Err(CoreError::Other("a CPU matmul got buffers smaller than its shape; this is a bug".into()));
    }
    let _stats = Stats::start(rows * row_bytes);
    let out = Ptr(y.as_mut_ptr());
    let out = &out;
    // Rows per chunk: enough work per grab, enough chunks to balance cores.
    const CHUNK: usize = 32;
    let chunks = rows.div_ceil(CHUNK);
    match ty {
        GgmlType::NVFP4 if k % 64 == 0 => {
            let mut q = Vec::new();
            let mut d = Vec::new();
            quantize(&x[..n * k], &mut q, &mut d);
            let (q, d) = (&q, &d);
            run_sized(chunks, rows * row_bytes, &|c| {
                for r in c * CHUNK..((c + 1) * CHUNK).min(rows) {
                    let wr = &w[r * row_bytes..(r + 1) * row_bytes];
                    nvfp4_row(wr, k, q, d, n, |t, v| {
                        // SAFETY: (t, r) belongs to this chunk's rows only.
                        unsafe { *out.0.add(t * rows + r) = v };
                    });
                }
            });
        }
        // K-quants and Q8_0, the bulk of a GGUF Q4_K_M/Q5_K_M/Q6_K/Q8_0:
        // decoded to small integers in registers and multiplied as int8, like
        // the NVFP4 kernel. The generic path below dequantized every row to
        // f32 first and ran ~30x slower (Qwen3.6-27B Q4_K_M, 7.5 GB in RAM,
        // on an i7-13700: 0.2 tok/s).
        _ if int_kernel(ty).is_some_and(|e| k % e == 0) && has_avx2() => {
            let mut q = Vec::new();
            let mut d = Vec::new();
            let mut sums = Vec::new();
            quantize_sums(&x[..n * k], &mut q, &mut d, Some(&mut sums));
            // Each activation block's scale times its int8 sum: what the
            // K-quants' minimums multiply.
            let dsum: Vec<f32> = d.iter().zip(&sums).map(|(&s, &v)| s * v as f32).collect();
            let (q, d, dsum) = (&q, &d, &dsum);
            run_sized(chunks, rows * row_bytes, &|c| {
                for r in c * CHUNK..((c + 1) * CHUNK).min(rows) {
                    let wr = &w[r * row_bytes..(r + 1) * row_bytes];
                    let mut t0 = 0;
                    while t0 < n {
                        let m = (n - t0).min(4);
                        let v = int_row(ty, wr, k, &Tok::four(q, d, dsum, k, t0, m), m);
                        for (i, &val) in v.iter().enumerate().take(m) {
                            // SAFETY: (t, r) belongs to this chunk's rows only.
                            unsafe { *out.0.add((t0 + i) * rows + r) = val };
                        }
                        t0 += m;
                    }
                }
            });
        }
        _ => {
            let elems = ty.layout().map_or(1, |l| l.elements as usize);
            if k % elems != 0 {
                return Err(CoreError::Other(format!("no CPU matmul for {ty} rows of {k}; run with AIRUN_RAM_ON_GPU=1")));
            }
            let failed = AtomicBool::new(false);
            run_sized(chunks, rows * row_bytes, &|c| {
                ROW.with(|row| {
                    let mut row = row.borrow_mut();
                    row.resize(k, 0.0);
                    for r in c * CHUNK..((c + 1) * CHUNK).min(rows) {
                        let wr = &w[r * row_bytes..(r + 1) * row_bytes];
                        if airun_gguf::dequant::dequantize(ty, wr, k, &mut row).is_err() {
                            failed.store(true, Ordering::Relaxed);
                            return;
                        }
                        for t in 0..n {
                            let v = dot_f32(&row, &x[t * k..(t + 1) * k]);
                            // SAFETY: (t, r) belongs to this chunk's rows only.
                            unsafe { *out.0.add(t * rows + r) = v };
                        }
                    }
                });
            });
            if failed.load(Ordering::Relaxed) {
                return Err(CoreError::Other(format!("could not decode {ty} weights on the CPU; run with AIRUN_RAM_ON_GPU=1")));
            }
        }
    }
    Ok(())
}

/// One row of an integer-kernel type against the first `m` (1..=4) tokens of
/// `x`, lane i holding token i, with the AVX2 kernels. The caller checked
/// [`has_avx2`], that `k` is a whole number of blocks and that each token
/// holds `k` values.
fn int_row(ty: GgmlType, w: &[u8], k: usize, x: &[Tok; 4], m: usize) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the caller checked AVX2, FMA and F16C; `w` holds one row of k
    // elements, the tokens k values each.
    unsafe {
        match ty {
            GgmlType::Q4_K => avx2::q4k_row4(w, k, x, m),
            GgmlType::Q5_K => avx2::q5k_row4(w, k, x, m),
            GgmlType::NVFP4 => avx2::nvfp4_row4(w, k, x, m),
            GgmlType::IQ4_NL => avx2::iq4nl_row4(w, k, x, m),
            GgmlType::IQ4_XS => avx2::iq4xs_row4(w, k, x, m),
            GgmlType::IQ2_S => avx2::iq2s_row4(w, k, x, m),
            GgmlType::IQ3_XXS => avx2::iq3xxs_row4(w, k, x, m),
            GgmlType::IQ3_S => avx2::iq3s_row4(w, k, x, m),
            GgmlType::Q2_0 => avx2::q2_0_row4(w, k, x, m),
            GgmlType::Q6_K => avx2::q6k_row4(w, k, x, m),
            _ => avx2::q8_0_row4(w, k, x, m),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ty, w, k, x, m);
        [0.0; 4]
    }
}

/// Types [`moe_experts`] multiplies.
pub fn moe_expert_type(ty: GgmlType) -> bool {
    has_avx2() && moe_block(ty).is_some()
}

/// The values [`int_row`] takes a row of `ty` in whole multiples of.
fn moe_block(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::NVFP4 => Some(64),
        GgmlType::IQ4_NL | GgmlType::IQ4_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::Q2_0
        | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q8_0 => int_kernel(ty),
        _ => None,
    }
}

/// Each 32-value block's scale times the sum of its int8 values: what the
/// K-quants' per-block minimums multiply.
fn block_sums(q: &[i8], d: &[f32], out: &mut [f32]) {
    for ((o, qs), &dv) in out.iter_mut().zip(q.chunks_exact(32)).zip(d) {
        *o = dv * qs.iter().map(|&v| i32::from(v)).sum::<i32>() as f32;
    }
}

/// One token through routed experts held in RAM, on the CPU threads:
/// `y = sum_j w_j * down_j(silu(gate_j x) * up_j x)`, expert j being
/// `(gate, up, down, w_j)`. [`moe_experts_tokens`] with one token.
pub fn moe_experts(gty: GgmlType, dty: GgmlType, experts: &[(&[u8], &[u8], &[u8], f32)], x: &[f32], k: usize,
                   ff: usize, y: &mut [f32]) -> Result<()> {
    let set: Vec<(&[u8], &[u8], &[u8])> = experts.iter().map(|e| (e.0, e.1, e.2)).collect();
    let pairs: Vec<(usize, usize, f32)> = experts.iter().enumerate().map(|(j, e)| (j, 0, e.3)).collect();
    moe_experts_tokens(gty, dty, &set, &pairs, x, 1, k, ff, y)
}

/// A pass's tokens through routed experts held in RAM, on the CPU threads:
/// `y[t] = sum over the pairs (j, t, w) of w * down_j(silu(gate_j x[t]) *
/// up_j x[t])` for the `n_tok` rows of `x` and `y` (k floats each). Expert j
/// is `(gate, up, down)`: gate and up `ff` rows of `k` (type `gty`), down `k`
/// rows of `ff` (type `dty`). Each expert's rows are read once for all the
/// tokens routed to it, up to four at a time, and all the experts' rows go to
/// the pool as one job, so the threads stream every expert's weights at once;
/// one 512-row expert matrix alone is too little work to spread.
#[allow(clippy::too_many_arguments)]
pub fn moe_experts_tokens(gty: GgmlType, dty: GgmlType, experts: &[(&[u8], &[u8], &[u8])],
                          pairs: &[(usize, usize, f32)], x: &[f32], n_tok: usize, k: usize, ff: usize,
                          y: &mut [f32]) -> Result<()> {
    moe_experts_scaled(gty, dty, experts, pairs, x, n_tok, k, ff, None, y)
}

/// The row kernels one of an expert's matrices goes through.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kernel {
    Avx2,
    Vnni,
}

/// The most rows one [`Rows::mul`] takes.
const RUN: usize = 32;

/// The rows of one of an expert's matrices: their type, weights each and
/// bytes apart, and the kernels that multiply them.
#[derive(Clone, Copy)]
struct Rows {
    kernel: Kernel,
    ty: GgmlType,
    k: usize,
    stride: usize,
}

impl Rows {
    /// None when no kernel takes such rows. `vnni`: whether the AVX-VNNI ones
    /// may be used where they apply.
    fn new(ty: GgmlType, k: usize, vnni: bool) -> Option<Rows> {
        let block = moe_block(ty)?;
        if !has_avx2() || k == 0 || k % block != 0 || k % 32 != 0 {
            return None;
        }
        let stride = ty.layout().map(|l| k / l.elements as usize * l.bytes as usize)?;
        // 256 weights a step; the types of smaller blocks can end on half a one.
        let steps = match ty {
            GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS => k % 256 == 0,
            GgmlType::IQ4_NL | GgmlType::Q2_0 => k % 128 == 0,
            _ => false,
        };
        Some(Rows { kernel: if vnni && steps { Kernel::Vnni } else { Kernel::Avx2 }, ty, k, stride })
    }

    /// The [`Group`]s one token's activations take, whichever the kernels.
    fn groups(&self) -> usize {
        self.k.div_ceil(256)
    }

    /// One token's `x` (k values) as the kernels read it.
    fn pack(&self, x: &[f32], out: &mut [Group]) {
        assert!(x.len() == self.k && out.len() == self.groups());
        match self.kernel {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `new` checked AVX-VNNI (with AVX2) and that k is a
            // multiple of 128; `out` holds k's groups.
            Kernel::Vnni => unsafe { vnni::pack(self.ty, x, out.as_mut_ptr()) },
            _ => {
                let (k, b) = (self.k, self.k / 32);
                let at = out.as_mut_ptr() as *mut u8;
                // SAFETY: the groups hold 1.25 k bytes: k int8 values, then
                // k / 32 scales and k / 32 scaled sums of 4 bytes, both at
                // multiples of 4 (k is one of 32).
                let (q, d, ds) = unsafe {
                    (std::slice::from_raw_parts_mut(at as *mut i8, k),
                     std::slice::from_raw_parts_mut(at.add(k) as *mut f32, b),
                     std::slice::from_raw_parts_mut(at.add(k + 4 * b) as *mut f32, b))
                };
                quantize_into(x, q, d);
                block_sums(q, d, ds);
            }
        }
    }

    /// The bytes of `n` rows of the matrix `w` from row `r0` on.
    fn cut<'a>(&self, w: &'a [u8], r0: usize, n: usize) -> &'a [u8] {
        &w[r0 * self.stride..(r0 + n) * self.stride]
    }

    /// The rows `w` (at most RUN, as [`Self::cut`] gives them) against the
    /// first `m` (1..=4) tokens' packed activations: `out[t][r]`. `ahead`: the
    /// weights this thread multiplies next, brought into its L2 cache as these
    /// go by.
    fn mul(&self, w: &[u8], ahead: &[u8], x: &[*const Group; 4], m: usize, out: &mut [[f32; RUN]; 4]) {
        let n = w.len() / self.stride;
        match self.kernel {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `new` checked AVX-VNNI and k; `w` holds n rows and the
            // tokens' groups were packed by `pack` for the same type and k.
            Kernel::Vnni => unsafe { vnni::rows(self.ty, w.as_ptr(), self.stride, n, self.k, ahead, x, m, out) },
            _ => {
                let k = self.k;
                let x = x.map(|p| {
                    let q = p as *const i8;
                    Tok { q, d: q.wrapping_add(k) as *const f32, ds: q.wrapping_add(k + k / 8) as *const f32 }
                });
                for (r, wr) in w.chunks_exact(self.stride).enumerate() {
                    fetch(ahead, r * self.stride, self.stride);
                    let v = int_row(self.ty, wr, k, &x, m);
                    for t in 0..m {
                        out[t][r] = v[t];
                    }
                }
            }
        }
    }
}

/// Asks for bytes `at..at + n` of `w`, as far as it has them, in this core's
/// L2 cache.
#[inline(always)]
fn fetch(w: &[u8], at: usize, n: usize) {
    #[cfg(target_arch = "x86_64")]
    for line in w.get(at..(at + n).min(w.len())).unwrap_or(&[]).chunks(64) {
        // SAFETY: a prefetch reads nothing the program can see.
        unsafe {
            use std::arch::x86_64::*;
            _mm_prefetch::<_MM_HINT_T1>(line.as_ptr() as *const i8);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (w, at, n);
}

/// [`moe_experts_tokens`] with the scales that go in before the SwiGLU:
/// `(gate, up)` multiplies expert j's gate rows by `gate[j]` and every up row
/// by `up`, as the GPU's expert kernels apply a ModelOpt export's scales
/// (`silu(g * gate[j]) * (u * up)`); the rest are on the pair weights.
#[allow(clippy::too_many_arguments)]
pub fn moe_experts_scaled(gty: GgmlType, dty: GgmlType, experts: &[(&[u8], &[u8], &[u8])],
                          pairs: &[(usize, usize, f32)], x: &[f32], n_tok: usize, k: usize, ff: usize,
                          scales: Option<(&[f32], f32)>, y: &mut [f32]) -> Result<()> {
    experts_with(has_vnni(), gty, dty, experts, pairs, x, n_tok, k, ff, scales, y)
}

/// [`moe_experts_scaled`] with the choice of kernels to the caller: `vnni`
/// only on a CPU that has it.
#[allow(clippy::too_many_arguments)]
fn experts_with(vnni: bool, gty: GgmlType, dty: GgmlType, experts: &[(&[u8], &[u8], &[u8])],
                pairs: &[(usize, usize, f32)], x: &[f32], n_tok: usize, k: usize, ff: usize,
                scales: Option<(&[f32], f32)>, y: &mut [f32]) -> Result<()> {
    if !moe_expert_type(gty) || !moe_expert_type(dty) {
        return Err(CoreError::Other(format!("no CPU expert kernel for {gty}/{dty}; set AIRUN_MOE_CPU=0")));
    }
    let (Some(gr), Some(dr)) = (Rows::new(gty, k, vnni), Rows::new(dty, ff, vnni)) else {
        return Err(CoreError::Other(format!("CPU experts cannot take {gty}/{dty} at {k} x {ff}; set AIRUN_MOE_CPU=0")));
    };
    if x.len() < n_tok * k || y.len() < n_tok * k {
        return Err(CoreError::Other("a CPU expert request got buffers smaller than its tokens; this is a bug".into()));
    }
    if experts.iter().any(|e| e.0.len() < ff * gr.stride || e.1.len() < ff * gr.stride || e.2.len() < k * dr.stride) {
        return Err(CoreError::Other("a CPU expert is smaller than its shape; this is a bug".into()));
    }
    let n = experts.len();
    if pairs.iter().any(|&(j, t, _)| j >= n || t >= n_tok) {
        return Err(CoreError::Other("a CPU expert request names an expert or a token it does not hold; this is a bug".into()));
    }
    if scales.is_some_and(|(g, _)| g.len() < n) {
        return Err(CoreError::Other("a CPU expert request has fewer gate scales than experts; this is a bug".into()));
    }
    if pairs.is_empty() {
        y[..n_tok * k].fill(0.0);
        return Ok(());
    }
    // The pairs grouped by expert (tokens in order within one): expert j's
    // are order[starts[j]..starts[j + 1]]; `used` the experts with any.
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    order.sort_by_key(|&i| pairs[i].0);
    let mut starts = vec![0usize; n + 1];
    for &(j, _, _) in pairs {
        starts[j + 1] += 1;
    }
    for j in 0..n {
        starts[j + 1] += starts[j];
    }
    let used: Vec<usize> = (0..n).filter(|&j| starts[j + 1] > starts[j]).collect();
    // The tokens with a pair: only their rows are read.
    let mut has_pair = vec![false; n_tok];
    pairs.iter().for_each(|p| has_pair[p.1] = true);
    let toks: Vec<usize> = (0..n_tok).filter(|&t| has_pair[t]).collect();
    let (nu, np) = (used.len(), pairs.len());
    // The calling thread takes chunks too (the pool's workers already flush).
    flush_denormals();
    let _stats = Stats::start(nu * (2 * ff * gr.stride + k * dr.stride));
    // The buffers below are this thread's, kept between calls: a prompt
    // batch's request has thousands of pairs, and fresh zeroed allocations
    // of that size cost their page faults every layer. Every element a call
    // reads it has written first.
    let mut sc = MOE_SCRATCH.with(|c| c.take());
    let (gx, gh) = (gr.groups(), dr.groups());
    grow(&mut sc.x, n_tok * gx, ZERO_GROUP);
    grow(&mut sc.h, np * ff.div_ceil(16), Line([0.0; 16]));
    grow(&mut sc.hq, np * gh, ZERO_GROUP);
    let hs = ff.div_ceil(16) * 16;

    // One pool job in three stretches of chunks: the tokens' rows to int8,
    // the experts' gate and up rows (GU of one expert each), then the output
    // rows (`dn` of them each, through every expert's down). The pool hands
    // chunks out in order, so a stretch starts once the one before is all
    // taken, and a chunk waits only for what it reads: the activations, or the
    // h of the expert it has come to, which the thread that finishes the
    // expert's last gate/up chunk quantizes and publishes. Separate jobs left
    // threads idle at the barrier between them and paid the dispatch each
    // time, a few hundred microseconds apart, 48 times a token.
    const GU: usize = 16;
    let per = ff.div_ceil(GU);
    // A down chunk is about as many bytes as a gate/up one, so the last ones
    // of a request with many experts do not leave the other threads waiting;
    // going through all the experts, it holds the finished sums of its output
    // rows, in the experts' order whatever the thread.
    const DOWN_BYTES: usize = 28 << 10;
    let dn = (DOWN_BYTES / (nu * dr.stride)).clamp(8, RUN) / 8 * 8;
    let downs = k.div_ceil(dn);
    let nx = toks.len();
    let x_left = AtomicUsize::new(nx);
    let left: Vec<AtomicUsize> = (0..nu).map(|_| AtomicUsize::new(per)).collect();
    let ready: Vec<AtomicBool> = (0..nu).map(|_| AtomicBool::new(false)).collect();
    // The weights chunk `c` reads, piece `i` of them: a gate/up chunk's gate
    // rows, then its up rows; a down chunk's rows of each expert in turn.
    let piece = |c: usize, i: usize| -> &[u8] {
        if c < nx {
            &[]
        } else if c < nx + nu * per {
            let (e, r0) = (&experts[used[(c - nx) / per]], (c - nx) % per * GU);
            match i {
                0 => gr.cut(e.0, r0, GU.min(ff - r0)),
                1 => gr.cut(e.1, r0, GU.min(ff - r0)),
                _ => &[],
            }
        } else {
            let r0 = (c - nx - nu * per) * dn;
            used.get(i).map_or(&[], |&j| dr.cut(experts[j].2, r0, dn.min(k - r0)))
        }
    };
    // Waits until `done`, bringing in the weights of chunk `c` from piece `i`
    // on meanwhile.
    let wait = |c: usize, i: usize, done: &dyn Fn() -> bool| {
        let (mut i, mut at) = (i, 0);
        while !done() {
            let w = piece(c, i);
            if at < w.len() {
                fetch(w, at, 256);
                at += 256;
            } else if i + 1 < nu.max(2) {
                (i, at) = (i + 1, 0);
            } else {
                std::hint::spin_loop();
            }
        }
    };
    {
        let (xp, hp, hqp, yp) = (Ptr(sc.x.as_mut_ptr()), Ptr(sc.h.as_mut_ptr() as *mut f32), Ptr(sc.hq.as_mut_ptr()),
            Ptr(y.as_mut_ptr()));
        let (xp, hp, hqp, yp) = (&xp, &hp, &hqp, &yp);
        let pack_x = |c: usize| {
            let t = toks[c];
            // SAFETY: token t's groups are this chunk's until it counts itself
            // off in x_left.
            gr.pack(&x[t * k..(t + 1) * k], unsafe { std::slice::from_raw_parts_mut(xp.0.add(t * gx), gx) });
            x_left.fetch_sub(1, Ordering::Release);
        };
        let gate_up = |c: usize, next: Option<usize>| {
            let (u, r0) = ((c - nx) / per, (c - nx) % per * GU);
            let rn = GU.min(ff - r0);
            let j = used[u];
            let (p0, p1) = (starts[j], starts[j + 1]);
            wait(c, 0, &|| x_left.load(Ordering::Acquire) == 0);
            let (mut g, mut v) = ([[0f32; RUN]; 4], [[0f32; RUN]; 4]);
            let (sg, su) = scales.map_or((1.0, 1.0), |(g, u)| (g[j], u));
            let mut p = p0;
            while p < p1 {
                let m = (p1 - p).min(4);
                let at: [*const Group; 4] = std::array::from_fn(|i| {
                    xp.0.wrapping_add(pairs[order[p + i.min(m - 1)]].1 * gx) as *const Group
                });
                let ahead = |i: usize| next.filter(|_| p == p0).map_or(&[][..], |n| piece(n, i));
                gr.mul(piece(c, 0), ahead(0), &at, m, &mut g);
                gr.mul(piece(c, 1), ahead(1), &at, m, &mut v);
                for i in 0..m {
                    for r in 0..rn {
                        let (a, b) = (g[i][r] * sg, v[i][r] * su);
                        // SAFETY: (pair, r) belongs to this chunk only.
                        unsafe { *hp.0.add((p + i) * hs + r0 + r) = a / (1.0 + (-a).exp()) * b };
                    }
                }
                p += m;
            }
            if left[u].fetch_sub(1, Ordering::AcqRel) == 1 {
                for p in p0..p1 {
                    // SAFETY: every chunk of expert j has written its rows
                    // (the AcqRel count orders them before this), and only
                    // this thread touches its pairs' groups until `ready`.
                    let (h, q) = unsafe {
                        (std::slice::from_raw_parts(hp.0.add(p * hs) as *const f32, ff),
                         std::slice::from_raw_parts_mut(hqp.0.add(p * gh), gh))
                    };
                    dr.pack(h, q);
                }
                ready[u].store(true, Ordering::Release);
            }
        };
        let down = |c: usize, next: Option<usize>, sum: &mut Vec<f32>| {
            let r0 = (c - nx - nu * per) * dn;
            let rn = dn.min(k - r0);
            sum.clear();
            sum.resize(n_tok * dn, 0.0);
            let mut v = [[0f32; RUN]; 4];
            for (u, &j) in used.iter().enumerate() {
                let (p0, p1) = (starts[j], starts[j + 1]);
                wait(c, u, &|| ready[u].load(Ordering::Acquire));
                let mut p = p0;
                while p < p1 {
                    let m = (p1 - p).min(4);
                    let at: [*const Group; 4] =
                        std::array::from_fn(|i| hqp.0.wrapping_add((p + i.min(m - 1)) * gh) as *const Group);
                    let ahead = next.filter(|_| p == p0).map_or(&[][..], |n| piece(n, u));
                    dr.mul(piece(c, u), ahead, &at, m, &mut v);
                    for i in 0..m {
                        let (_, t, w) = pairs[order[p + i]];
                        for (o, a) in sum[t * dn..t * dn + rn].iter_mut().zip(&v[i]) {
                            *o += w * a;
                        }
                    }
                    p += m;
                }
            }
            for t in 0..n_tok {
                // SAFETY: rows r0..r0 + rn of every token belong to this
                // chunk only.
                unsafe { std::ptr::copy_nonoverlapping(sum.as_ptr().add(t * dn), yp.0.add(t * k + r0), rn) };
            }
        };
        let threads = pool().threads();
        pool().run_chunks(nx + nu * per + downs, &|chunks| {
            OUT.with(|sum| {
                let sum = &mut *sum.borrow_mut();
                let mut chunk = chunks.take();
                while let Some(c) = chunk {
                    let next = chunks.take_ahead(threads);
                    if c < nx {
                        pack_x(c);
                    } else if c < nx + nu * per {
                        gate_up(c, next);
                    } else {
                        down(c, next, sum);
                    }
                    chunk = next.or_else(|| chunks.take());
                }
            });
        });
    }
    // The scratch stays for this thread's next call, unless it grew past
    // MOE_SCRATCH_KEEP: an unusually large request's buffers go back to the
    // system rather than stay with the thread for good.
    const MOE_SCRATCH_KEEP: usize = 64 << 20;
    if std::mem::size_of::<Group>() * (sc.x.capacity() + sc.hq.capacity()) + 64 * sc.h.capacity() <= MOE_SCRATCH_KEEP {
        MOE_SCRATCH.with(|c| c.set(sc));
    }
    Ok(())
}

/// A cache line of floats: threads write whole lines of a buffer of these.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f32; 16]);

const ZERO_GROUP: Group = Group { q: [[0; 32]; 8], d: [0.0; 8], bias: [0; 8], halves: [[0; 8]; 2] };

fn grow<T: Copy>(v: &mut Vec<T>, n: usize, zero: T) {
    if v.len() < n {
        v.resize(n, zero);
    }
}

/// The scratch of [`moe_experts_scaled`], kept per calling thread.
#[derive(Default)]
struct MoeScratch {
    /// The tokens' activations, packed for the gate and up rows.
    x: Vec<Group>,
    /// Each pair's SwiGLU output, then packed for the down rows.
    h: Vec<Line>,
    hq: Vec<Group>,
}

thread_local! {
    static MOE_SCRATCH: std::cell::Cell<MoeScratch> = std::cell::Cell::new(MoeScratch::default());
    /// A down chunk's output rows, on the thread that runs it.
    static OUT: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// [`quantize`] into slices the caller sized (x.len() values, x.len() / 32
/// scales). With AVX2 the rounding is to nearest even (the GPU's
/// __float2int_rn) instead of away from zero; they differ only on exact ties.
/// A layer's 2560-value input took ~13 us of scalar roundf calls per CPU
/// expert request, on the critical path.
fn quantize_into(x: &[f32], q: &mut [i8], d: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 was detected; the slices hold whole groups of 32.
        unsafe { avx2::quantize32(x, q, d) };
        return;
    }
    for ((xs, qs), dv) in x.chunks_exact(32).zip(q.chunks_exact_mut(32)).zip(d.iter_mut()) {
        let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = amax / 127.0;
        *dv = scale;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for (o, v) in qs.iter_mut().zip(xs) {
            *o = (v * inv).round() as i8;
        }
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // Eight partial sums: auto-vectorizes and keeps the f32 error near the
    // GPU's tree reduction.
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] = x[i].mul_add(y[i], acc[i]);
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

// --- NVFP4 ----------------------------------------------------------------------

/// UE4M3 sub-block scales, all 256 codes.
fn ue4m3_table() -> &'static [f32; 256] {
    static T: OnceLock<[f32; 256]> = OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| airun_gguf::dequant::ue4m3_to_f32(i as u8)))
}

/// One NVFP4 row (64-element blocks of 4 UE4M3 scales and 32 bytes of
/// nibbles; run s of 16 takes bytes s*8.., low nibbles first) against every
/// token's int8 activations; `emit(t, value)` for each token.
fn nvfp4_row(w: &[u8], k: usize, q: &[i8], d: &[f32], n: usize, mut emit: impl FnMut(usize, f32)) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // Tokens four at a time: each block's weights decoded once for them.
            let mut t0 = 0;
            while t0 < n {
                let m = (n - t0).min(4);
                // SAFETY: AVX2 and FMA were just detected; NVFP4 has no
                // minimums, so the sums go unread (`d` stands in).
                let v = unsafe { avx2::nvfp4_row4(w, k, &Tok::four(q, d, d, k, t0, m), m) };
                for (i, &val) in v.iter().enumerate().take(m) {
                    emit(t0 + i, val);
                }
                t0 += m;
            }
            return;
        }
    }
    let table = ue4m3_table();
    for t in 0..n {
        let (qt, dt) = (&q[t * k..(t + 1) * k], &d[t * k / 32..(t + 1) * k / 32]);
        let mut acc = 0f32;
        for (b, blk) in w.chunks_exact(36).take(k / 64).enumerate() {
            for s in 0..4 {
                let qs = &blk[4 + s * 8..4 + s * 8 + 8];
                let xs = &qt[b * 64 + s * 16..b * 64 + s * 16 + 16];
                let mut dot = 0i32;
                for i in 0..8 {
                    dot += i32::from(airun_gguf::dequant::KVALUES_MXFP4[usize::from(qs[i] & 0x0F)]) * i32::from(xs[i]);
                    dot += i32::from(airun_gguf::dequant::KVALUES_MXFP4[usize::from(qs[i] >> 4)]) * i32::from(xs[i + 8]);
                }
                acc += dot as f32 * table[usize::from(blk[s])] * dt[(b * 64 + s * 16) / 32];
            }
        }
        emit(t, acc);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
mod avx2 {
    use std::arch::x86_64::*;

    use super::Tok;

    /// Calls `$f::<M>` with M = `$m` (1..=4) as a constant: with a run-time
    /// token count the per-token accumulators (`acc[i]`, `i < m`) lived on
    /// the stack, each FMA waiting on the previous one's store, and four
    /// tokens cost 1.7x one instead of reading the weights once for all.
    macro_rules! by_m {
        ($m:expr, $f:ident $(::<$($g:tt),*>)? ($($a:expr),*)) => {
            match $m {
                1 => $f::<$($($g,)*)? 1>($($a),*),
                2 => $f::<$($($g,)*)? 2>($($a),*),
                3 => $f::<$($($g,)*)? 3>($($a),*),
                _ => $f::<$($($g,)*)? 4>($($a),*),
            }
        };
    }
    pub(super) use by_m;

    /// `m` (<= 4) tokens of one NVFP4 row; see nvfp4_row.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn nvfp4_row4(w: &[u8], k: usize, x: &[Tok; 4], m: usize) -> [f32; 4] {
        by_m!(m, nvfp4_rows(w, k, x))
    }

    #[inline(always)]
    unsafe fn nvfp4_rows<const M: usize>(w: &[u8], k: usize, x: &[Tok; 4]) -> [f32; 4] {
        let table = super::ue4m3_table();
        let lut = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                   0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        let low = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); M];
        let blocks = k / 64;
        for b in 0..blocks {
            let blk = w.as_ptr().add(b * 36);
            if b % 2 == 0 {
                prefetch(blk, 72);
            }
            let s = [table[*blk as usize], table[*blk.add(1) as usize], table[*blk.add(2) as usize],
                     table[*blk.add(3) as usize]];
            // Two halves of 32: runs (0,1) then (2,3), each one activation block.
            for h in 0..2 {
                let raw = _mm_loadu_si128(blk.add(4 + h * 16) as *const __m128i);
                let lo = _mm_and_si128(raw, low);
                let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), low);
                // Lane 0: run 2h (its 8 low nibbles, then its 8 high ones);
                // lane 1: run 2h + 1.
                let idx = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
                let wv = _mm256_shuffle_epi8(lut, idx);
                let aw = _mm256_sign_epi8(wv, wv);
                let scale = _mm256_setr_m128(_mm_set1_ps(s[2 * h]), _mm_set1_ps(s[2 * h + 1]));
                let at = b * 64 + h * 32;
                for i in 0..M {
                    let xs = _mm256_sign_epi8(x[i].q32(at), wv);
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, xs), ones);
                    let dx = _mm256_set1_ps(*x[i].d.add(at / 32));
                    acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(scale, dx), acc[i]);
                }
            }
        }
        out4(&acc, &[0f32; M])
    }

    #[inline(always)]
    unsafe fn out4<const M: usize>(acc: &[__m256; M], sub: &[f32; M]) -> [f32; 4] {
        let mut out = [0f32; 4];
        for i in 0..M {
            out[i] = hsum(acc[i]) - sub[i];
        }
        out
    }

    /// Asks for the cache lines `PREFETCH` bytes past `p`, enough of them to
    /// cover `bytes` (one block's worth). Each thread streams its own rows,
    /// and the hardware prefetcher alone left the 1-token Q4_K matmul at 22.5
    /// GB/s of a ~27 GB/s DDR4 ceiling (i5-10400F): 26.3 with this. The
    /// address may run past the matrix; a prefetch never faults.
    #[inline(always)]
    pub(super) unsafe fn prefetch(p: *const u8, bytes: usize) {
        let at = p.wrapping_add(super::prefetch_distance());
        let mut o = 0;
        while o < bytes {
            _mm_prefetch::<_MM_HINT_T0>(at.wrapping_add(o) as *const i8);
            o += 64;
        }
    }

    #[inline(always)]
    pub(super) unsafe fn hsum(v: __m256) -> f32 {
        let s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1)
    }

    #[inline(always)]
    pub(super) unsafe fn f16_at(p: *const u8) -> f32 {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(std::ptr::read_unaligned(p as *const u16)))))
    }

    /// 32 unsigned weights (0..63) against 32 int8 activations: 8 i32 sums,
    /// lanes 0-3 over bytes 0-15 and lanes 4-7 over bytes 16-31.
    #[inline(always)]
    unsafe fn dot_u8(w: __m256i, x: __m256i) -> __m256i {
        _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1))
    }

    /// Same for signed weights (|w| <= 127).
    #[inline(always)]
    unsafe fn dot_i8(w: __m256i, x: __m256i) -> __m256i {
        dot_u8(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w))
    }

    impl Tok {
        /// The 32 int8 values from `at` on.
        #[inline(always)]
        unsafe fn q32(&self, at: usize) -> __m256i {
            _mm256_loadu_si256(self.q.add(at) as *const __m256i)
        }
    }

    /// Byte-wise right shift of a vector of bytes by `s` (0..8): AVX2 shifts
    /// only 16-bit lanes, so the caller masks each byte's own bits after.
    #[inline(always)]
    unsafe fn srl(v: __m256i, s: usize) -> __m256i {
        _mm256_srl_epi16(v, _mm_cvtsi32_si128(s as i32))
    }

    /// Q6_K's bit pair `s` of each qh byte, as bits 4-5.
    #[inline(always)]
    unsafe fn high2(qh: __m256i, s: usize, three: __m256i) -> __m256i {
        _mm256_slli_epi16(_mm256_and_si256(srl(qh, s), three), 4)
    }

    /// The eight 6-bit scales and minimums of a Q4_K/Q5_K super-block
    /// (ggml's get_scale_min_k4).
    #[inline(always)]
    unsafe fn k4_scales(s: *const u8) -> ([f32; 8], [f32; 8]) {
        let b = |i: usize| *s.add(i);
        let mut sc = [0f32; 8];
        let mut mn = [0f32; 8];
        for j in 0..8 {
            let (a, m) = if j < 4 {
                (b(j) & 63, b(j + 4) & 63)
            } else {
                ((b(j + 4) & 0x0F) | ((b(j - 4) >> 6) << 4), (b(j + 4) >> 4) | ((b(j) >> 6) << 4))
            };
            sc[j] = f32::from(a);
            mn[j] = f32::from(m);
        }
        (sc, mn)
    }

    /// Eight vectors of eight i32 sums to one vector whose lane j is the sum
    /// of all of `p[j]`'s lanes.
    #[inline(always)]
    unsafe fn reduce8(p: &[__m256i; 8]) -> __m256i {
        let a = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
        let b = _mm256_hadd_epi32(_mm256_hadd_epi32(p[4], p[5]), _mm256_hadd_epi32(p[6], p[7]));
        // a: [p0..p3 over lanes 0-3 | p0..p3 over lanes 4-7], b likewise.
        _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31))
    }

    /// Q4_K/Q5_K, M tokens of one row: 256-element super-blocks of d,
    /// dmin (f16), 12 bytes of 6-bit scales and minimums, Q5_K's 32 bytes of
    /// fifth bits, and 128 bytes of nibbles (each 32 bytes: sub-block 2j in
    /// the low nibbles, 2j+1 in the high ones, their fifth bits bit 2j and
    /// 2j+1 of qh). value = d*sc*q - dmin*mn, so the minimum's term is
    /// dmin*mn times the activation block's sum (`Tok::ds` = its scale times
    /// its int8 sum).
    ///
    /// Each token's eight sub-block dot products stay integers until the
    /// super-block's end, then one convert and two FMAs against the eight
    /// scales at once: converting and scaling every 32 values (scalar
    /// scale products, broadcasts, a scalar minimum chain) made four tokens
    /// compute-bound at 1.7x the time of one.
    #[inline(always)]
    unsafe fn k45_rows<const FIVE: bool, const M: usize>(w: &[u8], k: usize, x: &[Tok; 4]) -> [f32; 4] {
        let mask = _mm256_set1_epi8(0x0F);
        let one = _mm256_set1_epi8(1);
        let (bytes, nib) = if FIVE { (176, 48) } else { (144, 16) };
        let mut acc = [_mm256_setzero_ps(); M];
        for sb in 0..k / 256 {
            let b = w.as_ptr().add(sb * bytes);
            prefetch(b, bytes);
            let (dd, dmin) = (f16_at(b), f16_at(b.add(2)));
            let (sc, mn) = k4_scales(b.add(4));
            let scv = _mm256_mul_ps(_mm256_set1_ps(dd), _mm256_loadu_ps(sc.as_ptr()));
            let mnv = _mm256_mul_ps(_mm256_set1_ps(dmin), _mm256_loadu_ps(mn.as_ptr()));
            let qh = if FIVE { _mm256_loadu_si256(b.add(16) as *const __m256i) } else { _mm256_setzero_si256() };
            let mut wv = [_mm256_setzero_si256(); 8];
            for j in 0..4 {
                let raw = _mm256_loadu_si256(b.add(nib + j * 32) as *const __m256i);
                let mut lo = _mm256_and_si256(raw, mask);
                let mut hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
                if FIVE {
                    lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(srl(qh, 2 * j), one), 4));
                    hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(srl(qh, 2 * j + 1), one), 4));
                }
                wv[2 * j] = lo;
                wv[2 * j + 1] = hi;
            }
            for i in 0..M {
                let mut p = [_mm256_setzero_si256(); 8];
                for s in 0..8 {
                    p[s] = dot_u8(wv[s], x[i].q32(sb * 256 + s * 32));
                }
                let scale = _mm256_mul_ps(scv, _mm256_loadu_ps(x[i].d.add(sb * 8)));
                acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(reduce8(&p)), scale, acc[i]);
                acc[i] = _mm256_fnmadd_ps(mnv, _mm256_loadu_ps(x[i].ds.add(sb * 8)), acc[i]);
            }
        }
        out4(&acc, &[0f32; M])
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn q4k_row4(w: &[u8], k: usize, x: &[Tok; 4], m: usize) -> [f32; 4] {
        by_m!(m, k45_rows::<false>(w, k, x))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn q5k_row4(w: &[u8], k: usize, x: &[Tok; 4], m: usize) -> [f32; 4] {
        by_m!(m, k45_rows::<true>(w, k, x))
    }

    /// Q6_K: 210-byte super-blocks of 128 bytes of low nibbles (ql), 64 of
    /// high bit pairs (qh), 16 int8 scales (one per 16 values) and d (f16);
    /// value = d*sc*(q-32). In each 128-value half, ql[0..32]'s low nibbles
    /// are values 0..32, ql[32..64]'s 32..64, their high nibbles 64..96 and
    /// 96..128, with qh's bit pairs 0, 2, 4 and 6.
    ///
    /// The int8 scales go into the integer sum (`madd` by the scale instead
    /// of by 1: |q-32| * 127 * 2 * 127 fits i32 easily), so each 32 values
    /// carry only the activation's scale, applied once per super-block as in
    /// k45_rows.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn q6k_row4(w: &[u8], k: usize, x: &[Tok; 4], m: usize) -> [f32; 4] {
        by_m!(m, q6k_rows(w, k, x))
    }

    #[inline(always)]
    unsafe fn q6k_rows<const M: usize>(w: &[u8], k: usize, x: &[Tok; 4]) -> [f32; 4] {
        let mask = _mm256_set1_epi8(0x0F);
        let three = _mm256_set1_epi8(3);
        let bias = _mm256_set1_epi8(32);
        let mut acc = [_mm256_setzero_ps(); M];
        for sb in 0..k / 256 {
            let b = w.as_ptr().add(sb * 210);
            prefetch(b, 210);
            let dd = _mm256_set1_ps(f16_at(b.add(208)));
            let sc = b.add(192) as *const i8;
            // Group g of 32 values (g = half*4 + 0..4) uses scales 2g, 2g+1.
            let mut wv = [_mm256_setzero_si256(); 8];
            let mut sv = [_mm256_setzero_si256(); 8];
            for half in 0..2 {
                let ql = b.add(half * 64);
                let la = _mm256_loadu_si256(ql as *const __m256i);
                let lb = _mm256_loadu_si256(ql.add(32) as *const __m256i);
                let qh = _mm256_loadu_si256(b.add(128 + half * 32) as *const __m256i);
                let groups = [
                    _mm256_or_si256(_mm256_and_si256(la, mask), high2(qh, 0, three)),
                    _mm256_or_si256(_mm256_and_si256(lb, mask), high2(qh, 2, three)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), mask), high2(qh, 4, three)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), mask), high2(qh, 6, three)),
                ];
                for (g, &v) in groups.iter().enumerate() {
                    let at = half * 4 + g;
                    wv[at] = _mm256_sub_epi8(v, bias);
                    sv[at] = _mm256_setr_m128i(_mm_set1_epi16(i16::from(*sc.add(2 * at))),
                                               _mm_set1_epi16(i16::from(*sc.add(2 * at + 1))));
                }
            }
            for i in 0..M {
                let mut p = [_mm256_setzero_si256(); 8];
                for g in 0..8 {
                    let (wg, xg) = (wv[g], x[i].q32(sb * 256 + g * 32));
                    p[g] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wg, wg), _mm256_sign_epi8(xg, wg)),
                                             sv[g]);
                }
                let scale = _mm256_mul_ps(dd, _mm256_loadu_ps(x[i].d.add(sb * 8)));
                acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(reduce8(&p)), scale, acc[i]);
            }
        }
        out4(&acc, &[0f32; M])
    }

    /// Q8_0: 34-byte blocks of d (f16) and 32 int8 values.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn q8_0_row4(w: &[u8], k: usize, x: &[Tok; 4], m: usize) -> [f32; 4] {
        by_m!(m, q8_0_rows(w, k, x))
    }

    /// int8 per 32 against amax / 127, as quantize_into.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn quantize32(x: &[f32], q: &mut [i8], d: &mut [f32]) {
        for (b, (xs, dv)) in x.chunks_exact(32).zip(d.iter_mut()).enumerate() {
            let (v, scale) = quant32(xs.as_ptr());
            *dv = scale;
            _mm256_storeu_si256(q.as_mut_ptr().add(b * 32) as *mut __m256i, v);
        }
    }

    /// The 32 values at `x` as int8, and their scale.
    #[inline(always)]
    pub(super) unsafe fn quant32(x: *const f32) -> (__m256i, f32) {
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
        let v = [_mm256_loadu_ps(x), _mm256_loadu_ps(x.add(8)), _mm256_loadu_ps(x.add(16)), _mm256_loadu_ps(x.add(24))];
        let m = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v[0], abs), _mm256_and_ps(v[1], abs)),
                              _mm256_max_ps(_mm256_and_ps(v[2], abs), _mm256_and_ps(v[3], abs)));
        let m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let amax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)));
        let scale = amax / 127.0;
        let inv = _mm256_set1_ps(if scale > 0.0 { 1.0 / scale } else { 0.0 });
        let i = [_mm256_cvtps_epi32(_mm256_mul_ps(v[0], inv)), _mm256_cvtps_epi32(_mm256_mul_ps(v[1], inv)),
                 _mm256_cvtps_epi32(_mm256_mul_ps(v[2], inv)), _mm256_cvtps_epi32(_mm256_mul_ps(v[3], inv))];
        // packs work per 128-bit lane; the permute puts the 32 bytes back
        // in element order.
        let p16a = _mm256_packs_epi32(i[0], i[1]);
        let p16b = _mm256_packs_epi32(i[2], i[3]);
        let p8 = _mm256_packs_epi16(p16a, p16b);
        (_mm256_permutevar8x32_epi32(p8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)), scale)
    }

    // --- the IQ types and Q2_0 ----------------------------------------------------
    //
    // Mirrors of the GPU's integer dots (vecdotq.cuh) for the types Qwen4
    // Flash-Next keeps its experts in. The codebook magnitudes are unsigned
    // bytes and the signs travel apart, so the signs go onto the activations
    // (`_mm256_sign_epi8`) and `maddubs` takes the magnitudes as they are.
    // Each sub-block's integer scale goes into the `madd` (instead of 1), as in
    // q6k_rows, so a super-block costs one convert and one FMA per token.

    /// IQ4_NL/IQ4_XS's codebook in both 128-bit lanes, for `_mm256_shuffle_epi8`.
    #[inline(always)]
    pub(super) unsafe fn iq4_lut() -> __m256i {
        let l = _mm_loadu_si128(airun_gguf::dequant::KVALUES_IQ4NL.as_ptr() as *const __m128i);
        _mm256_set_m128i(l, l)
    }

    /// 32 IQ4 elements from 16 code bytes (element i in the low nibble of byte
    /// i, element i + 16 in its high one) as int8 codebook values, in order.
    #[inline(always)]
    unsafe fn iq4_values(p: *const u8, lut: __m256i) -> __m256i {
        let raw = _mm_loadu_si128(p as *const __m128i);
        let m = _mm_set1_epi8(0x0F);
        let lo = _mm_and_si128(raw, m);
        let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
        _mm256_shuffle_epi8(lut, _mm256_set_m128i(hi, lo))
    }

    /// Four sign bytes (bit j of byte l: element 8l + j) as 32 +1/-1 bytes.
    #[inline(always)]
    unsafe fn expand_signs(s: u32) -> __m256i {
        let rep = _mm256_shuffle_epi8(_mm256_set1_epi32(s as i32),
            _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0));
        let bits = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        let neg = _mm256_cmpeq_epi8(_mm256_and_si256(rep, bits), bits);
        _mm256_or_si256(neg, _mm256_set1_epi8(1))
    }

    #[inline(always)]
    pub(super) unsafe fn u32_at(p: *const u8) -> u32 {
        std::ptr::read_unaligned(p as *const u32)
    }

    /// One 32-element sub-block at `at` of every token: the `sg`-signed
    /// activations against unsigned magnitudes `wv`, each pair scaled by the
    /// integer `sv` in the madd, times `scale` and the activation's own scale,
    /// into `acc`. Called sub-block by sub-block as each is decoded: decoding
    /// a whole super-block first (24 vectors for 16 registers) spilled.
    #[inline(always)]
    unsafe fn lattice_sub<const M: usize>(wv: __m256i, sg: __m256i, sv: __m256i, scale: f32, x: &[Tok; 4], at: usize,
                                          acc: &mut [__m256; M]) {
        for i in 0..M {
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(wv, _mm256_sign_epi8(x[i].q32(at), sg)), sv);
            acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale * *x[i].d.add(at / 32)), acc[i]);
        }
    }

    /// IQ4_NL: 18-byte blocks of d (f16) and 16 bytes of codebook nibbles.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn iq4nl_row4(w: &[u8], k: usize, x: &[Tok; 4], m: usize) -> [f32; 4] {
        by_m!(m, iq4nl_rows(w, k, x))
    }

    #[inline(always)]
    unsafe fn iq4nl_rows<const M: usize>(w: &[u8], k: usize, x: &[Tok; 4]) -> [f32; 4] {
        let lut = iq4_lut();
        let mut acc = [_mm256_setzero_ps(); M];
        for blk in 0..k / 32 {
            let b = w.as_ptr().add(blk * 18);
            if blk % 2 == 0 {
                prefetch(b, 36);
            }
            let dw = f16_at(b);
            let wv = iq4_values(b.add(2), lut);
            for i in 0..M {
                let p = _mm256_cvtepi32_ps(dot_i8(wv, x[i].q32(blk * 32)));
                acc[i] = _mm256_fmadd_ps(p, _mm256_set1_ps(dw * *x[i].d.add(blk)), acc[i]);
            }
        }
        out4(&acc, &[0f32; M])
    }

    /// IQ4_XS: 136-byte super-blocks of d, 8 6-bit scales (low nibbles in
    /// scales_l, high bit pairs in scales_h) and 8 IQ4_NL payloads.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn iq4xs_row4(w: &[u8], k: usize, x: &[Tok; 4], m: usize) -> [f32; 4] {
        by_m!(m, iq4xs_rows(w, k, x))
    }

    #[inline(always)]
    unsafe fn iq4xs_rows<const M: usize>(w: &[u8], k: usize, x: &[Tok; 4]) -> [f32; 4] {
        let lut = iq4_lut();
        let mut acc = [_mm256_setzero_ps(); M];
        for sb in 0..k / 256 {
            let b = w.as_ptr().add(sb * 136);
            prefetch(b, 136);
            let dd = f16_at(b);
            let sh = u32::from(u16::from_le_bytes([*b.add(2), *b.add(3)]));
            for s in 0..8 {
                let lo = u32::from((*b.add(4 + s / 2) >> (4 * (s % 2))) & 0x0F);
                let ls = (lo | (((sh >> (2 * s)) & 3) << 4)) as i16 - 32;
                // Signed codes: their magnitudes, and their signs onto the activations.
                let wg = iq4_values(b.add(8 + 16 * s), lut);
                lattice_sub::<M>(_mm256_sign_epi8(wg, wg), wg, _mm256_set1_epi16(ls), dd, x, sb * 256 + s * 32,
                    &mut acc);
            }
        }
        out4(&acc, &[0f32; M])
    }

    /// IQ2_S: 82-byte super-blocks of d, 32 index bytes, 32 sign bytes, 8
    /// bytes of index high bits and 8 scale bytes (a nibble per 16 elements);
    /// value = d * (0.5 + nibble) / 4 * grid magnitude * sign.
    ///
    /// The IQ kernels build their codebook vectors from scalar loads: AVX2
    /// gathers of the same entries made the expert matmuls 4-10% slower on an
    /// i7-13700, cache-resident or not (the kernels are compute-bound).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn iq2s_row4(w: &[u8], k: usize, x: &[Tok; 4], m: usize) -> [f32; 4] {
        by_m!(m, iq2s_rows(w, k, x))
    }

    #[inline(always)]
    unsafe fn iq2s_rows<const M: usize>(w: &[u8], k: usize, x: &[Tok; 4]) -> [f32; 4] {
        let grid = airun_gguf::iq_grids::IQ2S_GRID.as_ptr() as *const i64;
        let mut acc = [_mm256_setzero_ps(); M];
        for sb in 0..k / 256 {
            let b = w.as_ptr().add(sb * 82);
            prefetch(b, 82);
            let (qs, signs, qh, scales) = (b.add(2), b.add(34), b.add(66), b.add(74));
            let dd = f16_at(b) * 0.125;
            for s in 0..8 {
                // Point l's 10-bit index: its qs byte, and bits 2l, 2l+1 of qh as 8, 9.
                let sc = *scales.add(s);
                let sv = _mm256_setr_m128i(_mm_set1_epi16(i16::from(2 * (sc & 0x0F) + 1)),
                                           _mm_set1_epi16(i16::from(2 * (sc >> 4) + 1)));
                let h = usize::from(*qh.add(s));
                let g = |l: usize| *grid.add(usize::from(*qs.add(4 * s + l)) | (h >> (2 * l) & 3) << 8);
                let wv = _mm256_setr_epi64x(g(0), g(1), g(2), g(3));
                lattice_sub::<M>(wv, expand_signs(u32_at(signs.add(4 * s))), sv,
                    dd, x, sb * 256 + s * 32, &mut acc);
            }
        }
        out4(&acc, &[0f32; M])
    }

    /// IQ3_XXS: 98-byte super-blocks of d, 64 index bytes and a word per 32
    /// elements of four 7-bit sign codes and a 4-bit scale on top;
    /// value = d * (0.5 + scale) / 2 * grid magnitude * sign.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn iq3xxs_row4(w: &[u8], k: usize, x: &[Tok; 4], m: usize) -> [f32; 4] {
        by_m!(m, iq3xxs_rows(w, k, x))
    }

    #[inline(always)]
    unsafe fn iq3xxs_rows<const M: usize>(w: &[u8], k: usize, x: &[Tok; 4]) -> [f32; 4] {
        let grid = airun_gguf::iq_grids::IQ3XXS_GRID.as_ptr() as *const i32;
        let signs = super::ksigns64().as_ptr() as *const i64;
        let mut acc = [_mm256_setzero_ps(); M];
        for sb in 0..k / 256 {
            let b = w.as_ptr().add(sb * 98);
            prefetch(b, 98);
            let (qs, sas) = (b.add(2), b.add(66));
            let dd = f16_at(b) * 0.25;
            for s in 0..8 {
                let aux = u32_at(sas.add(4 * s));
                let g = |i: usize| *grid.add(usize::from(*qs.add(8 * s + i)));
                let c = |j: u32| *signs.add((aux >> (7 * j) & 127) as usize);
                let wv = _mm256_setr_epi32(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7));
                let sg = _mm256_setr_epi64x(c(0), c(1), c(2), c(3));
                lattice_sub::<M>(wv, sg,
                    _mm256_set1_epi16((2 * (aux >> 28) + 1) as i16), dd, x, sb * 256 + s * 32, &mut acc);
            }
        }
        out4(&acc, &[0f32; M])
    }

    /// IQ3_S: 110-byte super-blocks of d, 64 index bytes, 8 bytes of ninth
    /// index bits, 32 sign bytes and 4 bytes of 4-bit scales;
    /// value = d * (1 + 2 * scale) * grid magnitude * sign.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn iq3s_row4(w: &[u8], k: usize, x: &[Tok; 4], m: usize) -> [f32; 4] {
        by_m!(m, iq3s_rows(w, k, x))
    }

    #[inline(always)]
    unsafe fn iq3s_rows<const M: usize>(w: &[u8], k: usize, x: &[Tok; 4]) -> [f32; 4] {
        let grid = airun_gguf::iq_grids::IQ3S_GRID.as_ptr() as *const i32;
        let mut acc = [_mm256_setzero_ps(); M];
        for sb in 0..k / 256 {
            let b = w.as_ptr().add(sb * 110);
            prefetch(b, 110);
            let (qs, qh, signs, scales) = (b.add(2), b.add(66), b.add(74), b.add(106));
            let dd = f16_at(b);
            for s in 0..8 {
                // Index i: its qs byte, and bit i of qh as the ninth bit.
                let h = usize::from(*qh.add(s));
                let g = |i: usize| *grid.add(usize::from(*qs.add(8 * s + i)) | (h >> i & 1) << 8);
                let wv = _mm256_setr_epi32(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7));
                let sc = (*scales.add(s / 2) >> (4 * (s % 2))) & 0x0F;
                lattice_sub::<M>(wv, expand_signs(u32_at(signs.add(4 * s))), _mm256_set1_epi16(i16::from(1 + 2 * sc)),
                    dd, x, sb * 256 + s * 32, &mut acc);
            }
        }
        out4(&acc, &[0f32; M])
    }

    /// Q2_0: 18-byte blocks of d (f16) and 64 2-bit codes meaning -1..+2, four
    /// to a byte, low bits first.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn q2_0_row4(w: &[u8], k: usize, x: &[Tok; 4], m: usize) -> [f32; 4] {
        by_m!(m, q2_0_rows(w, k, x))
    }

    #[inline(always)]
    unsafe fn q2_0_rows<const M: usize>(w: &[u8], k: usize, x: &[Tok; 4]) -> [f32; 4] {
        // Byte e of a group's 32 takes code byte e / 4 (both lanes hold all
        // eight), then the bit pair e % 4 of it.
        let spread = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
                                      4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
        let bit0 = _mm256_set1_epi32(0x4010_0401);
        let bit1 = _mm256_set1_epi32(0x8020_0802u32 as i32);
        let one = _mm256_set1_epi8(1);
        let mut acc = [_mm256_setzero_ps(); M];
        for blk in 0..k / 64 {
            let b = w.as_ptr().add(blk * 18);
            if blk % 2 == 0 {
                prefetch(b, 36);
            }
            let dw = f16_at(b);
            for h in 0..2 {
                let codes = std::ptr::read_unaligned(b.add(2 + 8 * h) as *const i64);
                let rep = _mm256_shuffle_epi8(_mm256_set1_epi64x(codes), spread);
                let b0 = _mm256_cmpeq_epi8(_mm256_and_si256(rep, bit0), bit0);
                let b1 = _mm256_cmpeq_epi8(_mm256_and_si256(rep, bit1), bit1);
                // code = -b0 - 2 * b1 (b0, b1 are 0 or -1); the value is code - 1.
                let code = _mm256_sub_epi8(_mm256_sub_epi8(_mm256_setzero_si256(), b0), _mm256_add_epi8(b1, b1));
                let wv = _mm256_sub_epi8(code, one);
                for i in 0..M {
                    let p = _mm256_cvtepi32_ps(dot_i8(wv, x[i].q32(blk * 64 + h * 32)));
                    acc[i] = _mm256_fmadd_ps(p, _mm256_set1_ps(dw * *x[i].d.add(2 * blk + h)), acc[i]);
                }
            }
        }
        out4(&acc, &[0f32; M])
    }

    #[inline(always)]
    unsafe fn q8_0_rows<const M: usize>(w: &[u8], k: usize, x: &[Tok; 4]) -> [f32; 4] {
        let mut acc = [_mm256_setzero_ps(); M];
        for blk in 0..k / 32 {
            let b = w.as_ptr().add(blk * 34);
            if blk % 2 == 0 {
                prefetch(b, 68);
            }
            let dw = f16_at(b);
            let wv = _mm256_loadu_si256(b.add(2) as *const __m256i);
            for i in 0..M {
                let p = _mm256_cvtepi32_ps(dot_i8(wv, x[i].q32(blk * 32)));
                acc[i] = _mm256_fmadd_ps(p, _mm256_set1_ps(dw * *x[i].d.add(blk)), acc[i]);
            }
        }
        out4(&acc, &[0f32; M])
    }
}

// --- the experts' types with AVX-VNNI --------------------------------------------

/// 256 values of one token's activations as the AVX-VNNI kernels read them:
/// int8 per 32 with a scale each, dword i of all eight 32s side by side in
/// `q[i]`. 1.25 bytes a value, as the AVX2 kernels' int8, scales and scaled
/// sums take.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Group {
    q: [[i8; 32]; 8],
    d: [f32; 8],
    /// What each 32's integer sum starts from: the weight types stored as
    /// unsigned codes, `code - z` meaning the weight, take `z` times the sum
    /// of the int8 values off here.
    bias: [i32; 8],
    /// The same for the two halves of each 32 ([`vnni::coded_rows`]).
    halves: [[i32; 8]; 2],
}

/// The experts' kernels with AVX-VNNI (`vpdpbusd`), for the types Qwen4
/// Flash-Next keeps its experts in.
///
/// The AVX2 kernels above take 32 weights at a step and bring every token's
/// sums to floats at each one: sign, maddubs, madd, convert, multiply, add.
/// Here a step is 256 weights, and weights and activations are both laid out
/// so that a 32-bit lane stays with one block of 32 throughout: vector i holds
/// values 4i..4i + 4 of blocks 0..8. The eight `vpdpbusd` of a step leave each
/// block's whole integer sum in its lane, so 256 weights cost a token one
/// convert, one multiply and one add, and the blocks' scales are decoded
/// eight at a time. An expert takes about half the instructions, which on a
/// fast memory was the difference between waiting for the kernels and waiting
/// for the RAM. The integer sums are the AVX2 kernels' own; only the order of
/// the float additions differs.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
mod vnni {
    use std::arch::x86_64::*;

    use airun_gguf::GgmlType;

    use super::avx2::{by_m, f16_at, hsum, iq4_lut, prefetch, quant32, u32_at};
    use super::{Group, RUN};

    /// `$body` for each value of `$i`, a constant there. Written out because
    /// the compiler kept the loop over a step's eight vectors, reloading its
    /// constants from the stack every time round.
    macro_rules! each {
        ($i:ident in [$($v:literal)+] $body:block) => { $({ const $i: usize = $v; $body })+ };
    }

    /// `acc` plus the four products of `u`'s unsigned and `s`'s signed bytes in
    /// each 32-bit lane. In assembly: the intrinsic is newer than the crate's
    /// minimum Rust.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dp(acc: __m256i, u: __m256i, s: __m256i) -> __m256i {
        let mut r = acc;
        std::arch::asm!("{{vex}} vpdpbusd {r}, {u}, {s}", r = inout(ymm_reg) r, u = in(ymm_reg) u, s = in(ymm_reg) s,
            options(pure, nomem, nostack, preserves_flags));
        r
    }

    /// Whether the CPU has VEX-encoded `vpdpbusd` (the caller checked AVX2).
    pub(super) fn detected() -> bool {
        // SAFETY: CPUID exists on every x86-64 CPU; leaf 7's subleaf 1 is
        // read only when leaf 7 says it has one.
        unsafe { __get_cpuid_max(0).0 >= 7 && __cpuid_count(7, 0).eax >= 1 && __cpuid_count(7, 1).eax >> 4 & 1 == 1 }
    }

    /// One token's `x` (a multiple of 128 values) as the groups the kernels of
    /// `ty` read.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn pack(ty: GgmlType, x: &[f32], out: *mut Group) {
        // Q2_0 keeps four weights to a byte: its step's vectors are the four
        // bit pairs of 16 bytes, so value 4j + p of each 16 goes to byte j of
        // dword p.
        let by_pair = _mm256_broadcastsi128_si256(
            _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
        for (g, xs) in x.chunks(256).enumerate() {
            let out = &mut *out.add(g);
            let mut v = [_mm256_setzero_si256(); 8];
            out.d = [0.0; 8];
            for (s, b) in xs.chunks_exact(32).enumerate() {
                (v[s], out.d[s]) = quant32(b.as_ptr());
                if ty == GgmlType::Q2_0 {
                    v[s] = _mm256_shuffle_epi8(v[s], by_pair);
                }
            }
            // The 8 x 8 dwords transposed.
            let (a0, a1) = (_mm256_unpacklo_epi32(v[0], v[1]), _mm256_unpackhi_epi32(v[0], v[1]));
            let (a2, a3) = (_mm256_unpacklo_epi32(v[2], v[3]), _mm256_unpackhi_epi32(v[2], v[3]));
            let (a4, a5) = (_mm256_unpacklo_epi32(v[4], v[5]), _mm256_unpackhi_epi32(v[4], v[5]));
            let (a6, a7) = (_mm256_unpacklo_epi32(v[6], v[7]), _mm256_unpackhi_epi32(v[6], v[7]));
            let lo = [_mm256_unpacklo_epi64(a0, a2), _mm256_unpackhi_epi64(a0, a2),
                      _mm256_unpacklo_epi64(a1, a3), _mm256_unpackhi_epi64(a1, a3)];
            let hi = [_mm256_unpacklo_epi64(a4, a6), _mm256_unpackhi_epi64(a4, a6),
                      _mm256_unpacklo_epi64(a5, a7), _mm256_unpackhi_epi64(a5, a7)];
            let zero = _mm256_setzero_si256();
            let mut half = [zero; 2];
            for i in 0..8 {
                let q = if i < 4 { _mm256_permute2x128_si256::<0x20>(lo[i], hi[i]) }
                        else { _mm256_permute2x128_si256::<0x31>(lo[i - 4], hi[i - 4]) };
                _mm256_store_si256(out.q[i].as_mut_ptr() as *mut __m256i, q);
                half[i / 4] = dp(half[i / 4], _mm256_set1_epi8(1), q);
            }
            let sum = _mm256_add_epi32(half[0], half[1]);
            let up = match ty {
                GgmlType::IQ2_S => Iq2s::UP,
                GgmlType::IQ3_XXS => Iq3xxs::UP,
                GgmlType::IQ3_S => Iq3s::UP,
                _ => 0,
            };
            for (o, h) in out.halves.iter_mut().zip(half) {
                let up = _mm256_mullo_epi32(h, _mm256_set1_epi32(-up));
                _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, up);
            }
            let bias = match ty {
                // Codebook values stored 128 up.
                GgmlType::IQ4_NL | GgmlType::IQ4_XS => _mm256_sub_epi32(zero, _mm256_slli_epi32::<7>(sum)),
                // Codes 0..3 for -1..2.
                GgmlType::Q2_0 => _mm256_sub_epi32(zero, sum),
                _ => zero,
            };
            _mm256_store_si256(out.bias.as_mut_ptr() as *mut __m256i, bias);
        }
    }

    /// `n` rows of `k` weights of type `ty`, `stride` bytes apart from `w` on,
    /// against `m` (1..=4) tokens' groups: `out[t][r]`. `k` is a multiple of
    /// 256, or of 128 for the types whose blocks are smaller.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn rows(ty: GgmlType, w: *const u8, stride: usize, n: usize, k: usize, ahead: &[u8],
                              x: &[*const Group; 4], m: usize, out: &mut [[f32; RUN]; 4]) {
        match ty {
            GgmlType::IQ2_S => by_m!(m, rows_of::<Iq2s>(w, stride, n, k, ahead, x, out)),
            GgmlType::IQ3_XXS => by_m!(m, rows_of::<Iq3xxs>(w, stride, n, k, ahead, x, out)),
            GgmlType::IQ3_S => by_m!(m, rows_of::<Iq3s>(w, stride, n, k, ahead, x, out)),
            GgmlType::IQ4_XS => by_m!(m, rows_of::<Iq4xs>(w, stride, n, k, ahead, x, out)),
            GgmlType::IQ4_NL => by_m!(m, rows_of::<Iq4nl>(w, stride, n, k, ahead, x, out)),
            _ => by_m!(m, rows_of::<Q2>(w, stride, n, k, ahead, x, out)),
        }
    }

    /// A weight type, 256 weights at a time.
    trait Weights {
        /// Bytes of 256 weights.
        const BYTES: usize;

        /// Adds the 256 weights at `b` against M tokens' groups `x` to each
        /// token's eight partial sums. HALF: only the first 128, the groups'
        /// upper four 32s being zero.
        unsafe fn add<const M: usize, const HALF: bool>(b: *const u8, x: &[*const Group; M], acc: &mut [__m256; M]);
    }

    /// Never inlined: with every type's and token count's rows in one function
    /// the register allocator spilled across all of them.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn rows_of<W: Weights, const M: usize>(w: *const u8, stride: usize, n: usize, k: usize, ahead: &[u8],
                                                  x: &[*const Group; 4], out: &mut [[f32; RUN]; 4]) {
        let at = |g: usize| -> [*const Group; M] { std::array::from_fn(|t| x[t].wrapping_add(g)) };
        for r in 0..n.min(RUN) {
            let row = w.add(r * stride);
            // The same row of what comes next, a group at a time so that the
            // fetches keep pace with the arithmetic; past its end this row
            // again, which costs nothing.
            let next = if r * stride < ahead.len() { ahead.as_ptr().add(r * stride) } else { row };
            let mut acc = [_mm256_setzero_ps(); M];
            for g in 0..k / 256 {
                let b = row.add(g * W::BYTES);
                for o in (0..W::BYTES).step_by(64) {
                    _mm_prefetch::<_MM_HINT_T1>(next.wrapping_add(g * W::BYTES + o) as *const i8);
                }
                prefetch(b, W::BYTES);
                W::add::<M, false>(b, &at(g), &mut acc);
            }
            if k % 256 != 0 {
                let b = row.add(k / 256 * W::BYTES);
                _mm_prefetch::<_MM_HINT_T1>(next.wrapping_add(k / 256 * W::BYTES) as *const i8);
                prefetch(b, W::BYTES / 2);
                W::add::<M, true>(b, &at(k / 256), &mut acc);
            }
            for t in 0..M {
                out[t][r] = hsum(acc[t]);
            }
        }
    }

    /// Vector `i` of a token's activations.
    #[inline(always)]
    unsafe fn q(x: *const Group, i: usize) -> __m256i {
        _mm256_load_si256((*x).q[i].as_ptr() as *const __m256i)
    }

    /// Adds the eight blocks' integer sums, times the weights' scales and each
    /// token's own, to its partial sums.
    #[inline(always)]
    unsafe fn add_scaled<const M: usize>(sum: &[__m256i; M], scale: __m256, x: &[*const Group; M],
                                         acc: &mut [__m256; M]) {
        for t in 0..M {
            let d = _mm256_mul_ps(scale, _mm256_load_ps((*x[t]).d.as_ptr()));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum[t]), d, acc[t]);
        }
    }

    /// The signs of vector `i` (values 4i..4i + 4 of every block) as +1/-1
    /// bytes, from 32 sign bits a dword.
    #[inline(always)]
    unsafe fn signs(bits: __m256i, i: usize) -> __m256i {
        let l = (i / 2) as i32 * 0x0101_0101;
        let (a, b, c, d) = (l, l + 0x0404_0404, l + 0x0808_0808, l + 0x0C0C_0C0C);
        let bytes = _mm256_shuffle_epi8(bits, _mm256_setr_epi32(a, b, c, d, a, b, c, d));
        let each = _mm256_set1_epi32(if i % 2 == 0 { 0x0804_0201 } else { 0x8040_2010u32 as i32 });
        _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bytes, each), each), _mm256_set1_epi8(1))
    }

    /// The eight 4-bit fields of `v`, a dword each.
    #[inline(always)]
    unsafe fn nibbles(v: u32) -> __m256i {
        _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(v as i32), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
                         _mm256_set1_epi32(15))
    }

    /// Codebook indices of more than eight bits, put together for a step.
    #[repr(C, align(64))]
    struct Index<const N: usize>([std::mem::MaybeUninit<u16>; N]);

    /// See `avx2::iq3xxs_row4` for the block.
    struct Iq3xxs;

    impl Weights for Iq3xxs {
        const BYTES: usize = 98;

        #[inline(always)]
        unsafe fn add<const M: usize, const HALF: bool>(b: *const u8, x: &[*const Group; M], acc: &mut [__m256; M]) {
            let mut sum = [_mm256_setzero_si256(); M];
            let bits = Self::bits(b);
            each!(I in [0 1 2 3 4 5 6 7] {
                let (mag, sg) = (Self::mag(b, I), signs(bits, I));
                for t in 0..M {
                    sum[t] = dp(sum[t], mag, _mm256_sign_epi8(q(x[t], I), sg));
                }
            });
            // d * (0.5 + s) / 2, s the word's top four bits.
            let scale = _mm256_mul_ps(_mm256_cvtepi32_ps(Self::steps(b)), _mm256_set1_ps(f16_at(b) * 0.25));
            add_scaled(&sum, scale, x, acc);
        }
    }

    impl Iq3xxs {
        /// A bit a sign: each word's four 7-bit sign codes to a byte each, the
        /// eighth sign being the seven's parity.
        #[inline(always)]
        unsafe fn bits(b: *const u8) -> __m256i {
            let aux = _mm256_loadu_si256(b.add(66) as *const __m256i);
            let u = _mm256_blend_epi16::<0xAA>(aux, _mm256_slli_epi32::<2>(aux));
            let v = _mm256_or_si256(_mm256_and_si256(u, _mm256_set1_epi16(0x7F)),
                                    _mm256_and_si256(_mm256_add_epi16(u, u), _mm256_set1_epi16(0x7F00)));
            let half = _mm256_and_si256(_mm256_xor_si256(v, _mm256_srli_epi16::<4>(v)), _mm256_set1_epi8(15));
            let odd = _mm256_broadcastsi128_si256(
                _mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
            _mm256_or_si256(v, _mm256_shuffle_epi8(odd, half))
        }

        /// Each 32's integer scale, odd.
        #[inline(always)]
        unsafe fn steps(b: *const u8) -> __m256i {
            let aux = _mm256_loadu_si256(b.add(66) as *const __m256i);
            _mm256_or_si256(_mm256_srli_epi32::<27>(aux), _mm256_set1_epi32(1))
        }

        /// Vector `i`'s magnitudes.
        #[inline(always)]
        unsafe fn mag(b: *const u8, i: usize) -> __m256i {
            let grid = airun_gguf::iq_grids::IQ3XXS_GRID.as_ptr() as *const i32;
            let g = |s: usize| *grid.add(usize::from(*b.add(2 + 8 * s + i)));
            _mm256_setr_epi32(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7))
        }
    }

    /// See `avx2::iq3s_row4` for the block.
    struct Iq3s;

    impl Weights for Iq3s {
        const BYTES: usize = 110;

        #[inline(always)]
        unsafe fn add<const M: usize, const HALF: bool>(b: *const u8, x: &[*const Group; M], acc: &mut [__m256; M]) {
            let idx = Self::index(b);
            let bits = _mm256_loadu_si256(b.add(74) as *const __m256i);
            let mut sum = [_mm256_setzero_si256(); M];
            each!(I in [0 1 2 3 4 5 6 7] {
                let (mag, sg) = (Self::mag(&idx, I), signs(bits, I));
                for t in 0..M {
                    sum[t] = dp(sum[t], mag, _mm256_sign_epi8(q(x[t], I), sg));
                }
            });
            add_scaled(&sum, _mm256_mul_ps(_mm256_cvtepi32_ps(Self::steps(b)), _mm256_set1_ps(f16_at(b))), x, acc);
        }
    }

    impl Iq3s {
        /// The indices as u16, their ninth bits in place: point i of blocks 2s
        /// and 2s + 1 side by side, so one load brings two of them.
        #[inline(always)]
        unsafe fn index(b: *const u8) -> Index<64> {
            let mut idx = Index([const { std::mem::MaybeUninit::<u16>::uninit() }; 64]);
            let ninth = _mm256_set1_epi64x(std::ptr::read_unaligned(b.add(66) as *const i64));
            let pairs = _mm256_broadcastsi128_si256(
                _mm_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15));
            let each = _mm256_broadcastsi128_si256(
                _mm_setr_epi8(1, 1, 2, 2, 4, 4, 8, 8, 16, 16, 32, 32, 64, 64, -128, -128));
            each!(V in [0 1] {
                let low = _mm256_shuffle_epi8(_mm256_loadu_si256(b.add(2 + 32 * V) as *const __m256i), pairs);
                let (l, h) = (0x0100 + 0x0404 * V as i16, 0x0302 + 0x0404 * V as i16);
                let of = _mm256_setr_m128i(_mm_set1_epi16(l), _mm_set1_epi16(h));
                let high = _mm256_min_epu8(_mm256_and_si256(_mm256_shuffle_epi8(ninth, of), each), _mm256_set1_epi8(1));
                let to = idx.0.as_mut_ptr().add(32 * V) as *mut __m256i;
                _mm256_store_si256(to, _mm256_unpacklo_epi8(low, high));
                _mm256_store_si256(to.add(1), _mm256_unpackhi_epi8(low, high));
            });
            idx
        }

        /// Each 32's integer scale, odd.
        #[inline(always)]
        unsafe fn steps(b: *const u8) -> __m256i {
            let s = nibbles(u32_at(b.add(106)));
            _mm256_or_si256(_mm256_add_epi32(s, s), _mm256_set1_epi32(1))
        }

        /// Vector `i`'s magnitudes.
        #[inline(always)]
        unsafe fn mag(idx: &Index<64>, i: usize) -> __m256i {
            let grid = airun_gguf::iq_grids::IQ3S_GRID.as_ptr() as *const i32;
            let p = (idx.0.as_ptr() as *const u16).add(16 * (i / 4) + 2 * (i % 4));
            let two = |o: usize| {
                let v = u32_at(p.add(o) as *const u8);
                (*grid.add(usize::from(v as u16)), *grid.add((v >> 16) as usize))
            };
            let (a, b, c, d) = (two(0), two(8), two(32), two(40));
            _mm256_setr_epi32(a.0, a.1, b.0, b.1, c.0, c.1, d.0, d.1)
        }
    }

    /// A type whose weights are magnitudes from a codebook, their signs apart:
    /// looking them up is most of its kernel's time, so [`code_row`] can do it
    /// ahead of the product ([`coded_rows`]).
    trait Lattice: Weights {
        /// The weights' integers by code, each UP higher than it is: the place
        /// of the magnitude among them, and the sign.
        const VALUES: [u8; 16];
        const UP: i32;
        /// Whether codes take all four bits.
        const WIDE: bool;

        /// The codes of the 256 weights at `b`: vectors i and i + 4 (values
        /// 4i..4i + 4 and 4i + 16..4i + 20 of every block) in the lower and
        /// upper halves of the bytes of vector i.
        unsafe fn codes(b: *const u8) -> [__m256i; 4];

        /// Eight bytes of integer scales, then the block's f16.
        unsafe fn put_scales(b: *const u8, to: *mut u8);

        /// Adds the sums of the two halves of every block, times those scales,
        /// to the tokens' partial sums, with the float operations of
        /// [`Weights::add`].
        unsafe fn add_halves<const M: usize>(sum: &[[__m256i; 2]; M], scales: *const u8, x: &[*const Group; M],
                                             acc: &mut [__m256; M]);
    }

    /// Codes of up to eight magnitudes, stored `up` higher.
    const fn code_values(magnitudes: &[u8], sign: usize, up: u8) -> [u8; 16] {
        let mut v = [0; 16];
        let mut i = 0;
        while i < magnitudes.len() {
            (v[i], v[i + sign]) = (up + magnitudes[i], up - magnitudes[i]);
            i += 1;
        }
        v
    }

    /// Bytes of a looked-up row of `k` weights: 128 of codes for each 256, then
    /// their scales.
    pub(super) const fn coded_bytes(k: usize) -> usize {
        (k / 256 * (128 + SCALES)).next_multiple_of(64)
    }

    /// Bytes of scales for 256 weights.
    const SCALES: usize = 10;

    /// Whether rows of `ty` can be looked up ahead.
    pub(super) fn looks_up(ty: GgmlType) -> bool {
        matches!(ty, GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::IQ3_S)
    }

    /// Looks the row `w` of `k` weights of a type that [`looks_up`] up, into the
    /// [`coded_bytes`] at `out`.
    pub(super) unsafe fn code_row(ty: GgmlType, w: &[u8], k: usize, out: *mut u8) {
        match ty {
            GgmlType::IQ2_S => code_row_of::<Iq2s>(w, k, out),
            GgmlType::IQ3_XXS => code_row_of::<Iq3xxs>(w, k, out),
            _ => code_row_of::<Iq3s>(w, k, out),
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn code_row_of<W: Lattice>(w: &[u8], k: usize, out: *mut u8) {
        assert!(w.len() >= k / 256 * W::BYTES);
        for g in 0..k / 256 {
            let b = w.as_ptr().add(g * W::BYTES);
            prefetch(b, W::BYTES);
            for (i, c) in W::codes(b).into_iter().enumerate() {
                _mm256_store_si256(out.add(g * 128 + 32 * i) as *mut __m256i, c);
            }
            W::put_scales(b, out.add(k / 256 * 128 + g * SCALES));
        }
    }

    /// `n` rows that [`code_row`] looked up against `m` tokens, as [`rows`]:
    /// the same integers and the same float operations, so the same results.
    pub(super) unsafe fn coded_rows(ty: GgmlType, c: *const u8, n: usize, k: usize, x: &[*const Group; 4], m: usize,
                                    out: &mut [[f32; RUN]; 4]) {
        match ty {
            GgmlType::IQ2_S => by_m!(m, coded_rows_of::<Iq2s>(c, n, k, x, out)),
            GgmlType::IQ3_XXS => by_m!(m, coded_rows_of::<Iq3xxs>(c, n, k, x, out)),
            _ => by_m!(m, coded_rows_of::<Iq3s>(c, n, k, x, out)),
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn coded_rows_of<W: Lattice, const M: usize>(c: *const u8, n: usize, k: usize, x: &[*const Group; 4],
                                                        out: &mut [[f32; RUN]; 4]) {
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(W::VALUES.as_ptr() as *const __m128i));
        let low = _mm256_set1_epi8(15);
        for r in 0..n.min(RUN) {
            let row = c.add(r * coded_bytes(k));
            let scales = row.add(k / 256 * 128);
            let mut acc = [_mm256_setzero_ps(); M];
            for g in 0..k / 256 {
                let b = row.add(g * 128) as *const __m256i;
                let at: [*const Group; M] = std::array::from_fn(|t| x[t].add(g));
                let mut sum: [[__m256i; 2]; M] = std::array::from_fn(|t| std::array::from_fn(|h| {
                    _mm256_load_si256((*at[t]).halves[h].as_ptr() as *const __m256i)
                }));
                each!(I in [0 1 2 3] {
                    let c = _mm256_load_si256(b.add(I));
                    // A shuffle reads a byte's lower half and its top bit,
                    // which codes of three bits leave clear.
                    let (mut lo, mut hi) = (c, _mm256_srli_epi16::<4>(c));
                    if W::WIDE {
                        (lo, hi) = (_mm256_and_si256(lo, low), _mm256_and_si256(hi, low));
                    }
                    let (lo, hi) = (_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
                    for t in 0..M {
                        sum[t][0] = dp(sum[t][0], lo, q(at[t], I));
                        sum[t][1] = dp(sum[t][1], hi, q(at[t], I + 4));
                    }
                });
                W::add_halves(&sum, scales.add(g * SCALES), &at, &mut acc);
            }
            for t in 0..M {
                out[t][r] = hsum(acc[t]);
            }
        }
    }

    impl Lattice for Iq2s {
        // Three magnitudes and the sign: three bits.
        const VALUES: [u8; 16] = code_values(&[8, 25, 43], 4, Self::UP as u8);
        const UP: i32 = 43;
        const WIDE: bool = false;

        #[inline(always)]
        unsafe fn codes(b: *const u8) -> [__m256i; 4] {
            let idx = Self::index(b);
            let bits = _mm256_loadu_si256(b.add(34) as *const __m256i);
            let mut half = [[_mm256_setzero_si256(); 4]; 2];
            each!(H in [0 1] {
                each!(P in [0 1] {
                    let mag = Self::mags(&idx, 2 * H + P);
                    for i in 0..2 {
                        // 8, 25 and 43 have 0, 1 and 2 for upper halves; a
                        // sign is 1 or -1, whose bit 2 is set.
                        let m = _mm256_and_si256(_mm256_srli_epi16::<4>(mag[i]), _mm256_set1_epi8(3));
                        let s = _mm256_and_si256(signs(bits, 2 * (2 * H + P) + i), _mm256_set1_epi8(4));
                        half[H][2 * P + i] = _mm256_or_si256(m, s);
                    }
                });
            });
            let mut out = half[0];
            each!(I in [0 1 2 3] {
                out[I] = _mm256_or_si256(out[I], _mm256_slli_epi16::<4>(half[1][I]));
            });
            out
        }

        #[inline(always)]
        unsafe fn put_scales(b: *const u8, to: *mut u8) {
            // As the block has them: a half byte for each 16 weights.
            std::ptr::copy_nonoverlapping(b.add(74), to, 8);
            std::ptr::copy_nonoverlapping(b, to.add(8), 2);
        }

        #[inline(always)]
        unsafe fn add_halves<const M: usize>(sum: &[[__m256i; 2]; M], scales: *const u8, x: &[*const Group; M],
                                             acc: &mut [__m256; M]) {
            Self::add_sums(sum, Self::steps(scales), f16_at(scales.add(8)), x, acc);
        }
    }

    impl Lattice for Iq3xxs {
        const VALUES: [u8; 16] = code_values(&[4, 12, 20, 28, 36, 44, 52, 62], 8, Self::UP as u8);
        const UP: i32 = 62;
        const WIDE: bool = true;

        #[inline(always)]
        unsafe fn codes(b: *const u8) -> [__m256i; 4] {
            let bits = Self::bits(b);
            let mut out = [_mm256_setzero_si256(); 4];
            each!(I in [0 1 2 3] {
                out[I] = wide_codes::<3>(Self::mag(b, I), signs(bits, I), Self::mag(b, I + 4), signs(bits, I + 4));
            });
            out
        }

        #[inline(always)]
        unsafe fn put_scales(b: *const u8, to: *mut u8) {
            put_steps(Self::steps(b), b, to);
        }

        #[inline(always)]
        unsafe fn add_halves<const M: usize>(sum: &[[__m256i; 2]; M], scales: *const u8, x: &[*const Group; M],
                                             acc: &mut [__m256; M]) {
            add_blocks(sum, scales, 0.25, x, acc);
        }
    }

    impl Lattice for Iq3s {
        const VALUES: [u8; 16] = code_values(&[1, 3, 5, 7, 9, 11, 13, 15], 8, Self::UP as u8);
        const UP: i32 = 15;
        const WIDE: bool = true;

        #[inline(always)]
        unsafe fn codes(b: *const u8) -> [__m256i; 4] {
            let (idx, bits) = (Self::index(b), _mm256_loadu_si256(b.add(74) as *const __m256i));
            let mut out = [_mm256_setzero_si256(); 4];
            each!(I in [0 1 2 3] {
                out[I] = wide_codes::<1>(Self::mag(&idx, I), signs(bits, I), Self::mag(&idx, I + 4), signs(bits, I + 4));
            });
            out
        }

        #[inline(always)]
        unsafe fn put_scales(b: *const u8, to: *mut u8) {
            put_steps(Self::steps(b), b, to);
        }

        #[inline(always)]
        unsafe fn add_halves<const M: usize>(sum: &[[__m256i; 2]; M], scales: *const u8, x: &[*const Group; M],
                                             acc: &mut [__m256; M]) {
            add_blocks(sum, scales, 1.0, x, acc);
        }
    }

    /// Two vectors of codes of eight magnitudes that differ in the three bits
    /// from SHIFT on, their signs (1 or -1) on top.
    #[inline(always)]
    unsafe fn wide_codes<const SHIFT: i32>(m0: __m256i, s0: __m256i, m1: __m256i, s1: __m256i) -> __m256i {
        let (seven, eight) = (_mm256_set1_epi8(7), _mm256_set1_epi8(8));
        let a = _mm256_and_si256(_mm256_srli_epi16::<SHIFT>(m0), seven);
        let b = _mm256_and_si256(_mm256_srli_epi16::<SHIFT>(m1), seven);
        let (a, b) = (_mm256_or_si256(a, _mm256_and_si256(s0, eight)), _mm256_or_si256(b, _mm256_and_si256(s1, eight)));
        _mm256_or_si256(a, _mm256_slli_epi16::<4>(b))
    }

    /// The scales of a type with one for each 32 weights: a byte each, then the
    /// block's f16.
    #[inline(always)]
    unsafe fn put_steps(steps: __m256i, b: *const u8, to: *mut u8) {
        let words = _mm_packus_epi32(_mm256_castsi256_si128(steps), _mm256_extracti128_si256::<1>(steps));
        _mm_storel_epi64(to as *mut __m128i, _mm_packus_epi16(words, words));
        std::ptr::copy_nonoverlapping(b, to.add(8), 2);
    }

    /// [`Lattice::add_halves`] of such a type.
    #[inline(always)]
    unsafe fn add_blocks<const M: usize>(sum: &[[__m256i; 2]; M], scales: *const u8, by: f32, x: &[*const Group; M],
                                         acc: &mut [__m256; M]) {
        let sum: [__m256i; M] = std::array::from_fn(|t| _mm256_add_epi32(sum[t][0], sum[t][1]));
        let steps = _mm256_cvtepu8_epi32(_mm_loadl_epi64(scales as *const __m128i));
        let d = f16_at(scales.add(8));
        add_scaled(&sum, _mm256_mul_ps(_mm256_cvtepi32_ps(steps), _mm256_set1_ps(d * by)), x, acc);
    }

    /// A row of activations as [`router_rows`] takes it.
    pub(super) unsafe fn pack_router(x: &[f32], out: *mut Group) {
        // A router's codes are 128 up, as this type's.
        pack(GgmlType::IQ4_NL, x, out)
    }

    /// Rows `r0..r1` (at most RUN) of a router against `m` tokens: `out[t][r]`.
    pub(super) unsafe fn router_rows(w: &super::ahead::Router, r0: usize, r1: usize, x: &[*const Group; 4], m: usize,
                                     out: &mut [[f32; RUN]; 4]) {
        let (codes, scale, k) = w.rows(r0, r1);
        by_m!(m, router_of(codes, scale, k, x, out))
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn router_of<const M: usize>(codes: *const u8, scale: &[f32], k: usize, x: &[*const Group; 4],
                                        out: &mut [[f32; RUN]; 4]) {
        for (r, s) in scale.iter().enumerate().take(RUN) {
            let row = codes.add(r * k) as *const __m256i;
            let mut acc = [_mm256_setzero_ps(); M];
            for g in 0..k / 256 {
                let mut sum: [__m256i; M] = std::array::from_fn(|t| {
                    _mm256_load_si256((*x[t].add(g)).bias.as_ptr() as *const __m256i)
                });
                each!(I in [0 1 2 3 4 5 6 7] {
                    let c = _mm256_load_si256(row.add(g * 8 + I));
                    for t in 0..M {
                        sum[t] = dp(sum[t], c, q(x[t].add(g), I));
                    }
                });
                for t in 0..M {
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum[t]), _mm256_load_ps((*x[t].add(g)).d.as_ptr()), acc[t]);
                }
            }
            for t in 0..M {
                out[t][r] = hsum(acc[t]) * s;
            }
        }
    }

    /// See `avx2::iq2s_row4` for the block.
    struct Iq2s;

    impl Weights for Iq2s {
        const BYTES: usize = 82;

        #[inline(always)]
        unsafe fn add<const M: usize, const HALF: bool>(b: *const u8, x: &[*const Group; M], acc: &mut [__m256; M]) {
            let idx = Self::index(b);
            let bits = _mm256_loadu_si256(b.add(34) as *const __m256i);
            let mut sum = [[_mm256_setzero_si256(); 2]; M];
            each!(H in [0 1] {
                each!(P in [0 1] {
                    // Point l covers vectors 2l and 2l + 1.
                    let l = 2 * H + P;
                    let mag = Self::mags(&idx, l);
                    let (s0, s1) = (signs(bits, 2 * l), signs(bits, 2 * l + 1));
                    for t in 0..M {
                        sum[t][H] = dp(sum[t][H], mag[0], _mm256_sign_epi8(q(x[t], 2 * l), s0));
                        sum[t][H] = dp(sum[t][H], mag[1], _mm256_sign_epi8(q(x[t], 2 * l + 1), s1));
                    }
                });
            });
            Self::add_sums(&sum, Self::steps(b.add(74)), f16_at(b), x, acc);
        }
    }

    impl Iq2s {
        /// The indices as u16, their two high bits in place: point l of all
        /// eight blocks side by side (l = 0, 2, 1, 3).
        #[inline(always)]
        unsafe fn index(b: *const u8) -> Index<32> {
            let mut idx = Index([const { std::mem::MaybeUninit::<u16>::uninit() }; 32]);
            let by_point = _mm256_broadcastsi128_si256(
                _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
            let low = _mm256_shuffle_epi8(_mm256_loadu_si256(b.add(2) as *const __m256i), by_point);
            let low = _mm256_permutevar8x32_epi32(low, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            let high = _mm256_set1_epi64x(std::ptr::read_unaligned(b.add(66) as *const i64));
            let high = _mm256_and_si256(_mm256_srlv_epi64(high, _mm256_setr_epi64x(0, 2, 4, 6)), _mm256_set1_epi8(3));
            let to = idx.0.as_mut_ptr() as *mut __m256i;
            _mm256_store_si256(to, _mm256_unpacklo_epi8(low, high));
            _mm256_store_si256(to.add(1), _mm256_unpackhi_epi8(low, high));
            idx
        }

        /// The magnitudes of point `l`: vectors 2l and 2l + 1.
        #[inline(always)]
        unsafe fn mags(idx: &Index<32>, l: usize) -> [__m256i; 2] {
            let grid = airun_gguf::iq_grids::IQ2S_GRID.as_ptr() as *const i64;
            let p = (idx.0.as_ptr() as *const u16).add(16 * (l % 2) + 8 * (l / 2));
            let two = |o: usize| {
                let v = u32_at(p.add(o) as *const u8);
                (*grid.add(usize::from(v as u16)), *grid.add((v >> 16) as usize))
            };
            let (a, b, c, d) = (two(0), two(2), two(4), two(6));
            let u = _mm256_castsi256_ps(_mm256_setr_epi64x(a.0, a.1, c.0, c.1));
            let v = _mm256_castsi256_ps(_mm256_setr_epi64x(b.0, b.1, d.0, d.1));
            [_mm256_castps_si256(_mm256_shuffle_ps::<0x88>(u, v)), _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(u, v))]
        }

        /// The integer scales, odd: of the first and of the second half of
        /// every 32 weights, from their half bytes at `s`.
        #[inline(always)]
        unsafe fn steps(s: *const u8) -> [__m256i; 2] {
            let s = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s as *const __m128i));
            let one = _mm256_set1_epi32(1);
            [_mm256_or_si256(_mm256_and_si256(_mm256_add_epi32(s, s), _mm256_set1_epi32(30)), one),
             _mm256_or_si256(_mm256_srli_epi32::<3>(s), one)]
        }

        /// Adds the halves' integer sums to the partial sums: d * (0.5 + s) / 4
        /// each, s a half byte.
        #[inline(always)]
        unsafe fn add_sums<const M: usize>(sum: &[[__m256i; 2]; M], steps: [__m256i; 2], d: f32,
                                           x: &[*const Group; M], acc: &mut [__m256; M]) {
            let dd = _mm256_set1_ps(d * 0.125);
            for t in 0..M {
                let p = _mm256_mul_ps(_mm256_cvtepi32_ps(sum[t][0]), _mm256_cvtepi32_ps(steps[0]));
                let p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum[t][1]), _mm256_cvtepi32_ps(steps[1]), p);
                acc[t] = _mm256_fmadd_ps(p, _mm256_mul_ps(dd, _mm256_load_ps((*x[t]).d.as_ptr())), acc[t]);
            }
        }
    }

    /// Eight IQ4 payloads of 16 bytes (four when HALF), `step` bytes apart
    /// from `c` on: their codebook values 128 up against M tokens.
    #[inline(always)]
    unsafe fn iq4<const M: usize, const HALF: bool>(c: *const u8, step: usize, x: &[*const Group; M]) -> [__m256i; M] {
        let v: [__m256i; 4] = std::array::from_fn(|a| {
            let lo = _mm256_zextsi128_si256(_mm_loadu_si128(c.add(step * a) as *const __m128i));
            if HALF { lo } else {
                _mm256_inserti128_si256::<1>(lo, _mm_loadu_si128(c.add(step * (a + 4)) as *const __m128i))
            }
        });
        let (a, b) = (_mm256_unpacklo_epi32(v[0], v[1]), _mm256_unpacklo_epi32(v[2], v[3]));
        let (c, d) = (_mm256_unpackhi_epi32(v[0], v[1]), _mm256_unpackhi_epi32(v[2], v[3]));
        let bytes = [_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b),
                     _mm256_unpacklo_epi64(c, d), _mm256_unpackhi_epi64(c, d)];
        let lut = _mm256_xor_si256(iq4_lut(), _mm256_set1_epi8(-128));
        let low = _mm256_set1_epi8(15);
        let mut sum: [__m256i; M] =
            std::array::from_fn(|t| _mm256_load_si256((*x[t]).bias.as_ptr() as *const __m256i));
        // Value i of a block is the low nibble of byte i, i + 16 its high one.
        each!(I in [0 1 2 3] {
            let lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(bytes[I], low));
            let hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(bytes[I]), low));
            for t in 0..M {
                sum[t] = dp(dp(sum[t], lo, q(x[t], I)), hi, q(x[t], I + 4));
            }
        });
        sum
    }

    /// See `avx2::iq4xs_row4` for the block.
    struct Iq4xs;

    impl Weights for Iq4xs {
        const BYTES: usize = 136;

        #[inline(always)]
        unsafe fn add<const M: usize, const HALF: bool>(b: *const u8, x: &[*const Group; M], acc: &mut [__m256; M]) {
            let sum = iq4::<M, false>(b.add(8), 16, x);
            // Six-bit scales less 32: four low bits each, then two high.
            let high = _mm256_set1_epi32(i32::from(std::ptr::read_unaligned(b.add(2) as *const u16)) << 4);
            let high = _mm256_and_si256(_mm256_srlv_epi32(high, _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                                        _mm256_set1_epi32(48));
            let s = _mm256_sub_epi32(_mm256_or_si256(nibbles(u32_at(b.add(4))), high), _mm256_set1_epi32(32));
            add_scaled(&sum, _mm256_mul_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(f16_at(b))), x, acc);
        }
    }

    /// See `avx2::iq4nl_row4` for the block.
    struct Iq4nl;

    impl Weights for Iq4nl {
        const BYTES: usize = 8 * 18;

        #[inline(always)]
        unsafe fn add<const M: usize, const HALF: bool>(b: *const u8, x: &[*const Group; M], acc: &mut [__m256; M]) {
            let sum = iq4::<M, HALF>(b.add(2), 18, x);
            // Block j's f16 scale is at byte 18j: word 9j, which four loads
            // 32 bytes apart bring to words 0, 9, 2, 11, 4, 13, 6 and 15.
            let at = |o: usize| _mm256_loadu_si256(b.add(o) as *const __m256i);
            let mut w = _mm256_blend_epi16::<0x0C>(at(0), at(32));
            if !HALF {
                w = _mm256_blend_epi16::<0xC0>(_mm256_blend_epi16::<0x30>(w, at(64)), at(96));
            }
            let mut w = _mm_blend_epi16::<0xAA>(_mm256_castsi256_si128(w), _mm256_extracti128_si256::<1>(w));
            if HALF {
                w = _mm_move_epi64(w);
            }
            add_scaled(&sum, _mm256_cvtph_ps(w), x, acc);
        }
    }

    /// See `avx2::q2_0_row4` for the block.
    struct Q2;

    impl Weights for Q2 {
        const BYTES: usize = 4 * 18;

        #[inline(always)]
        unsafe fn add<const M: usize, const HALF: bool>(b: *const u8, x: &[*const Group; M], acc: &mut [__m256; M]) {
            // Blocks j and j + 2; each block's 16 bytes are dwords e = 0, 1 of
            // its first 32 weights, then of its second.
            let two = |j: usize| {
                let lo = _mm256_zextsi128_si256(_mm_loadu_si128(b.add(18 * j + 2) as *const __m128i));
                _mm256_castsi256_ps(if HALF { lo } else {
                    _mm256_inserti128_si256::<1>(lo, _mm_loadu_si128(b.add(18 * j + 38) as *const __m128i))
                })
            };
            let (u, v) = (two(0), two(1));
            let codes = [_mm256_castps_si256(_mm256_shuffle_ps::<0x88>(u, v)),
                         _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(u, v))];
            let three = _mm256_set1_epi8(3);
            let mut sum: [__m256i; M] =
                std::array::from_fn(|t| _mm256_load_si256((*x[t]).bias.as_ptr() as *const __m256i));
            each!(E in [0 1] {
                let c = [_mm256_and_si256(codes[E], three),
                         _mm256_and_si256(_mm256_srli_epi16::<2>(codes[E]), three),
                         _mm256_and_si256(_mm256_srli_epi16::<4>(codes[E]), three),
                         _mm256_and_si256(_mm256_srli_epi16::<6>(codes[E]), three)];
                for t in 0..M {
                    sum[t] = dp(dp(sum[t], c[0], q(x[t], 4 * E)), c[1], q(x[t], 4 * E + 1));
                    sum[t] = dp(dp(sum[t], c[2], q(x[t], 4 * E + 2)), c[3], q(x[t], 4 * E + 3));
                }
            });
            let f = |j: usize| f16_at(b.add(18 * j));
            let (d0, d1) = (f(0), f(1));
            let (d2, d3) = if HALF { (0.0, 0.0) } else { (f(2), f(3)) };
            add_scaled(&sum, _mm256_setr_ps(d0, d0, d1, d1, d2, d2, d3, d3), x, acc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Not a test: prints what the CPU's requests of a decode step cost, to try
    /// changes with. Median and best time of requests of a few experts picked at
    /// random from more RAM than a cache holds, a GPU's time for a layer apart,
    /// through each set of kernels. By itself, so that the threads are its own:
    /// `cargo test --release -p airun-core --lib expert_request_times -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark: 1.5 GiB of RAM and most cores for about a minute"]
    fn expert_request_times() {
        const K: usize = 2560;
        const FF: usize = 640;
        const TOKENS: usize = 4;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // As the leader thread sizes the pool (moe_cpu.rs).
        set_default_threads((std::thread::available_parallelism().map_or(8, |n| n.get()) * 2 / 3).max(2));
        let mut ram = vec![0u8; 3 << 29];
        ram.chunks_exact_mut(8).for_each(|b| b.copy_from_slice(&next().to_le_bytes()));
        let wait = |us: u64| {
            let t = std::time::Instant::now();
            while t.elapsed().as_micros() < us as u128 {
                std::hint::spin_loop();
            }
        };
        let us = |t: &mut Vec<f64>| {
            t.sort_by(f64::total_cmp);
            format!("{:6.1} us, best {:6.1}", t[t.len() / 2], t[0])
        };
        let downs = [GgmlType::IQ4_NL, GgmlType::Q2_0];
        for (gty, dty) in [GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS].into_iter()
            .flat_map(|g| downs.map(|d| (g, d))) {
            let row = |ty: GgmlType, n: usize| ty.layout().map(|l| n / l.elements as usize * l.bytes as usize).unwrap();
            let (g, d) = (FF * row(gty, K), K * row(dty, FF));
            let held = ram.len() / (2 * g + d);
            // Random bytes are valid blocks but for their scale.
            for e in ram.chunks_exact_mut(2 * g + d) {
                let (gu, down) = e.split_at_mut(2 * g);
                for (part, ty) in [(gu, gty), (down, dty)] {
                    for b in part.chunks_exact_mut(ty.layout().unwrap().bytes as usize) {
                        let v = half::f16::from_f32(0.001 + f32::from(b[2]) / 50000.0);
                        b[..2].copy_from_slice(&v.to_bits().to_le_bytes());
                    }
                }
            }
            for (n, np) in [(1usize, 1usize), (2, 3), (3, 4), (4, 6), (6, 9), (10, 15)] {
                let mut took = vec![Vec::new(); 2];
                for _ in 0..200 {
                    for vnni in kernel_sets() {
                        let mut ids: Vec<usize> = Vec::new();
                        while ids.len() < n {
                            let j = next() as usize % held;
                            if !ids.contains(&j) {
                                ids.push(j);
                            }
                        }
                        let experts: Vec<(&[u8], &[u8], &[u8])> = ids.iter().map(|j| {
                            let (gate, rest) = ram[j * (2 * g + d)..][..2 * g + d].split_at(g);
                            let (up, down) = rest.split_at(g);
                            (gate, up, down)
                        }).collect();
                        let mut pairs: Vec<(usize, usize, f32)> =
                            (0..n).map(|j| (j, next() as usize % TOKENS, 0.1)).collect();
                        while pairs.len() < np {
                            let (j, t) = (next() as usize % n, next() as usize % TOKENS);
                            if !pairs.iter().any(|p| (p.0, p.1) == (j, t)) {
                                pairs.push((j, t, 0.1));
                            }
                        }
                        let x: Vec<f32> = (0..TOKENS * K).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
                        let mut y = vec![0f32; TOKENS * K];
                        keep_hot(50_000);
                        wait(150 + next() % 150);
                        let t = std::time::Instant::now();
                        experts_with(vnni, gty, dty, &experts, &pairs, &x, TOKENS, K, FF, None, &mut y).unwrap();
                        took[usize::from(vnni)].push(t.elapsed().as_secs_f64() * 1e6);
                    }
                }
                let [avx2, vnni] = &mut took[..] else { unreachable!() };
                println!("{:<16} {n:2} experts, {np:2} pairs: {}{}", format!("{gty}/{dty}"), us(avx2),
                    if vnni.is_empty() { String::new() } else { format!("; with AVX-VNNI {}", us(vnni)) });
            }
        }
    }

    /// Jobs of every size in quick succession from two threads at once, now and
    /// then after a pause long enough for the workers to fall asleep: every
    /// chunk is done once, before its call returns and never after.
    #[test]
    fn pool_does_every_chunk_once() {
        struct Work {
            done: Vec<AtomicUsize>,
            over: AtomicBool,
        }
        let late = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for caller in 0..2usize {
                let late = &late;
                s.spawn(move || {
                    // Kept to the end, so that a worker that came too late
                    // would find `over` set rather than freed memory.
                    let mut works = Vec::new();
                    for i in 0..4000usize {
                        let n = (i * 7 + caller) % 41;
                        works.push(Box::new(Work {
                            done: (0..n).map(|_| AtomicUsize::new(0)).collect(),
                            over: AtomicBool::new(false),
                        }));
                        let w = &**works.last().unwrap();
                        pool().run(n, &|c| {
                            if w.over.load(Ordering::SeqCst) {
                                late.fetch_add(1, Ordering::SeqCst);
                            }
                            for _ in 0..(c * 37) % 200 {
                                std::hint::spin_loop();
                            }
                            w.done[c].fetch_add(1, Ordering::SeqCst);
                        });
                        w.over.store(true, Ordering::SeqCst);
                        assert!(w.done.iter().all(|d| d.load(Ordering::SeqCst) == 1), "job {i} of {n} chunks");
                        match i % 500 {
                            // Past the spin: asleep, or just about to be.
                            100 => std::thread::sleep(spin() + std::time::Duration::from_micros(i as u64 % 97)),
                            // Past a sleeper's own time limit as well.
                            400 => std::thread::sleep(std::time::Duration::from_millis(55)),
                            _ => {}
                        }
                    }
                });
            }
        });
        assert_eq!(late.load(Ordering::SeqCst), 0, "chunks run after their job was over");
    }

    /// The AVX2 NVFP4 kernel and the generic path (dequantize, f32 dot) agree
    /// to within the activation's int8 rounding.
    #[test]
    fn nvfp4_matches_dequantized_rows() {
        let (k, rows, n) = (256usize, 37usize, 5usize);
        let row_bytes = k / 64 * 36;
        let mut seed = 0x1234_5678u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut w = vec![0u8; rows * row_bytes];
        for (i, b) in w.iter_mut().enumerate() {
            // Scales in a sane UE4M3 range, random nibbles.
            *b = if i % 36 < 4 { 0x30 + (next() % 16) as u8 } else { next() as u8 };
        }
        let x: Vec<f32> = (0..n * k).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let mut y = vec![0f32; n * rows];
        matvec(GgmlType::NVFP4, &w, row_bytes, k, rows, &x, n, &mut y).unwrap();
        let mut row = vec![0f32; k];
        for r in 0..rows {
            airun_gguf::dequant::dequantize(GgmlType::NVFP4, &w[r * row_bytes..(r + 1) * row_bytes], k, &mut row)
                .unwrap();
            for t in 0..n {
                let exact: f32 = row.iter().zip(&x[t * k..(t + 1) * k]).map(|(a, b)| a * b).sum();
                let mag: f32 = row.iter().zip(&x[t * k..(t + 1) * k]).map(|(a, b)| (a * b).abs()).sum();
                let got = y[t * rows + r];
                assert!((got - exact).abs() <= mag * 0.02 + 1e-4, "row {r} token {t}: {got} vs {exact}");
            }
        }
    }

    /// Each AVX2 integer kernel agrees with dequantize + f32 dot, on random
    /// blocks with sane f16 scales.
    #[test]
    fn int_kernels_match_dequantized_rows() {
        if !has_avx2() {
            return;
        }
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let f16b = |v: f32| half::f16::from_f32(v).to_bits().to_le_bytes();
        for (ty, block, bytes) in [(GgmlType::Q4_K, 256usize, 144usize), (GgmlType::Q5_K, 256, 176),
                                   (GgmlType::Q6_K, 256, 210), (GgmlType::Q8_0, 32, 34), (GgmlType::IQ4_NL, 32, 18),
                                   (GgmlType::IQ4_XS, 256, 136), (GgmlType::IQ2_S, 256, 82),
                                   (GgmlType::IQ3_XXS, 256, 98), (GgmlType::IQ3_S, 256, 110),
                                   (GgmlType::Q2_0, 64, 18)] {
            let (k, rows) = (512usize, 21usize);
            let row_bytes = k / block * bytes;
            let mut w = vec![0u8; rows * row_bytes];
            for blk in w.chunks_exact_mut(bytes) {
                for b in blk.iter_mut() {
                    *b = next() as u8;
                }
                let s = f16b(0.01 + (next() % 100) as f32 / 10000.0);
                match ty {
                    GgmlType::Q4_K | GgmlType::Q5_K => {
                        blk[0..2].copy_from_slice(&s);
                        blk[2..4].copy_from_slice(&f16b(0.005));
                    }
                    GgmlType::Q6_K => blk[208..210].copy_from_slice(&s),
                    _ => {
                        blk[0..2].copy_from_slice(&s);
                        // ggml's Q8_0 never stores -128.
                        for b in &mut blk[2..] {
                            if *b == 0x80 {
                                *b = 0x81;
                            }
                        }
                    }
                }
            }
            for n in [1usize, 3, 4, 7] {
                let x: Vec<f32> = (0..n * k).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
                let mut y = vec![0f32; n * rows];
                matvec(ty, &w, row_bytes, k, rows, &x, n, &mut y).unwrap();
                let mut row = vec![0f32; k];
                for r in 0..rows {
                    airun_gguf::dequant::dequantize(ty, &w[r * row_bytes..(r + 1) * row_bytes], k, &mut row).unwrap();
                    for t in 0..n {
                        let xs = &x[t * k..(t + 1) * k];
                        let exact: f32 = row.iter().zip(xs).map(|(a, b)| a * b).sum();
                        let mag: f32 = row.iter().zip(xs).map(|(a, b)| (a * b).abs()).sum();
                        let got = y[t * rows + r];
                        assert!((got - exact).abs() <= mag * 0.02 + 1e-4,
                            "{ty} n {n} row {r} token {t}: {got} vs {exact}");
                    }
                }
            }
        }
    }

    /// The kernels to test: the AVX2 ones, and the AVX-VNNI ones where the CPU
    /// has them.
    fn kernel_sets() -> Vec<bool> {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() && vnni::detected() {
            return vec![false, true];
        }
        eprintln!("this CPU has no AVX-VNNI: only the AVX2 kernels are tested");
        vec![false]
    }

    /// The types the AVX-VNNI kernels take, each through them and through the
    /// AVX2 ones, for 1 to 4 tokens, against the reference decoder's weights
    /// times the int8 activations the kernels see: the integer sums are exact,
    /// so only the float additions' rounding may differ. The widths include
    /// rows that end on half a step (640, the experts' down).
    #[test]
    fn expert_kernels_match_the_reference_decoder() {
        if !has_avx2() {
            return;
        }
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (ty, widths) in [(GgmlType::IQ2_S, vec![256usize, 2560]), (GgmlType::IQ3_XXS, vec![256, 2560]),
                             (GgmlType::IQ3_S, vec![256, 2560]), (GgmlType::IQ4_XS, vec![256, 2560]),
                             (GgmlType::IQ4_NL, vec![128, 512, 640]), (GgmlType::Q2_0, vec![128, 512, 640])] {
            for k in widths {
                let l = ty.layout().unwrap();
                let (rows, bytes) = (19usize, l.bytes as usize);
                let stride = k / l.elements as usize * bytes;
                let mut w: Vec<u8> = (0..rows * stride).map(|_| next() as u8).collect();
                for b in w.chunks_exact_mut(bytes) {
                    let d = half::f16::from_f32(0.001 + (next() % 1000) as f32 / 50000.0);
                    b[..2].copy_from_slice(&d.to_bits().to_le_bytes());
                }
                // Zeros in one 32: its scale is 0.
                let mut x: Vec<f32> = (0..4 * k).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
                x[k + 32..k + 64].fill(0.0);
                let (mut q, mut d) = (vec![0i8; 4 * k], vec![0f32; 4 * k / 32]);
                quantize_into(&x, &mut q, &mut d);
                for vnni in kernel_sets() {
                    let r = Rows::new(ty, k, vnni).unwrap();
                    assert_eq!(r.kernel, if vnni { Kernel::Vnni } else { Kernel::Avx2 }, "{ty} at {k}");
                    let g = r.groups();
                    let mut packed = vec![ZERO_GROUP; 4 * g];
                    for (x, out) in x.chunks_exact(k).zip(packed.chunks_exact_mut(g)) {
                        r.pack(x, out);
                    }
                    for m in 1..=4usize {
                        let at: [*const Group; 4] = std::array::from_fn(|t| packed[t.min(m - 1) * g..].as_ptr());
                        let mut out = [[f32::NAN; RUN]; 4];
                        // What is fetched ahead changes nothing, however long.
                        let ahead = [&w[..], &w[..3 * stride + 7], &[]][m % 3];
                        r.mul(r.cut(&w, 0, rows), ahead, &at, m, &mut out);
                        let mut row = vec![0f32; k];
                        for i in 0..rows {
                            airun_gguf::dequant::dequantize(ty, &w[i * stride..(i + 1) * stride], k, &mut row).unwrap();
                            for t in 0..m {
                                let terms = (0..k).map(|c| {
                                    f64::from(row[c]) * f64::from(q[t * k + c]) * f64::from(d[(t * k + c) / 32])
                                });
                                let (mut exact, mut mag) = (0f64, 0f64);
                                for v in terms {
                                    exact += v;
                                    mag += v.abs();
                                }
                                assert!((f64::from(out[t][i]) - exact).abs() <= 1e-6 * mag,
                                    "{ty} at {k}, vnni {vnni}, row {i} token {t} of {m}: {} vs {exact} (magnitude {mag})",
                                    out[t][i]);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Whole requests through both kernel sets, for each gate/up type of Qwen4
    /// Flash-Next with each of its down types at the model's odd expert width:
    /// they agree with each other far below the int8 rounding they share.
    #[test]
    fn expert_requests_agree_between_kernel_sets() {
        if kernel_sets().len() < 2 {
            return;
        }
        let mut seed = 0xA076_1D64_78BD_642Fu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (k, ff, n_tok) = (512usize, 640usize, 4usize);
        for gty in [GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS] {
            for dty in [GgmlType::IQ4_NL, GgmlType::Q2_0] {
                let mut mat = |ty: GgmlType, rows: usize, k: usize| -> Vec<u8> {
                    let l = ty.layout().unwrap();
                    let mut w: Vec<u8> =
                        (0..rows * (k / l.elements as usize) * l.bytes as usize).map(|_| next() as u8).collect();
                    for b in w.chunks_exact_mut(l.bytes as usize) {
                        let d = half::f16::from_f32(0.002 + (next() % 100) as f32 / 20000.0);
                        b[..2].copy_from_slice(&d.to_bits().to_le_bytes());
                    }
                    w
                };
                let experts: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> =
                    (0..3).map(|_| (mat(gty, ff, k), mat(gty, ff, k), mat(dty, k, ff))).collect();
                let set: Vec<(&[u8], &[u8], &[u8])> = experts.iter().map(|e| (&e.0[..], &e.1[..], &e.2[..])).collect();
                let x: Vec<f32> = (0..n_tok * k).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
                // Token 3 has no expert here; expert 1 has two tokens.
                let pairs = [(1usize, 0usize, 0.5f32), (0, 0, 0.25), (1, 1, 0.4), (2, 2, 0.3)];
                let mut y = [vec![1f32; n_tok * k], vec![1f32; n_tok * k]];
                for (vnni, y) in [false, true].into_iter().zip(&mut y) {
                    experts_with(vnni, gty, dty, &set, &pairs, &x, n_tok, k, ff, None, y).unwrap();
                }
                let peak = y[0].iter().fold(0f32, |m, v| m.max(v.abs()));
                assert!(peak > 0.0, "the test data multiplies to zero");
                assert!(y[1][3 * k..].iter().all(|v| *v == 0.0), "{gty}/{dty}: a token without experts got a sum");
                for (i, (a, b)) in y[0].iter().zip(&y[1]).enumerate() {
                    // One int8 step of h more or less where it falls on a tie.
                    assert!((a - b).abs() <= 1e-3 * peak, "{gty}/{dty} token {} row {}: {a} vs {b}", i / k, i % k);
                }
            }
        }
    }

    /// moe_experts against dequantize + f32: gate/up, SwiGLU, down and the
    /// weighted sum, for Qwen4 Flash-Next's two expert type mixes.
    #[test]
    fn moe_experts_match_dequantized() {
        if !has_avx2() {
            return;
        }
        let mut seed = 0x51ED_2701_99AB_CD01u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // ff a whole number of Q2_0 blocks (64), as the model's 640, and of
        // K-quant super-blocks (256), as Qwen4-35B-A3B's 512.
        let (k, ff) = (512usize, 256usize);
        for (gty, dty) in [(GgmlType::IQ3_XXS, GgmlType::IQ4_NL), (GgmlType::IQ2_S, GgmlType::Q2_0),
                           (GgmlType::IQ3_S, GgmlType::IQ4_NL), (GgmlType::IQ4_XS, GgmlType::Q2_0),
                           (GgmlType::Q4_K, GgmlType::Q5_K), (GgmlType::Q5_K, GgmlType::Q6_K),
                           (GgmlType::IQ4_XS, GgmlType::Q5_K)] {
            let bytes = |ty: GgmlType, n: usize| ty.layout().map(|l| n / l.elements as usize * l.bytes as usize).unwrap();
            let (g_row, d_row) = (bytes(gty, k), bytes(dty, ff));
            let mut mat = |ty: GgmlType, rows: usize, row: usize| -> Vec<u8> {
                let block = ty.layout().unwrap().bytes as usize;
                let mut w: Vec<u8> = (0..rows * row).map(|_| next() as u8).collect();
                for b in w.chunks_exact_mut(block) {
                    let s = half::f16::from_f32(0.002 + (next() % 100) as f32 / 20000.0).to_bits().to_le_bytes();
                    let m = half::f16::from_f32((next() % 100) as f32 / 50000.0).to_bits().to_le_bytes();
                    match ty {
                        // d and dmin lead the block; d trails it.
                        GgmlType::Q4_K | GgmlType::Q5_K => {
                            b[0..2].copy_from_slice(&s);
                            b[2..4].copy_from_slice(&m);
                        }
                        GgmlType::Q6_K => b[208..210].copy_from_slice(&s),
                        _ => b[0..2].copy_from_slice(&s),
                    }
                }
                w
            };
            let experts: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, f32)> = (0..3).map(|j| {
                (mat(gty, ff, g_row), mat(gty, ff, g_row), mat(dty, k, d_row), 0.2 + 0.1 * j as f32)
            }).collect();
            let x: Vec<f32> = (0..k).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
            let set: Vec<(&[u8], &[u8], &[u8], f32)> =
                experts.iter().map(|e| (&e.0[..], &e.1[..], &e.2[..], e.3)).collect();
            let mut y = vec![0f32; k];
            moe_experts(gty, dty, &set, &x, k, ff, &mut y).unwrap();
            let row = |ty: GgmlType, w: &[u8], r: usize, n: usize, rb: usize| {
                let mut v = vec![0f32; n];
                airun_gguf::dequant::dequantize(ty, &w[r * rb..(r + 1) * rb], n, &mut v).unwrap();
                v
            };
            let mut exact = vec![0f32; k];
            let mut mag = vec![0f32; k];
            for e in &experts {
                let h: Vec<f32> = (0..ff).map(|r| {
                    let g: f32 = row(gty, &e.0, r, k, g_row).iter().zip(&x).map(|(a, b)| a * b).sum();
                    let u: f32 = row(gty, &e.1, r, k, g_row).iter().zip(&x).map(|(a, b)| a * b).sum();
                    g / (1.0 + (-g).exp()) * u
                }).collect();
                for r in 0..k {
                    let dr = row(dty, &e.2, r, ff, d_row);
                    exact[r] += e.3 * dr.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>();
                    mag[r] += e.3 * dr.iter().zip(&h).map(|(a, b)| (a * b).abs()).sum::<f32>();
                }
            }
            let peak = mag.iter().fold(0f32, |m, v| m.max(*v));
            for r in 0..k {
                // Two int8 roundings (x, then h) on the way.
                assert!((y[r] - exact[r]).abs() <= 0.04 * mag[r] + 1e-3 * peak,
                    "{gty}/{dty} row {r}: {} vs {} (magnitude {})", y[r], exact[r], mag[r]);
            }
        }
    }

    /// NVFP4 experts with a ModelOpt export's scales (moe_experts_scaled, as
    /// moe_cpu serves Qwen4-35B-A3B NVFP4): `silu(g * gate[j]) * (u * up)`
    /// through down, against dequantize + f32, over several tokens.
    #[test]
    fn moe_experts_scaled_nvfp4_match_dequantized() {
        if !has_avx2() {
            return;
        }
        let mut seed = 0x7F4A_7C15_9E37_79B9u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (k, ff, ty) = (512usize, 256usize, GgmlType::NVFP4);
        let (g_row, d_row) = (k / 64 * 36, ff / 64 * 36);
        let mut mat = |rows: usize, row: usize| -> Vec<u8> {
            // Scales in a sane UE4M3 range, random nibbles.
            (0..rows * row).map(|i| if i % 36 < 4 { 0x30 + (next() % 16) as u8 } else { next() as u8 }).collect()
        };
        let experts: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> =
            (0..3).map(|_| (mat(ff, g_row), mat(ff, g_row), mat(k, d_row))).collect();
        let set: Vec<(&[u8], &[u8], &[u8])> = experts.iter().map(|e| (&e.0[..], &e.1[..], &e.2[..])).collect();
        let n_tok = 3;
        let x: Vec<f32> = (0..n_tok * k).map(|i| ((i * 7919) % 2001) as f32 / 2000.0 - 0.5).collect();
        let pairs = [(1, 0, 0.5f32), (0, 0, 0.25), (1, 1, 0.4), (2, 1, 0.3), (2, 2, 0.6)];
        let (gate, up) = ([0.03f32, 0.011, 0.02], 0.017f32);
        let mut y = vec![0f32; n_tok * k];
        moe_experts_scaled(ty, ty, &set, &pairs, &x, n_tok, k, ff, Some((&gate, up)), &mut y).unwrap();
        let row = |w: &[u8], r: usize, n: usize, rb: usize| {
            let mut v = vec![0f32; n];
            airun_gguf::dequant::dequantize(ty, &w[r * rb..(r + 1) * rb], n, &mut v).unwrap();
            v
        };
        let mut exact = vec![0f32; n_tok * k];
        let mut mag = vec![0f32; n_tok * k];
        for &(j, t, w) in &pairs {
            let (e, xs) = (&experts[j], &x[t * k..(t + 1) * k]);
            let h: Vec<f32> = (0..ff).map(|r| {
                let g = gate[j] * row(&e.0, r, k, g_row).iter().zip(xs).map(|(a, b)| a * b).sum::<f32>();
                let u = up * row(&e.1, r, k, g_row).iter().zip(xs).map(|(a, b)| a * b).sum::<f32>();
                g / (1.0 + (-g).exp()) * u
            }).collect();
            for r in 0..k {
                let dr = row(&e.2, r, ff, d_row);
                exact[t * k + r] += w * dr.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>();
                mag[t * k + r] += w * dr.iter().zip(&h).map(|(a, b)| (a * b).abs()).sum::<f32>();
            }
        }
        let peak = mag.iter().fold(0f32, |m, v| m.max(*v));
        assert!(peak > 0.0, "the test data multiplies to zero");
        for i in 0..n_tok * k {
            // Two int8 roundings (x, then h) on the way.
            assert!((y[i] - exact[i]).abs() <= 0.04 * mag[i] + 1e-3 * peak,
                "token {} row {}: {} vs {} (magnitude {})", i / k, i % k, y[i], exact[i], mag[i]);
        }
    }

    /// Several tokens in one request (moe_experts_tokens, as a speculative
    /// verify's pass hands them over) give what each token alone does.
    #[test]
    fn moe_expert_tokens_match_one_at_a_time() {
        if !has_avx2() {
            return;
        }
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (k, ff) = (512usize, 256usize);
        let (gty, dty) = (GgmlType::Q4_K, GgmlType::Q6_K);
        let bytes = |ty: GgmlType, n: usize| ty.layout().map(|l| n / l.elements as usize * l.bytes as usize).unwrap();
        let (g_row, d_row) = (bytes(gty, k), bytes(dty, ff));
        let mut mat = |ty: GgmlType, rows: usize, row: usize| -> Vec<u8> {
            let block = ty.layout().unwrap().bytes as usize;
            let mut w: Vec<u8> = (0..rows * row).map(|_| next() as u8).collect();
            for b in w.chunks_exact_mut(block) {
                let s = half::f16::from_f32(0.003).to_bits().to_le_bytes();
                let m = half::f16::from_f32(0.001).to_bits().to_le_bytes();
                match ty {
                    GgmlType::Q6_K => b[208..210].copy_from_slice(&s),
                    _ => {
                        b[0..2].copy_from_slice(&s);
                        b[2..4].copy_from_slice(&m);
                    }
                }
            }
            w
        };
        let experts: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> =
            (0..4).map(|_| (mat(gty, ff, g_row), mat(gty, ff, g_row), mat(dty, k, d_row))).collect();
        let set: Vec<(&[u8], &[u8], &[u8])> = experts.iter().map(|e| (&e.0[..], &e.1[..], &e.2[..])).collect();
        let n_tok = 6;
        let x: Vec<f32> = (0..n_tok * k).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
        // Expert 2 for five tokens (two rounds of the four-token kernels),
        // expert 0 for two, expert 3 for one, expert 1 for none, token 4 none.
        let pairs = [(2, 0, 0.5f32), (0, 0, 0.25), (2, 1, 0.4), (3, 1, 0.3), (2, 2, 0.6), (0, 3, 0.2), (2, 3, 0.1),
                     (2, 5, 0.7)];
        let mut y = vec![1f32; n_tok * k];
        moe_experts_tokens(gty, dty, &set, &pairs, &x, n_tok, k, ff, &mut y).unwrap();
        for t in 0..n_tok {
            let one: Vec<(&[u8], &[u8], &[u8], f32)> = pairs.iter().filter(|p| p.1 == t)
                .map(|&(j, _, w)| (set[j].0, set[j].1, set[j].2, w)).collect();
            let mut y1 = vec![0f32; k];
            moe_experts(gty, dty, &one, &x[t * k..(t + 1) * k], k, ff, &mut y1).unwrap();
            for r in 0..k {
                let (a, b) = (y[t * k + r], y1[r]);
                assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "token {t} row {r}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn f32_rows_are_exact_dots() {

        let (k, rows, n) = (96usize, 9usize, 3usize);
        let w: Vec<f32> = (0..rows * k).map(|i| (i % 7) as f32 - 3.0).collect();
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x: Vec<f32> = (0..n * k).map(|i| (i % 5) as f32 * 0.25).collect();
        let mut y = vec![0f32; n * rows];
        matvec(GgmlType::F32, &bytes, k * 4, k, rows, &x, n, &mut y).unwrap();
        for r in 0..rows {
            for t in 0..n {
                let e: f32 = (0..k).map(|i| w[r * k + i] * x[t * k + i]).sum();
                assert!((y[t * rows + r] - e).abs() < 1e-3);
            }
        }
    }
}

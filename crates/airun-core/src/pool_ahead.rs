//! Experts the pool's GPU reads into its L2 cache before it is asked for them
//! (kernels/pool_ahead.cu).
//!
//! On a decode pass the GPU with the pool of experts (expert_pool.rs) answers a
//! layer in less time than the home then takes to get to the next layer's
//! experts. What it computes with is read from VRAM once it is asked, and an
//! expert that is in the cache by then takes a fifth less. Which ones it will be
//! asked for, the rows of the layer before tell: the next layer's router,
//! applied to them, names two thirds of a token's experts.
//!
//! AIRUN_NO_POOL_AHEAD=1 leaves everything to be read when it is asked for.

use super::expert_pool::ExpertPool;
use super::*;
use airun_cuda::pool;

/// A smaller L2 cache holds too few experts beside what else passes through it.
const LEAST_CACHE: usize = 16 << 20;

/// Of the guess, how many experts a token are read for each it will take, in
/// tenths: the ones just past the last taken are asked for nearly as often.
const RANKS_TENTHS: usize = 15;

pub(super) struct PoolAhead {
    /// The routers of the home's layers as int8 rows with a scale each, the
    /// first layer's left out: nothing comes before it.
    codes: DeviceBuffer<i8>,
    scales: DeviceBuffer<f32>,
    /// By model layer, its place among them.
    place: Vec<Option<usize>>,
    /// Per token and expert, how many experts score higher.
    rank: DeviceBuffer<u16>,
    n_experts: usize,
    top_k: usize,
    /// Bytes of experts that stay in the cache until they are asked for.
    room: usize,
}

fn off() -> bool {
    std::env::var("AIRUN_NO_POOL_AHEAD").is_ok_and(|v| v.trim() != "0")
}

fn takes(cfg: &Config) -> bool {
    !off() && cfg.n_embd % 256 == 0 && cfg.moe.as_ref().is_some_and(|m| m.n_experts <= pool::GUESS_EXPERTS)
}

/// VRAM the pool's GPU gives to it.
pub fn pool_ahead_bytes(cfg: &Config) -> u64 {
    let Some(m) = cfg.moe.as_ref().filter(|_| takes(cfg)) else { return 0 };
    crate::config::vram_alloc_bytes((cfg.n_run_layers() * m.n_experts * cfg.n_embd) as u64) + (1 << 20)
}

impl PoolAhead {
    /// For the layers of `home` whose experts are pooled on `other`'s GPU.
    pub(super) fn new(model: &Model, home: &DeviceState, other: &Stream) -> Result<Option<Self>> {
        let cfg = &model.config;
        let dev = other.device();
        let cache = device::devices()?.iter().find(|d| d.ordinal == dev).map_or(0, |d| d.l2_cache_bytes.max(0) as usize);
        let Some(moe) = cfg.moe.as_ref().filter(|_| takes(cfg) && cache >= LEAST_CACHE) else { return Ok(None) };
        let (k, ne) = (cfg.n_embd, moe.n_experts);
        let mut place = vec![None; model.layers.len()];
        let (mut codes, mut scales) = (Vec::new(), Vec::new());
        device::set_device(home.device)?;
        for &l in home.layers.iter().skip(1) {
            let FfnWeights::Moe { router, .. } = &model.layers[l].ffn else { continue };
            let Some(w) = router.floats(&home.stream).filter(|w| w.len() == ne * k) else { continue };
            place[l] = Some(scales.len() / ne);
            for row in w.chunks_exact(k) {
                let s = row.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                let up = if s > 0.0 { 1.0 / s } else { 0.0 };
                codes.extend(row.iter().map(|v| (v * up).round() as i8));
                scales.push(s);
            }
        }
        device::set_device(dev)?;
        if scales.is_empty() {
            return Ok(None);
        }
        let it = Self {
            codes: DeviceBuffer::from_slice(dev, &codes, other)?,
            scales: DeviceBuffer::from_slice(dev, &scales, other)?,
            place,
            rank: DeviceBuffer::new(dev, pool::GUESS_TOKENS * ne)?,
            n_experts: ne,
            top_k: moe.n_experts_used,
            room: cache / 4 * 3,
        };
        other.synchronize()?;
        Ok(Some(it))
    }
}

impl ExpertPool {
    /// Queues the reading of the experts layer `l` will likely ask for: `rows`
    /// are the quantized ones of the layer before, `n` of them.
    pub(super) fn read_ahead(&self, l: usize, w: &crate::model::LayerWeights, rows: *const std::ffi::c_void, n: usize)
        -> Result<()> {
        let (Some(a), Some(pl), FfnWeights::Moe { gate_exps, down_exps, .. }) = (&self.ahead, &w.pool, &w.ffn)
            else { return Ok(()) };
        let Some(at) = a.place.get(l).copied().flatten().filter(|_| n <= pool::GUESS_TOKENS) else { return Ok(()) };
        let bytes = (gate_exps.expert_stride, down_exps.expert_stride);
        let cap = a.room / (2 * bytes.0 + bytes.1).max(1);
        if cap == 0 {
            return Ok(());
        }
        let first = at * a.n_experts;
        let guess = pool::Guess {
            codes: a.codes.offset_ptr(first * self.d),
            scales: a.scales.offset_ptr(first),
            n_embd: self.d,
            n_experts: a.n_experts,
            ranks: a.top_k * RANKS_TENTHS / 10,
            cap: cap.min(pool::GUESS_READ),
            bytes,
        };
        Ok(guess.read(rows, n, a.rank.as_mut_ptr(), pl.resident.as_ptr(), pl.table.each_ref().map(|t| t.as_ptr()),
            self.requests(), self.rowed(), self.stream())?)
    }
}

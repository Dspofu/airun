//! VRAM planning: deciding what goes on which GPU before anything is allocated.
//!
//! The plan is computed from exact tensor sizes read out of the GGUF header, not
//! from an estimate, so a plan that says it fits does fit. Everything the planner
//! decides is reported in [`Placement::notes`] -- an automatic split that cannot
//! explain itself is impossible to debug when a model fails to load.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use airun_cuda::Device;
use airun_gguf::GgufFile;

use crate::config::Config;
use crate::error::{CoreError, Result};

/// How to spread a model across the selected GPUs.
#[derive(Debug, Clone, PartialEq)]
pub enum SplitMode {
    /// Pick the layout automatically: one GPU when the model fits on one,
    /// otherwise contiguous layer ranges sized by free VRAM.
    Auto,
    /// Contiguous layer ranges in the given proportions, one entry per GPU.
    Manual(Vec<f32>),
    /// Layers per GPU chosen by the MoE expert planner (`plan_experts`);
    /// laid out like `Manual`, without its `--tensor-split` note.
    Experts(Vec<f32>),
    /// Everything on one device.
    Single(i32),
}

/// Where weights may live (`--alloc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AllocMode {
    /// airun decides: as few GPUs as the model needs, the main one first, and
    /// RAM only for what no GPU holds.
    #[default]
    Auto,
    /// GPU memory only. A model that does not fit gets a smaller context, or
    /// an error saying what is missing; nothing goes to RAM.
    Gpu,
    /// The selected GPUs, then RAM for what they do not hold, keeping the
    /// requested context.
    Memory,
}

impl AllocMode {
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "gpu" => Ok(Self::Gpu),
            "memory" | "ram" => Ok(Self::Memory),
            _ => Err(format!("unknown --alloc '{s}': use auto, gpu or memory")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Memory => "memory",
        }
    }

    /// Whether weights may be kept in RAM when the GPUs are full.
    pub fn spills(self) -> bool {
        self != Self::Gpu
    }
}

/// What the caller wants; the planner turns this into a [`Placement`].
#[derive(Debug, Clone)]
pub struct PlacementRequest {
    pub ctx: usize,
    /// Largest number of tokens processed in one forward pass.
    pub batch: usize,
    pub split: SplitMode,
    /// Cap on layers placed on GPUs. `None` means all of them.
    pub gpu_layers: Option<usize>,
    /// Headroom left untouched on each GPU, for driver overhead and
    /// fragmentation. Windows WDDM in particular will not hand out the last
    /// few hundred MiB.
    pub reserve_bytes: u64,
    /// Permit shrinking the context to make the model fit.
    pub allow_ctx_shrink: bool,
    pub alloc: AllocMode,
    /// The GPU filled first and the one that runs layers kept in RAM. None:
    /// the fastest.
    pub main_gpu: Option<i32>,
    /// An exact device order, overriding the performance order and
    /// `main_gpu` (the MoE expert plan, whose layer counts are in its order).
    pub device_order: Vec<i32>,
    /// KV caches (slot, layer) to keep in RAM at least, when the request
    /// lets caches spill: the MoE expert plan sized its VRAM slots on them
    /// leaving the GPUs.
    pub kv_ram_min: usize,
}

impl Default for PlacementRequest {
    fn default() -> Self {
        Self {
            ctx: 4096,
            batch: 512,
            split: SplitMode::Auto,
            gpu_layers: None,
            reserve_bytes: 384 << 20,
            allow_ctx_shrink: true,
            alloc: AllocMode::Auto,
            main_gpu: None,
            device_order: Vec::new(),
            kv_ram_min: 0,
        }
    }
}

/// One GPU's share of the model.
#[derive(Debug, Clone)]
pub struct Shard {
    pub device: i32,
    pub device_name: String,
    pub layers: Vec<usize>,
    pub weight_bytes: u64,
    pub kv_bytes: u64,
    pub scratch_bytes: u64,
    pub budget_bytes: u64,
    /// Holds the token embedding table.
    pub hosts_embedding: bool,
    /// Holds the final norm and output projection.
    pub hosts_output: bool,
    /// Layers of this shard whose weights stay in pinned RAM and are copied
    /// into `staging_bytes` of VRAM right before they run. Their KV cache or
    /// recurrent state is on the GPU like any other layer's.
    pub ram_layers: Vec<usize>,
    pub ram_bytes: u64,
    pub staging_bytes: u64,
    /// The (slot, layer) KV caches of this shard that stay in pinned RAM.
    /// A pass copies the filled cells of one into `kv_stage_bytes` of VRAM
    /// (one slot's K and V of one layer) and writes its new cells back;
    /// `kv_bytes` holds the rest of the shard's state. The planner moves the
    /// last slot's first, all its layers, then the slot before (see
    /// [`kv_spill_order`]): a lone conversation runs on slot 0 (the server's
    /// pick_slot), whose cache then stays in VRAM while it can.
    pub kv_ram_cells: Vec<(usize, usize)>,
    pub kv_ram_bytes: u64,
    pub kv_stage_bytes: u64,
    /// The part of `ram_layers` read from the model file instead of pinned
    /// RAM (`--disk-offload`, see disk.rs): what the RAM could not hold.
    /// Their bytes are in `ram_bytes` too.
    pub disk_layers: Vec<usize>,
    pub disk_bytes: u64,
    /// Instead of whole layers in RAM (see [`split_ffn`]): the last
    /// `ffn_cpu_cols` intermediate columns of every layer's feed-forward
    /// stay in pinned RAM (their bytes in `ram_bytes`), multiplied on the CPU
    /// while the GPU does the rest, or copied through `ffn_stage_bytes` of
    /// VRAM (two layers' worth) for a prompt chunk. 0: none.
    pub ffn_cpu_cols: usize,
    pub ffn_stage_bytes: u64,
}

impl Shard {
    pub fn total_bytes(&self) -> u64 {
        self.weight_bytes + self.kv_bytes + self.scratch_bytes + self.staging_bytes + self.kv_stage_bytes
            + self.ffn_stage_bytes
    }

    pub fn headroom(&self) -> i64 {
        self.budget_bytes as i64 - self.total_bytes() as i64
    }
}

/// The resolved layout.
#[derive(Debug, Clone)]
pub struct Placement {
    pub shards: Vec<Shard>,
    /// Context actually planned for, which may be below what was requested.
    pub ctx: usize,
    /// Prefill batch planned for, which may be below what was requested.
    pub batch: usize,
    pub notes: Vec<String>,
}

impl Placement {
    pub fn device_for_layer(&self, layer: usize) -> Option<i32> {
        self.shards
            .iter()
            .find(|s| s.layers.contains(&layer))
            .map(|s| s.device)
    }

    pub fn embedding_device(&self) -> i32 {
        self.shards
            .iter()
            .find(|s| s.hosts_embedding)
            .map(|s| s.device)
            .unwrap_or(0)
    }

    pub fn output_device(&self) -> i32 {
        self.shards
            .iter()
            .find(|s| s.hosts_output)
            .map(|s| s.device)
            .unwrap_or(0)
    }

    pub fn devices(&self) -> Vec<i32> {
        self.shards.iter().map(|s| s.device).collect()
    }

    /// Whether layer `l`'s weights stay in RAM.
    pub fn layer_in_ram(&self, l: usize) -> bool {
        self.shards.iter().any(|s| s.ram_layers.contains(&l))
    }

    /// Whether layer `l`'s weights are read from the model file on disk.
    pub fn layer_on_disk(&self, l: usize) -> bool {
        self.shards.iter().any(|s| s.disk_layers.contains(&l))
    }

    /// Whether slot `slot`'s KV cells of layer `l` stay in RAM.
    pub fn kv_in_ram(&self, l: usize, slot: usize) -> bool {
        self.shards.iter().any(|s| s.kv_ram_cells.contains(&(slot, l)))
    }

    /// How many of slot `slot`'s attention layers keep their KV cells in RAM.
    pub fn kv_ram_layers_of_slot(&self, slot: usize) -> usize {
        self.shards.iter().map(|s| s.kv_ram_cells.iter().filter(|c| c.0 == slot).count()).sum()
    }

    /// The feed-forward columns per layer kept in RAM on `device` (see
    /// [`split_ffn`]); None when its plan keeps whole layers or none.
    pub fn ffn_cpu_cols(&self, device: i32) -> Option<usize> {
        self.shards.iter().find(|s| s.device == device).map(|s| s.ffn_cpu_cols).filter(|&c| c > 0)
    }

    /// VRAM staging for the layers in RAM on `device`.
    pub fn staging_bytes(&self, device: i32) -> u64 {
        self.shards.iter().filter(|s| s.device == device).map(|s| s.staging_bytes).sum()
    }

    /// Number of points in the forward pass where activations cross GPUs.
    pub fn crossings(&self) -> usize {
        self.shards.len().saturating_sub(1)
    }

    pub fn report(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "memory plan (context {} tokens):", self.ctx);
        for s in &self.shards {
            let roles = match (s.hosts_embedding, s.hosts_output) {
                (true, true) => " +embed +output",
                (true, false) => " +embed",
                (false, true) => " +output",
                (false, false) => "",
            };
            let layers = if s.layers.is_empty() {
                "none".to_string()
            } else {
                format!(
                    "{}..{} ({})",
                    s.layers[0],
                    s.layers[s.layers.len() - 1],
                    s.layers.len()
                )
            };
            let _ = writeln!(
                out,
                "  GPU {} {:<26} layers {:<16}{}",
                s.device, s.device_name, layers, roles
            );
            let _ = writeln!(
                out,
                "      weights {:>10}  kv {:>10}  scratch {:>10}  =  {:>10} of {:>10} budget",
                airun_cuda::human_bytes(s.weight_bytes),
                airun_cuda::human_bytes(s.kv_bytes),
                airun_cuda::human_bytes(s.scratch_bytes),
                airun_cuda::human_bytes(s.total_bytes()),
                airun_cuda::human_bytes(s.budget_bytes),
            );
            let pinned: Vec<usize> = s.ram_layers.iter().copied().filter(|l| !s.disk_layers.contains(l)).collect();
            if !pinned.is_empty() {
                let _ = writeln!(
                    out,
                    "      layers {}..{} ({}) in RAM: {} pinned, copied through {} of VRAM before they run",
                    pinned[0],
                    pinned[pinned.len() - 1],
                    pinned.len(),
                    airun_cuda::human_bytes(s.ram_bytes - s.disk_bytes),
                    airun_cuda::human_bytes(s.staging_bytes),
                );
            }
            if s.ffn_cpu_cols > 0 {
                let _ = writeln!(
                    out,
                    "      the last {} feed-forward columns of every layer in RAM: {} pinned, multiplied on the \
                     CPU alongside the GPU (prompt chunks copy them through {} of VRAM)",
                    s.ffn_cpu_cols,
                    airun_cuda::human_bytes(s.ram_bytes),
                    airun_cuda::human_bytes(s.ffn_stage_bytes),
                );
            }
            if !s.disk_layers.is_empty() {
                let _ = writeln!(
                    out,
                    "      layers {}..{} ({}) on disk: {} read from the model file as they run (--disk-offload)",
                    s.disk_layers[0],
                    s.disk_layers[s.disk_layers.len() - 1],
                    s.disk_layers.len(),
                    airun_cuda::human_bytes(s.disk_bytes),
                );
            }
            if !s.kv_ram_cells.is_empty() {
                let mut slots: Vec<usize> = s.kv_ram_cells.iter().map(|c| c.0).collect();
                slots.dedup();
                let which: Vec<String> = slots.iter().rev().map(|&slot| {
                    let n = s.kv_ram_cells.iter().filter(|c| c.0 == slot).count();
                    format!("slot {slot}: {n} layers")
                }).collect();
                let _ = writeln!(
                    out,
                    "      KV cache in RAM ({}): {} pinned, read through {} of VRAM",
                    which.join(", "),
                    airun_cuda::human_bytes(s.kv_ram_bytes),
                    airun_cuda::human_bytes(s.kv_stage_bytes),
                );
            }
        }
        for note in &self.notes {
            let _ = writeln!(out, "  note: {note}");
        }
        out
    }
}

/// VRAM a split plan leaves for the prompt kernels' own scratch.
const SPLIT_SLACK: u64 = 32 << 20;

/// Turns a one-GPU plan with whole layers in RAM into one that keeps every
/// layer's attention in VRAM and only the last columns of every layer's
/// feed-forward in RAM, as few as balance the budget. The CPU multiplies its
/// columns while the GPU does the rest of the same feed-forward, so their
/// times overlap where whole layers in RAM left one side idle while the other
/// worked; and two layers' columns are all the VRAM a prompt chunk stages.
///
/// `col_bytes[l]`: the bytes one intermediate column of layer l's
/// feed-forward weighs (a row of gate and of up, a column of down). `ffn_len`
/// must be a multiple of `align` (the down projection's block, at most 256).
/// Returns false, leaving the plan alone, when that does not apply or would
/// put more of the feed-forward in RAM than the cap below.
pub fn split_ffn(placement: &mut Placement, cfg: &Config, col_bytes: &[u64], batch: usize, align: usize) -> bool {
    let [s] = placement.shards.as_mut_slice() else { return false };
    if s.ram_layers.is_empty() || !s.disk_layers.is_empty() || !s.kv_ram_cells.is_empty()
        || col_bytes.len() < s.layers.len() || align == 0 || cfg.ffn_len % align != 0 {
        return false;
    }
    // Everything in VRAM, the per-layer staging gone, plus the CPU part's
    // product (one row per prompt token) and room for the split-K scratch
    // the prompt kernels allocate as they go: the parts' narrower matrices
    // fill the GPU worse and split more (without it, at the last MiB, those
    // kernels fell back to slower whole tiles).
    let all = s.total_bytes() - s.staging_bytes + s.ram_bytes + (batch * cfg.n_embd * 4) as u64 + SPLIT_SLACK;
    // Whole 256-column steps: a K-quant block of down, and kernel-friendly
    // row counts for gate and up.
    let step = align.max(256);
    if cfg.ffn_len % step != 0 {
        return false;
    }
    // At most AIRUN_FFN_SPLIT_MAX (a fraction, default 3/4) of the
    // feed-forward in RAM.
    let max_frac: f64 = std::env::var("AIRUN_FFN_SPLIT_MAX").ok().and_then(|v| v.trim().parse().ok())
        .filter(|f: &f64| *f > 0.0 && *f < 1.0).unwrap_or(0.75);
    let max_cols = ((cfg.ffn_len as f64 * max_frac) as usize / step) * step;
    let mut cols = step;
    while cols <= max_cols {
        let moved: u64 = s.layers.iter().map(|&l| cols as u64 * col_bytes[l]).sum();
        let stage = 2 * (s.layers.iter().map(|&l| cols as u64 * col_bytes[l]).max().unwrap_or(0) + (3 << 16));
        if all + stage <= s.budget_bytes + moved {
            s.weight_bytes = s.weight_bytes + s.ram_bytes - moved;
            s.scratch_bytes += (batch * cfg.n_embd * 4) as u64;
            s.ram_bytes = moved;
            s.ram_layers.clear();
            s.staging_bytes = 0;
            s.ffn_cpu_cols = cols;
            s.ffn_stage_bytes = stage;
            placement.notes.retain(|n| !n.starts_with("the GPUs hold "));
            placement.notes.push(format!(
                "the GPUs hold every layer but {cols} of the {} feed-forward columns of each, which stay in RAM \
                 and run on the CPU alongside GPU {} (--alloc gpu keeps everything in VRAM)",
                cfg.ffn_len, s.device));
            return true;
        }
        cols += step;
    }
    false
}

/// Exact per-tensor byte counts, grouped the way the planner needs them.
#[derive(Debug, Clone)]
pub struct WeightSizes {
    /// Bytes of `blk.N.*` tensors, indexed by layer.
    pub per_layer: Vec<u64>,
    /// Token embedding table.
    pub embedding: u64,
    /// Final norm plus the output projection, when it is not tied.
    pub output: u64,
    /// Anything that matched no bucket, so nothing is silently unaccounted for.
    pub other: u64,
}

impl WeightSizes {
    pub fn from_gguf(gguf: &GgufFile, n_layers: usize) -> Self {
        let mut per_layer = vec![0u64; n_layers];
        let mut embedding = 0;
        let mut output = 0;
        let mut other = 0;

        for t in gguf.tensors() {
            if let Some(rest) = t.name.strip_prefix("blk.") {
                if let Some((idx, _)) = rest.split_once('.') {
                    if let Ok(layer) = idx.parse::<usize>() {
                        if layer < n_layers {
                            // FP8 goes to VRAM as Q8_0 (model::load_fp8): 34 bytes per 32.
                            per_layer[layer] += if t.ty == airun_gguf::GgmlType::F8_E4M3 {
                                t.nbytes / 32 * 34
                            } else {
                                t.nbytes
                            };
                            continue;
                        }
                    }
                }
                other += t.nbytes;
            } else if t.name.starts_with("token_embd") {
                embedding += t.nbytes;
            } else if t.name.starts_with("output") {
                output += t.nbytes;
            } else {
                other += t.nbytes;
            }
        }

        Self {
            per_layer,
            embedding,
            output,
            other,
        }
    }

    pub fn total(&self) -> u64 {
        self.per_layer.iter().sum::<u64>() + self.embedding + self.output + self.other
    }
}

/// Activation scratch for a forward pass of `batch` tokens on one device.
///
/// Counts the largest set of buffers alive at once, then adds a quarter for
/// allocator slack. Being generous here is cheap; being wrong means an
/// out-of-memory error partway through a load.
pub fn scratch_bytes(cfg: &Config, batch: usize, ctx: usize, hosts_output: bool) -> u64 {
    let f32_size = 4u64;
    let b = batch as u64;

    let residual = b * cfg.n_embd as u64; // x
    let normed = b * cfg.n_embd as u64; // normalized copy
    let q = b * cfg.q_dim() as u64;
    let k = b * cfg.kv_dim() as u64;
    let v = b * cfg.kv_dim() as u64;
    let attn_out = b * cfg.q_dim() as u64;
    let proj = b * cfg.n_embd as u64;
    // gate and up are alive simultaneously for the SwiGLU.
    let ffn = 2 * b * cfg.ffn_len as u64;

    let mut total = (residual + normed + q + k + v + attn_out + proj + ffn) * f32_size;

    // Hybrids need room for the packed qkv projection, its gate, and the
    // delta-net intermediates, none of which the dense path allocates.
    if let Some(ssm) = &cfg.ssm {
        // The packed projection, and its convolved copy (batches convolve out of place).
        let qkv = 2 * b * ssm.qkv_dim() as u64;
        let gate = b * ssm.inner_size as u64;
        let core = b * ssm.v_dim() as u64;
        let coeffs = 2 * b * ssm.n_v_heads as u64;
        total += (qkv + gate + core + coeffs) * f32_size;
    }
    // A gated attention output doubles the q projection.
    if cfg.attn_output_gate {
        total += b * cfg.q_dim() as u64 * 2 * f32_size;
    }
    // MoE holds one hidden vector per active expert per token.
    if let Some(moe) = &cfg.moe {
        let h = b * (moe.n_experts_used * moe.expert_ff) as u64;
        let routing = b * moe.n_experts as u64 + 2 * b * moe.n_experts_used as u64;
        let shared = 2 * b * moe.shared_expert_ff as u64;
        total += (h + routing + shared) * f32_size;
    }

    if hosts_output {
        // Logits dominate for a large vocabulary: one row for a lone
        // conversation, one per slot for a batched step (runtime::decode_rows).
        total += cfg.slots.max(1) as u64 * cfg.vocab_size as u64 * f32_size;
    }
    total += b * 4; // position ids
    // Split-attention scratch at its most splits (ops::attention_splits caps
    // them at 256): the decode's, a speculative verify's (one per verified
    // token, runtime::split_verify) and a batched step's (one per slot). The
    // verify's sits on every GPU, not only the head's: left out, a 35B-A3B
    // filled to the budget failed its first request with 16 MiB short.
    let slot_rows = if cfg.slots > 1 { cfg.slots } else { 0 };
    total += (1 + cfg.spec_rows + slot_rows) as u64 * (cfg.n_head * 256 * (cfg.head_dim + 2) * 4) as u64;
    // Hyper-connections widen the residual to `count` streams, and a mix
    // holds the normalized streams and their gate; the PLE layer's device
    // also keeps its key, gated value and embedding rows.
    if let Some(h) = &cfg.hc {
        let wide = b * (h.count * cfg.n_embd) as u64;
        total += ((h.count as u64 - 1) * b * cfg.n_embd as u64 + 2 * wide) * f32_size;
        if let Some(p) = &cfg.ple {
            total += (2 * wide + b * cfg.n_embd as u64 + b * (p.n_heads() * p.head_dim) as u64) * f32_size;
        }
    }
    // Batched MoE keeps every (token, expert) pair's output for the combine,
    // and the pairs' SwiGLU outputs quantized for the integer down projection.
    if let Some(moe) = &cfg.moe {
        total += b * (moe.n_experts_used * cfg.n_embd) as u64 * f32_size;
        total += b * (moe.n_experts_used * moe.expert_ff / 32 * 36) as u64;
    }
    // The QSA indexer's queries and keys.
    if let Some(ix) = &cfg.indexer {
        total += b * ((ix.heads + 1) * ix.dim) as u64 * f32_size;
    }
    // A prompt chunk's embedding rows, staged from a table in RAM
    // (runtime::EmbedStage; 16-bit rows at most), and their ids.
    total += b * cfg.n_embd as u64 * 2 + b * 4;
    // A prompt chunk's residual on its way to the next GPU (runtime::Handoff):
    // every GPU but the output's keeps a copy of the rows it passes on, and
    // one in the middle of a split receives into a buffer of its own. The
    // first also lands the next chunk's embedding and PLE rows early
    // (runtime::EarlyInputs).
    if !hosts_output {
        let width = cfg.hc.as_ref().map_or(1, |h| h.count) * cfg.n_embd;
        total += 2 * b * width as u64 * f32_size;
        total += b * cfg.n_embd as u64 * 2;
        if let Some(p) = &cfg.ple {
            total += b * (p.n_heads() * p.head_dim) as u64 * f32_size;
        }
    }

    total + total / 4 + cfg.qsa_scratch_bytes(batch, ctx)
}

/// Builds a placement, or explains precisely why the model will not fit.
pub fn plan(
    cfg: &Config,
    sizes: &WeightSizes,
    devices: &[Device],
    req: &PlacementRequest,
) -> Result<Placement> {
    if devices.is_empty() {
        return Err(CoreError::NoDevices);
    }

    let mut notes = Vec::new();
    let mut ctx = req.ctx.min(cfg.train_ctx.max(1));
    if ctx < req.ctx {
        notes.push(format!(
            "context clamped to {ctx}, the length this model was trained for"
        ));
    }

    // Devices are considered fastest-first so a single-GPU fit lands on the
    // best card, and a proportional split gives the fastest card the most work.
    let mut ordered: Vec<&Device> = devices.iter().collect();
    ordered.sort_by(|a, b| {
        b.perf_score()
            .partial_cmp(&a.perf_score())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.ordinal.cmp(&b.ordinal))
    });
    if let Some(main) = req.main_gpu {
        let i = ordered.iter().position(|d| d.ordinal == main).ok_or_else(|| CoreError::Other(format!(
            "--main-gpu {main} is not among the GPUs in use; list it in --gpus, or check `airun gpu`")))?;
        let d = ordered.remove(i);
        ordered.insert(0, d);
    }
    if !req.device_order.is_empty() {
        ordered.sort_by_key(|d| req.device_order.iter().position(|&o| o == d.ordinal).unwrap_or(usize::MAX));
    }

    let budgets: BTreeMap<i32, u64> = ordered
        .iter()
        .map(|d| (d.ordinal, d.free_mem.saturating_sub(req.reserve_bytes)))
        .collect();

    // Only the layers the forward pass runs get placed. Multi-token-prediction
    // blocks sit at the end of `block_count` but are never executed, so giving
    // them VRAM would both waste it and hand the runtime a layer index that has
    // no loaded weights behind it.
    let n_layers = cfg.n_run_layers();
    let gpu_layers = req.gpu_layers.unwrap_or(n_layers).min(n_layers);
    if gpu_layers < n_layers {
        return Err(CoreError::PartialOffloadUnsupported {
            requested: gpu_layers,
            total: n_layers,
        });
    }

    // What does not fit the GPUs goes to RAM (--alloc auto/memory), the KV
    // cache before weights: a pass reads every byte of a layer's weights but
    // only the filled cells of its cache, so a short conversation barely
    // touches a cache in RAM. Qwen3.8-27B NVFP4 on 5070 Ti + 5060 at -c
    // 262144: 13 layers' weights in RAM ran at 15.8 tok/s.
    let attention: Vec<usize> = (0..n_layers)
        .filter(|&l| cfg.layer_kind(l) == crate::config::LayerKind::Attention)
        .collect();
    // MoE included: the expert plan (loader.rs) sizes its VRAM slots on the
    // caches it counts on moving here. Qwen4-35B-A3B on an 8 GB GPU at -c
    // 262144 --kv-type q8_0 left room for fewer than its 8 active experts.
    let kv_to_ram = kv_spills(cfg, req.alloc) && !attention.is_empty();
    // The caches the expert plan counted on leaving VRAM: without them in
    // RAM the plan fits only by eating the planner's margin, and the GPU
    // spills into shared memory (Qwen4-35B-A3B at -c 262144 --kv-type q8_0
    // on an 8 GB GPU: 25 instead of 55 tok/s).
    let forced = if kv_to_ram { req.kv_ram_min.min(attention.len() * cfg.slots.max(1)) } else { 0 };
    let place = |ctx: usize, notes: Vec<String>| {
        if forced == 0 {
            let first = try_place(cfg, sizes, &ordered, &budgets, req, ctx, notes.clone(), &[], !kv_to_ram);
            if first.is_ok() || !kv_to_ram {
                return first;
            }
        }
        // The fewest caches that, moved, let the rest fit (see kv_spill_order).
        let order = kv_spill_order(&attention, cfg.slots);
        let others = (cfg.slots.max(1) - 1) * attention.len();
        for k in forced.max(1)..=order.len() {
            let Ok(p) = try_place(cfg, sizes, &ordered, &budgets, req, ctx, notes.clone(), &order[..k], false)
            else { continue };
            // While slot 0 keeps its cache, lay the layers out with every
            // other slot's in RAM, then bring back what the GPUs still hold
            // (unspill_kv): the fewest caches moved hold the other slots'
            // in VRAM at the cost of layers on the fastest GPU. 27B, --parallel
            // 4 -c 248144, 128k prompt: 30 of 64 layers on the 5070 Ti, prefill
            // 1652 t/s, decode 70.9; laid out without them, 40 layers and the
            // head there.
            let p = if k < others && std::env::var("AIRUN_KV_RAM_FEWEST").is_err() {
                try_place(cfg, sizes, &ordered, &budgets, req, ctx, notes.clone(), &order[..others], false)
                    .unwrap_or(p)
            } else {
                p
            };
            return Ok(unspill_kv(p, cfg, ctx, forced));
        }
        // Then weights too. The cache goes back to VRAM first: weights in
        // RAM are read from DDR by the CPU (cpu.rs), a cache in RAM crosses
        // PCIe every pass, growing with the conversation (27B on one RTX 5060
        // behind PCIe 3.0 x1: 78 MB a token at 4096 cells, ~100 ms).
        try_place(cfg, sizes, &ordered, &budgets, req, ctx, notes.clone(), &[], true)
            .or_else(|_| try_place(cfg, sizes, &ordered, &budgets, req, ctx, notes,
                &kv_spill_order(&attention, cfg.slots), true))
    };

    // Shrink the context until the plan fits, if permitted. Each attempt is a
    // full placement, so what succeeds is exactly what will be allocated.
    loop {
        match place(ctx, notes.clone()) {
            Ok(mut p) => {
                kv_ram_note(&mut p, cfg, req.alloc);
                return Ok(p);
            }
            Err(shortfall) => {
                let min_ctx = 512;
                if !req.allow_ctx_shrink || ctx <= min_ctx {
                    let total_budget: u64 = budgets.values().sum();
                    return Err(CoreError::DoesNotFit {
                        model: cfg.name.clone(),
                        needed: shortfall.needed,
                        available: total_budget,
                        ctx,
                        detail: shortfall.detail,
                        hint: if req.alloc.spills() {
                            "a smaller --ctx-size, a more compact --kv-type (q4_0), a more compact quantization,                              or adding a GPU with --gpus".into()
                        } else {
                            "--alloc auto to keep what the GPUs cannot hold in RAM (slower, but it runs), a                              smaller --ctx-size, a more compact quantization, or adding a GPU with --gpus".into()
                        },
                    });
                }
                let next = (ctx / 2).max(min_ctx);
                notes.push(format!(
                    "context {ctx} did not fit ({}), retrying at {next}",
                    airun_cuda::human_bytes(shortfall.needed.saturating_sub(
                        budgets.values().sum::<u64>()
                    ))
                ));
                ctx = next;
            }
        }
    }
}

/// Whether `alloc` lets the planner keep KV caches of attention layers in RAM
/// (read through a VRAM stage each pass) for this model.
pub fn kv_spills(cfg: &Config, alloc: AllocMode) -> bool {
    alloc.spills() && cfg.kv_type.row_bytes(cfg.head_dim) % 4 == 0
        && std::env::var("AIRUN_NO_KV_RAM").is_err()
}

/// The order (slot, layer) KV caches go to RAM in: the last slot's first,
/// from its last attention layer (they sit with the output head on the
/// fastest GPU) back, then the slot before. One cache at a time, so the plan
/// moves no more than the GPUs miss, and slot 0, where a lone conversation
/// runs, is the last to lose its cache. Whole layers (every slot's cache of
/// one) left slot 0 of `--parallel 4 -c 248144` on the 27B with 2 caches
/// in RAM and unused VRAM on the other GPU.
fn kv_spill_order(attention: &[usize], slots: usize) -> Vec<(usize, usize)> {
    (0..slots.max(1)).rev().flat_map(|s| attention.iter().rev().map(move |&l| (s, l))).collect()
}

/// Brings KV caches a plan put in RAM back to VRAM on every GPU with room
/// for them, slot 0's first, without moving a layer. The last one on a GPU
/// always fits: its stage, then freed, is the size of one cache. At least
/// `keep` caches stay in RAM across the plan.
fn unspill_kv(mut p: Placement, cfg: &Config, ctx: usize, keep: usize) -> Placement {
    let one = cfg.kv_stage_bytes(ctx);
    let mut in_ram: usize = p.shards.iter().map(|s| s.kv_ram_cells.len()).sum();
    for s in &mut p.shards {
        s.kv_ram_cells.sort();
        while let Some(&cell) = s.kv_ram_cells.first() {
            if in_ram <= keep {
                break;
            }
            let freed = if s.kv_ram_cells.len() == 1 { s.kv_stage_bytes } else { 0 };
            if s.headroom() + (freed as i64) < one as i64 {
                break;
            }
            s.kv_ram_cells.retain(|&c| c != cell);
            in_ram -= 1;
            s.kv_bytes += one;
            s.kv_ram_bytes -= one;
            if s.kv_ram_cells.is_empty() {
                s.kv_stage_bytes = 0;
            }
        }
        // Back in spill order (the last slot's last layer first), for the report.
        s.kv_ram_cells.sort_by(|a, b| b.cmp(a));
    }
    p
}

/// The plan's note on KV caches it keeps in RAM, if any.
fn kv_ram_note(p: &mut Placement, cfg: &Config, alloc: AllocMode) {
    let cells: Vec<(usize, usize)> = p.shards.iter().flat_map(|s| s.kv_ram_cells.iter().copied()).collect();
    if cells.is_empty() {
        return;
    }
    let n_attn = (0..cfg.n_run_layers()).filter(|&l| cfg.layer_kind(l) == crate::config::LayerKind::Attention).count();
    let slots = cfg.slots.max(1);
    if slots == 1 {
        p.notes.push(format!(
            "the KV cache of {} of {n_attn} attention layers stays in RAM (--alloc {}): each pass copies the \
             filled cells to VRAM, so decoding slows as the conversation grows; a smaller -c (or leaving -c \
             out, which picks the largest that fits) keeps it all in VRAM",
            cells.len(), alloc.name()));
    } else {
        let in_vram = (0..slots).filter(|&s| !cells.iter().any(|c| c.0 == s)).count();
        p.notes.push(format!(
            "{} of the {} per-slot layer caches stay in RAM (--alloc {}); slots with their whole cache in \
             VRAM: {in_vram} of {slots}, which take requests first. A conversation on another slot slows as it grows \
             (each pass copies its filled cells to VRAM); fewer --parallel or a smaller -c keeps every slot \
             in VRAM",
            cells.len(), n_attn * slots, alloc.name()));
    }
}

struct Shortfall {
    needed: u64,
    detail: String,
}

fn try_place(
    cfg: &Config,
    sizes: &WeightSizes,
    ordered: &[&Device],
    budgets: &BTreeMap<i32, u64>,
    req: &PlacementRequest,
    ctx: usize,
    mut notes: Vec<String>,
    kv_ram: &[(usize, usize)],
    spill: bool,
) -> std::result::Result<Placement, Shortfall> {
    // Per-layer state depends on what the layer is: softmax-attention layers
    // carry a KV cache that scales with context, linear-attention layers a
    // recurrent state that does not, and MTP layers are never run. The
    // (slot, layer) caches in `kv_ram` keep their KV cells in RAM, the rest
    // of the layer's state stays in VRAM.
    let moved = cfg.kv_stage_bytes(ctx);
    let moved_of = |l: usize| kv_ram.iter().filter(|c| c.1 == l).count() as u64 * moved;
    let per_layer_state = |l: usize| -> u64 {
        if l >= cfg.n_run_layers() {
            return 0;
        }
        match cfg.layer_kind(l) {
            crate::config::LayerKind::Attention => cfg.kv_bytes_per_layer(ctx) - moved_of(l),
            crate::config::LayerKind::LinearAttention => cfg.ssm_bytes_per_layer(),
        }
    };
    // The VRAM copy those caches are read through, charged to the last of
    // them while the layers are spread (and then to every GPU holding any).
    let stage = if kv_ram.is_empty() { 0 } else { cfg.kv_stage_bytes(ctx) };
    let stage_layer = kv_ram.iter().map(|c| c.1).max();
    let state_cost = |l: usize| per_layer_state(l) + if Some(l) == stage_layer { stage } else { 0 };

    let n_layers = cfg.n_run_layers();
    let layer_cost: Vec<u64> = (0..n_layers)
        .map(|l| sizes.per_layer.get(l).copied().unwrap_or(0) + state_cost(l))
        .collect();
    let fixed = sizes.embedding + sizes.output + sizes.other;
    let total_needed: u64 = layer_cost.iter().sum::<u64>() + fixed;
    let mut batch = req.batch;
    // Layers whose weights end up in RAM (see spill_to_ram).
    let mut ram: Vec<usize> = Vec::new();

    // Which devices to use, and how many layers each takes.
    let assignment: Vec<(i32, usize)> = match &req.split {
        SplitMode::Single(target) => {
            let dev = ordered
                .iter()
                .find(|d| d.ordinal == *target)
                .copied()
                .ok_or_else(|| Shortfall {
                    needed: total_needed,
                    detail: format!("GPU {target} was requested but is not available"),
                })?;
            let budget = budgets.get(&dev.ordinal).copied().unwrap_or(0);
            if spill && req.alloc.spills() && cfg.moe.is_none() && total_needed + scratch_bytes(cfg, batch, ctx, true) > budget {
                match spill_to_ram(&[dev], &budgets, &layer_cost, sizes, cfg, batch, ctx, &state_cost) {
                    Some((a, r)) => {
                        notes.push(format!(
                            "GPU {} holds {} of {n_layers} layers; the other {} stay in RAM (--alloc {})",
                            dev.ordinal, n_layers - r.len(), r.len(), req.alloc.name()));
                        ram = r;
                        a
                    }
                    None => vec![(dev.ordinal, n_layers)],
                }
            } else {
                vec![(dev.ordinal, n_layers)]
            }
        }
        SplitMode::Manual(fractions) | SplitMode::Experts(fractions) => {
            if fractions.len() != ordered.len() {
                return Err(Shortfall {
                    needed: total_needed,
                    detail: format!(
                        "--tensor-split has {} values but {} GPUs are selected",
                        fractions.len(),
                        ordered.len()
                    ),
                });
            }
            let sum: f32 = fractions.iter().sum();
            if sum <= 0.0 {
                return Err(Shortfall {
                    needed: total_needed,
                    detail: "--tensor-split values must add up to more than zero".into(),
                });
            }
            if matches!(req.split, SplitMode::Manual(_)) {
                notes.push("layer split taken from --tensor-split".to_string());
            }
            split_by_fraction(ordered, fractions, sum, n_layers)
        }
        SplitMode::Auto => {
            // One GPU is always better when the model fits: no activation ever
            // crosses PCIe, which matters most on consumer cards with no P2P.
            let fits = |d: &Device, b: usize| {
                budgets.get(&d.ordinal).copied().unwrap_or(0) >= total_needed + scratch_bytes(cfg, b, ctx, true)
            };
            // The fastest card with a smaller prefill batch beats a slower one
            // at the full batch: the batch only sets how many prompt tokens go
            // through per pass, while the card sets every decode step.
            let fastest = ordered.first().copied();
            let shrunk = fastest.and_then(|d| {
                let mut b = req.batch;
                while b > 128 && !fits(d, b) {
                    b = (b / 2).max(128);
                }
                (b < req.batch && fits(d, b)).then_some((d, b))
            });
            // ...unless another card is as fast: then a split keeps the full
            // batch at no decode cost (each card runs its layers at the same
            // speed) and the prefill pipelines across both. Two RTX 5060 Ti on
            // the 27B: a 4k prompt at 3163 tok/s split, 1769 on one card at
            // the halved batch, decode 26.4 against 26.5.
            let twin = fastest.is_some_and(|f| ordered.iter().skip(1)
                .any(|d| d.perf_score() >= 0.9 * f.perf_score() && f.perf_score() >= 0.9 * d.perf_score()));
            // ...or unless the full batch fits once the embedding and a layer
            // or two leave for a slower card: the batch is worth more to a
            // prompt than those layers cost a decode step. Qwen3.8-27B NVFP4
            // at 8k context on a 5070 Ti + 5060 Ti, layer 0 and the embedding
            // on the 5060 Ti: 2048 prompt tokens at 3922 tok/s against 2670
            // at a batch of 128 on the 5070 Ti alone, decode 46.1 against
            // 48.5. More layers than that on a card with half the bandwidth
            // and the decode pays more than the prompt gains.
            let edge = shrunk
                .filter(|_| !twin && req.main_gpu.is_none() && req.alloc != AllocMode::Memory
                    && !cfg.tied_embeddings && ordered.len() > 1)
                .and_then(|_| fill_fastest_last(ordered, &budgets, &layer_cost, sizes, cfg, req.batch, ctx))
                .filter(|a| a.last().is_some_and(|&(_, fast)| n_layers - fast <= (n_layers / 32).max(1)));
            // With a main GPU named, "the fastest" means it.
            let single = if fastest.is_some_and(|d| fits(d, req.batch)) {
                fastest
            } else if req.main_gpu.is_some() || edge.is_some() {
                None
            } else if let Some((d, b)) = shrunk.filter(|_| !twin) {
                batch = b;
                notes.push(format!("prefill batch reduced to {b} so the model stays on the fastest GPU"));
                Some(d)
            } else {
                ordered.iter().copied().find(|d| fits(d, req.batch))
            };
            if let Some(d) = single {
                notes.push(format!(
                    "whole model fits on GPU {} ({}), keeping it on one device to avoid \
                     cross-GPU transfers",
                    d.ordinal, d.name
                ));
                vec![(d.ordinal, n_layers)]
            } else if let Some(a) = edge {
                notes.push(format!(
                    "GPU {} (the fastest) holds all but the first {} layer(s) and the embedding, which sit on \
                     another GPU so the prefill keeps its batch of {}",
                    ordered[0].ordinal, n_layers - a.last().map_or(0, |&(_, fast)| fast), req.batch));
                a
            } else {
                let caps: Vec<f32> = ordered
                    .iter()
                    .map(|d| budgets.get(&d.ordinal).copied().unwrap_or(0) as f32)
                    .collect();
                let sum: f32 = caps.iter().sum();
                if sum <= 0.0 {
                    return Err(Shortfall {
                        needed: total_needed,
                        detail: "no GPU has free memory after the reserve".into(),
                    });
                }
                // Fill the fastest GPU first, the next with what is left, and
                // so on. A decode step runs the shards one after another, so a
                // layer on a card with half the bandwidth costs twice as much
                // there; splitting in proportion to free VRAM (as before) put
                // half the 27B on a 5060 Ti that has half a 5070 Ti's
                // bandwidth. A pipelined prefill also wins: its pace is the
                // slower shard's, and the slow card now holds the least.
                //
                // Between cards of the same speed it is the other way round:
                // decode costs the same wherever a layer runs, and the prefill
                // pipeline goes at the pace of the busier card, so the layers
                // are shared in proportion to free VRAM. Filling the first of
                // two RTX 5060 Ti left the second the output head alone: a
                // 4k prompt at 1936 tok/s, against 3163 split in halves.
                let best = ordered.iter().map(|d| d.perf_score()).fold(0.0, f64::max);
                let twins = ordered.iter().all(|d| d.perf_score() >= 0.9 * best);
                let balanced = (twins && req.alloc != AllocMode::Memory)
                    .then(|| split_by_fraction(ordered, &caps, sum, n_layers))
                    .filter(|a| fits_budgets(a, &budgets, &layer_cost, sizes, cfg, batch, ctx));
                // Between unequal cards the fastest takes the end of the model:
                // the output head is read whole every token (and once more per
                // MTP draft), while the embedding at the start is only gathered
                // from. Qwen3.8-27B NVFP4 (874 MB Q5_K head) on 5070 Ti + 5060,
                // MTP 3, 128k context: 44.1 -> 52.2 tok/s. A tied head needs
                // the table on both ends, so those keep the old order.
                let fast_last = (!twins && req.main_gpu.is_none() && req.alloc != AllocMode::Memory
                    && !cfg.tied_embeddings)
                    .then(|| fill_fastest_last(ordered, &budgets, &layer_cost, sizes, cfg, batch, ctx))
                    .flatten()
                    .map(|a| share_twins(a, ordered, &budgets, &layer_cost, sizes, cfg, batch, ctx));
                let fast_last_used = fast_last.is_some();
                match balanced.or(fast_last).or_else(|| fill_fastest_first(ordered, &budgets, &layer_cost, sizes, cfg,
                    batch, ctx, req.alloc != AllocMode::Memory)) {
                    Some(a) if fast_last_used => {
                        notes.push(format!(
                            "model exceeds any single GPU; GPU {} (the fastest) holds the output head and the \
                             last layers, the others the first layers and the embedding",
                            ordered[0].ordinal));
                        a
                    }
                    Some(a) => {
                        notes.push(format!(
                            "model exceeds any single GPU; filling GPU {} ({}) first",
                            ordered[0].ordinal,
                            if req.main_gpu.is_some() { "--main-gpu" } else { "the fastest" }));
                        a
                    }
                    None if spill && req.alloc.spills() && cfg.moe.is_none() => {
                        match spill_to_ram(ordered, &budgets, &layer_cost, sizes, cfg, batch, ctx, &state_cost) {
                            Some((a, r)) => {
                                notes.push(format!(
                                    "the GPUs hold {} of {n_layers} layers; the other {} stay in RAM and run on \
                                     GPU {} (--alloc {}; --alloc gpu keeps everything in VRAM)",
                                    n_layers - r.len(), r.len(), ordered[0].ordinal, req.alloc.name()));
                                ram = r;
                                a
                            }
                            None => return Err(Shortfall {
                                needed: total_needed,
                                detail: "even with the weights in RAM, the KV cache does not fit the GPUs".into(),
                            }),
                        }
                    }
                    None => {
                        notes.push(
                            "model exceeds any single GPU; splitting layers in proportion to free VRAM"
                                .to_string(),
                        );
                        split_by_fraction(ordered, &caps, sum, n_layers)
                    }
                }
            }
        }
    };

    // Materialise shards, then verify each against its budget.
    let mut shards = Vec::new();
    let mut next_layer = 0usize;
    let n_shards = assignment.len();

    for (i, (ordinal, count)) in assignment.iter().enumerate() {
        let device = ordered.iter().find(|d| d.ordinal == *ordinal).unwrap();
        let layers: Vec<usize> = (next_layer..next_layer + count).collect();
        next_layer += count;

        // The embedding sits with layer 0 and the output head with the last
        // layer, so neither adds a crossing.
        let hosts_embedding = i == 0;
        let hosts_output = i == n_shards - 1;

        let ram_layers: Vec<usize> = layers.iter().copied().filter(|l| ram.contains(l)).collect();
        let ram_bytes: u64 = ram_layers.iter().map(|&l| sizes.per_layer[l]).sum();
        let weight_bytes: u64 = layers.iter().map(|&l| sizes.per_layer[l]).sum::<u64>() - ram_bytes
            + if hosts_embedding { sizes.embedding } else { 0 }
            + if hosts_output {
                sizes.output + sizes.other
            } else {
                0
            };

        shards.push(Shard {
            device: *ordinal,
            device_name: device.name.clone(),
            layers: layers.clone(),
            weight_bytes,
            kv_bytes: layers.iter().map(|&l| per_layer_state(l)).sum(),
            scratch_bytes: scratch_bytes(cfg, batch, ctx, hosts_output),
            budget_bytes: budgets.get(ordinal).copied().unwrap_or(0),
            hosts_embedding,
            hosts_output,
            staging_bytes: staging_for(&ram_layers, sizes),
            ram_layers,
            ram_bytes,
            kv_stage_bytes: if kv_ram.iter().any(|c| layers.contains(&c.1)) { stage } else { 0 },
            kv_ram_bytes: layers.iter().map(|&l| moved_of(l)).sum(),
            kv_ram_cells: kv_ram.iter().copied().filter(|c| layers.contains(&c.1)).collect(),
            disk_layers: Vec::new(),
            disk_bytes: 0,
            ffn_cpu_cols: 0,
            ffn_stage_bytes: 0,
        });
    }

    // A tied output head reads the embedding table, so both must be on the same
    // device. Splitting across GPUs would mean copying the table twice.
    if cfg.tied_embeddings && shards.len() > 1 {
        let embed_dev = shards[0].device;
        let out_dev = shards[shards.len() - 1].device;
        if embed_dev != out_dev {
            let last = shards.len() - 1;
            shards[last].weight_bytes += sizes.embedding;
            notes.push(format!(
                "output projection is tied to the embedding table, so a {} copy is \
                 mirrored onto GPU {out_dev}",
                airun_cuda::human_bytes(sizes.embedding)
            ));
        }
    }

    if let Some(bad) = shards.iter().find(|s| s.headroom() < 0) {
        return Err(Shortfall {
            needed: total_needed + shards.iter().map(|s| s.scratch_bytes).sum::<u64>(),
            detail: format!(
                "GPU {} is short by {} ({} needed, {} budget after reserve)",
                bad.device,
                airun_cuda::human_bytes(bad.headroom().unsigned_abs()),
                airun_cuda::human_bytes(bad.total_bytes()),
                airun_cuda::human_bytes(bad.budget_bytes),
            ),
        });
    }

    // Drop GPUs a proportional split left with nothing to do.
    shards.retain(|s| !s.layers.is_empty() || s.hosts_embedding || s.hosts_output);

    if shards.len() > 1 {
        notes.push(format!(
            "{} activation handoff(s) per forward pass between GPUs",
            shards.len() - 1
        ));
    }

    Ok(Placement { shards, ctx, batch, notes })
}

/// Contiguous layer runs that fill each GPU in `ordered` (fastest first) up
/// to its budget before the next takes any. With `fewest`, a GPU that can
/// hold everything left (with the output head) takes it and the rest are not
/// used: a third card that two already make unnecessary only adds a crossing
/// (`--alloc auto`). Without it every GPU takes at least one layer (`--alloc
/// memory`: the GPUs the user listed). None if the GPUs run out, so the
/// caller can fall back.
fn fill_fastest_first(
    ordered: &[&Device],
    budgets: &BTreeMap<i32, u64>,
    layer_cost: &[u64],
    sizes: &WeightSizes,
    cfg: &Config,
    batch: usize,
    ctx: usize,
    fewest: bool,
) -> Option<Vec<(i32, usize)>> {
    let n_layers = layer_cost.len();
    let mut out = Vec::with_capacity(ordered.len());
    let mut next = 0usize;
    for (i, d) in ordered.iter().enumerate() {
        let budget = budgets.get(&d.ordinal).copied().unwrap_or(0);
        let embed = if i == 0 { sizes.embedding } else { 0 };
        let rest: u64 = layer_cost[next..].iter().sum();
        let last = i + 1 == ordered.len();
        if (fewest || last) && embed + rest + sizes.output + sizes.other + scratch_bytes(cfg, batch, ctx, true) <= budget {
            out.push((d.ordinal, n_layers - next));
            return Some(out);
        }
        if last {
            return None;
        }
        let mut used = embed + scratch_bytes(cfg, batch, ctx, false);
        let start = next;
        let room = if fewest { n_layers } else { n_layers - (ordered.len() - 1 - i) };
        while next < room && used + layer_cost[next] <= budget {
            used += layer_cost[next];
            next += 1;
        }
        out.push((d.ordinal, next - start));
    }
    None
}

/// Contiguous layer runs filled from the END of the model: the fastest GPU in
/// `ordered` takes the output head and as many of the last layers as fit, the
/// next the layers before those, and so on; whichever GPU can hold everything
/// left (with the embedding) takes it and ends the split. Returned in layer
/// order (slowest GPU first). None if the GPUs run out.
fn fill_fastest_last(
    ordered: &[&Device],
    budgets: &BTreeMap<i32, u64>,
    layer_cost: &[u64],
    sizes: &WeightSizes,
    cfg: &Config,
    batch: usize,
    ctx: usize,
) -> Option<Vec<(i32, usize)>> {
    let mut end = layer_cost.len(); // layers 0..end are still unplaced
    let mut out = Vec::with_capacity(ordered.len());
    for (i, d) in ordered.iter().enumerate() {
        let budget = budgets.get(&d.ordinal).copied().unwrap_or(0);
        let head = if i == 0 { sizes.output + sizes.other } else { 0 };
        let scratch = scratch_bytes(cfg, batch, ctx, i == 0);
        let rest: u64 = layer_cost[..end].iter().sum();
        if head + scratch + rest + sizes.embedding <= budget {
            out.push((d.ordinal, end));
            out.reverse();
            return Some(out);
        }
        if i + 1 == ordered.len() {
            return None;
        }
        // Keep layer 0 for a later GPU: it holds the embedding.
        let mut used = head + scratch;
        let stop = end;
        while end > 1 && used + layer_cost[end - 1] <= budget {
            used += layer_cost[end - 1];
            end -= 1;
        }
        out.push((d.ordinal, stop - end));
    }
    None
}

/// Shares the layers a [`fill_fastest_last`] split gave the slower GPUs (every
/// entry but the last, which holds the output head) evenly when they are twins
/// (perf within 10%). Filled one after the other, the first of them took all
/// it could hold and the next only the rest: Qwen4-35B-A3B on a 5070 Ti and
/// two RTX 5060 Ti held 15, 20 and 5 layers, and a prompt went through the
/// pipeline at the pace of the 20 (~470 ms a 2048-token chunk against ~300
/// and ~140 on the others). Between twins a layer costs a decode step the
/// same wherever it runs, and the GPUs in use (the handoffs) stay as the fill
/// chose them. An odd layer goes nearer the head, away from the embedding's
/// GPU, which also gathers the prompt's rows.
fn share_twins(
    a: Vec<(i32, usize)>,
    ordered: &[&Device],
    budgets: &BTreeMap<i32, u64>,
    layer_cost: &[u64],
    sizes: &WeightSizes,
    cfg: &Config,
    batch: usize,
    ctx: usize,
) -> Vec<(i32, usize)> {
    let m = a.len().saturating_sub(1);
    if m < 2 {
        return a;
    }
    let perf = |o: i32| ordered.iter().find(|d| d.ordinal == o).map_or(0.0, |d| d.perf_score());
    let (lo, hi) = a[..m].iter().fold((f64::MAX, 0.0f64), |(l, h), &(o, _)| (l.min(perf(o)), h.max(perf(o))));
    if lo < 0.9 * hi {
        return a;
    }
    let end: usize = a[..m].iter().map(|&(_, c)| c).sum();
    if end < m {
        return a;
    }
    let fits = |o: i32, from: usize, to: usize| {
        layer_cost[from..to].iter().sum::<u64>() + scratch_bytes(cfg, batch, ctx, false)
            + if from == 0 { sizes.embedding } else { 0 }
            <= budgets.get(&o).copied().unwrap_or(0)
    };
    // The smallest largest share that fits: from the GPU before the head
    // down, each takes as many layers as fit up to it, and the embedding's
    // GPU the rest (at least layer 0).
    for cap in end.div_ceil(m)..=end {
        let mut counts = vec![0usize; m];
        let mut top = end;
        for j in (1..m).rev() {
            let mut k = cap.min(top - 1);
            while k > 0 && !fits(a[j].0, top - k, top) {
                k -= 1;
            }
            counts[j] = k;
            top -= k;
        }
        if top <= cap && fits(a[0].0, 0, top) {
            counts[0] = top;
            return a[..m].iter().zip(counts).map(|(&(o, _), c)| (o, c)).chain(std::iter::once(a[m])).collect();
        }
    }
    a
}

/// Whether a layer assignment (counts per GPU, in layer order) fits
/// each GPU's budget, the first holding the embedding and the last the
/// output head.
fn fits_budgets(
    assignment: &[(i32, usize)],
    budgets: &BTreeMap<i32, u64>,
    layer_cost: &[u64],
    sizes: &WeightSizes,
    cfg: &Config,
    batch: usize,
    ctx: usize,
) -> bool {
    let mut next = 0;
    let last = assignment.len().saturating_sub(1);
    assignment.iter().enumerate().all(|(i, &(ordinal, count))| {
        let layers: u64 = layer_cost[next..next + count].iter().sum();
        next += count;
        let used = layers + scratch_bytes(cfg, batch, ctx, i == last)
            + if i == 0 { sizes.embedding } else { 0 }
            + if i == last { sizes.output + sizes.other } else { 0 };
        used <= budgets.get(&ordinal).copied().unwrap_or(0)
    })
}

/// VRAM to stage the largest of `ram_layers` (plus room for the per-tensor
/// alignment the loader adds).
fn staging_for(ram_layers: &[usize], sizes: &WeightSizes) -> u64 {
    ram_layers.iter().map(|&l| sizes.per_layer[l] + (64 << 10)).max().unwrap_or(0)
}

/// A layout for a model the GPUs cannot hold: every GPU but the main one
/// (`ordered[0]`) filled with whole layers from the end of the model, the
/// main GPU running the rest, of which those that do not fit keep their
/// weights in RAM. The main GPU runs them because it is filled first and is
/// expected to have the fastest host link (a slow slot reads RAM at a few
/// GB/s). Their KV caches stay in its VRAM, so the context is kept. Returns
/// the layer counts per GPU in order and the layers in RAM, or None when
/// even then the main GPU cannot hold its share.
fn spill_to_ram(
    ordered: &[&Device],
    budgets: &BTreeMap<i32, u64>,
    layer_cost: &[u64],
    sizes: &WeightSizes,
    cfg: &Config,
    batch: usize,
    ctx: usize,
    state: &dyn Fn(usize) -> u64,
) -> Option<(Vec<(i32, usize)>, Vec<usize>)> {
    let n_layers = layer_cost.len();
    let mut counts = vec![0usize; ordered.len()];
    let mut end = n_layers;
    // The other GPUs, last first, take layers from the end.
    for i in (1..ordered.len()).rev() {
        let last = i + 1 == ordered.len();
        let budget = budgets.get(&ordered[i].ordinal).copied().unwrap_or(0);
        let mut used = scratch_bytes(cfg, batch, ctx, last) + if last { sizes.output + sizes.other } else { 0 };
        while end > 1 && used + layer_cost[end - 1] <= budget {
            used += layer_cost[end - 1];
            end -= 1;
            counts[i] += 1;
        }
    }
    // The main GPU runs layers 0..end; move weights to RAM from the end of
    // that range until its share fits.
    let only = ordered.len() == 1;
    let budget = budgets.get(&ordered[0].ordinal).copied().unwrap_or(0);
    let fixed = sizes.embedding + scratch_bytes(cfg, batch, ctx, only) + if only { sizes.output + sizes.other } else { 0 };
    let states: u64 = (0..end).map(state).sum();
    let mut resident: u64 = (0..end).map(|l| sizes.per_layer[l]).sum();
    let mut ram = Vec::new();
    let mut first_ram = end;
    loop {
        let staging = staging_for(&ram, sizes);
        if fixed + states + resident + staging <= budget {
            break;
        }
        if first_ram == 0 {
            return None;
        }
        first_ram -= 1;
        resident -= sizes.per_layer[first_ram];
        ram.insert(0, first_ram);
    }
    counts[0] = end;
    let mut out: Vec<(i32, usize)> = ordered.iter().zip(&counts).map(|(d, &c)| (d.ordinal, c)).collect();
    out.retain(|&(_, c)| c > 0);
    Some((out, ram))
}

/// Moves the layers kept in RAM that do not fit `ram_budget` bytes of pinned
/// memory to the disk (`--disk-offload`): the first ones, in run order, stay
/// pinned, the rest are read from the file. Returns the bytes moved.
pub fn spill_to_disk(placement: &mut Placement, sizes: &WeightSizes, ram_budget: u64) -> u64 {
    let mut pinned = 0u64;
    let mut moved = 0u64;
    for s in &mut placement.shards {
        s.disk_layers.clear();
        s.disk_bytes = 0;
        for &l in &s.ram_layers {
            let b = sizes.per_layer[l];
            if pinned + b <= ram_budget {
                pinned += b;
            } else {
                s.disk_layers.push(l);
                s.disk_bytes += b;
                moved += b;
            }
        }
    }
    moved
}

/// Bytes of weights the plan keeps in RAM, across all shards.
pub fn ram_weight_bytes(placement: &Placement) -> u64 {
    placement.shards.iter().map(|s| s.ram_bytes).sum()
}

/// Splits `n_layers` into contiguous runs proportional to `weights`.
///
/// Uses largest-remainder so the parts always sum to exactly `n_layers`, which
/// naive rounding does not guarantee.
fn split_by_fraction(
    ordered: &[&Device],
    weights: &[f32],
    sum: f32,
    n_layers: usize,
) -> Vec<(i32, usize)> {
    let exact: Vec<f64> = weights
        .iter()
        .map(|w| (*w as f64 / sum as f64) * n_layers as f64)
        .collect();

    let mut counts: Vec<usize> = exact.iter().map(|e| e.floor() as usize).collect();
    let mut remainder = n_layers - counts.iter().sum::<usize>();

    let mut order: Vec<usize> = (0..counts.len()).collect();
    order.sort_by(|&a, &b| {
        let fa = exact[a] - exact[a].floor();
        let fb = exact[b] - exact[b].floor();
        fb.partial_cmp(&fa).unwrap_or(std::cmp::Ordering::Equal)
    });
    for &i in order.iter() {
        if remainder == 0 {
            break;
        }
        counts[i] += 1;
        remainder -= 1;
    }

    ordered
        .iter()
        .zip(counts)
        .map(|(d, c)| (d.ordinal, c))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(ordinal: i32, free_gb: u64, sms: i32, bus: i32) -> Device {
        Device {
            ordinal,
            name: format!("GPU{ordinal}"),
            cc_major: 12,
            cc_minor: 0,
            sm_count: sms,
            warp_size: 32,
            max_threads_per_block: 1024,
            max_threads_per_sm: 1536,
            l2_cache_bytes: 0,
            mem_bus_width_bits: bus,
            shared_mem_per_block: 49152,
            shared_mem_per_sm: 102400,
            total_mem: free_gb << 30,
            free_mem: free_gb << 30,
            async_engine_count: 1,
            unified_addressing: true,
            integrated: false,
            pci_domain_id: 0,
            pci_bus_id: ordinal,
            pci_device_id: 0,
            uuid: [0; 16],
        }
    }

    fn config(n_layers: usize) -> Config {
        Config {
            architecture: crate::config::Architecture::Qwen3Dense,
            arch_name: "qwen3".into(),
            name: "test".into(),
            n_layers,
            n_embd: 2048,
            n_head: 16,
            n_head_kv: 8,
            head_dim: 128,
            ffn_len: 6144,
            vocab_size: 151936,
            train_ctx: 40960,
            rms_eps: 1e-6,
            rope: airun_cuda::ops::RopeParams::plain(1e6, 1.0),
            rope_dim: 128,
            sliding_window: 0,
            tied_embeddings: true,
            has_qk_norm: true,
            nextn_predict_layers: 0,
            ssm: None,
            moe: None,
            full_attention_interval: 0,
            attn_output_gate: false,
            ffn_norm_name: "ffn_norm",
            kv_type: Default::default(),
            slots: 1,
            spec_rows: 0,
            hc: None,
            ple: None,
            ssm_gate_sigmoid: false,
            indexer: None,
        }
    }

    fn sizes(n_layers: usize, per_layer_mb: u64) -> WeightSizes {
        WeightSizes {
            per_layer: vec![per_layer_mb << 20; n_layers],
            embedding: 600 << 20,
            output: 0,
            other: 1 << 20,
        }
    }

    #[test]
    fn a_model_that_fits_stays_on_one_gpu() {
        let cfg = config(28);
        let sz = sizes(28, 50); // 1.4 GiB of layers
        let devs = vec![device(0, 15, 70, 256), device(1, 15, 36, 128)];
        let p = plan(&cfg, &sz, &devs, &PlacementRequest::default()).unwrap();

        assert_eq!(p.shards.len(), 1, "should not split a model that fits");
        // The faster card wins: more SMs and a wider bus.
        assert_eq!(p.shards[0].device, 0);
        assert_eq!(p.shards[0].layers.len(), 28);
        assert_eq!(p.crossings(), 0);
    }

    /// Two cards with the same memory, one with half the SMs and bus: the
    /// fast one is filled first and the slow one takes only the rest. The
    /// split used to follow free memory, which here meant half and half.
    #[test]
    fn an_oversized_model_fills_the_fastest_gpu_first() {
        let cfg = config(40);
        let sz = sizes(40, 500); // ~19.5 GiB, over any single card
        let devs = vec![device(0, 15, 70, 256), device(1, 15, 36, 128)];
        let p = plan(&cfg, &sz, &devs, &PlacementRequest::default()).unwrap();

        assert_eq!(p.shards.len(), 2);
        assert_eq!(p.shards[0].device, 0, "the fast card holds the first layers");
        assert_eq!(p.shards.iter().map(|s| s.layers.len()).sum::<usize>(), 40);
        assert!(p.shards[0].layers.len() > p.shards[1].layers.len());
        // Full: it fits its budget, and one more layer would not.
        let fast = &p.shards[0];
        let layer = (500u64 << 20) + fast.kv_bytes / fast.layers.len() as u64;
        assert!(fast.total_bytes() <= fast.budget_bytes);
        assert!(fast.budget_bytes - fast.total_bytes() < layer,
            "the fast card has room for another layer: {:?}",
            p.shards.iter().map(|s| s.layers.len()).collect::<Vec<_>>());
    }

    /// Two cards of the same speed share the layers evenly (decode costs
    /// the same anywhere, and the prefill pipeline needs both busy); a fast
    /// and a slow card fill the fast one first. Both sides measured: two
    /// RTX 5060 Ti on the 27B, a 4k prompt at 3353 tok/s split in halves
    /// against 1936 filling one; a 5070 Ti + 5060 Ti, decode at 43.0 tok/s
    /// filling the fast one against 33.7 split in halves.
    #[test]
    fn equal_gpus_split_evenly_unequal_ones_fill_the_fast_one() {
        let cfg = config(40);
        let sz = sizes(40, 500); // ~19.5 GiB
        let twins = vec![device(0, 15, 36, 128), device(1, 15, 36, 128)];
        let p = plan(&cfg, &sz, &twins, &PlacementRequest::default()).unwrap();
        let l = layers(&p);
        assert_eq!(l.len(), 2);
        assert!(l[0].abs_diff(l[1]) <= 2, "equal cards should split evenly: {l:?}");
        let mixed = vec![device(0, 15, 70, 256), device(1, 15, 36, 128)];
        let p = plan(&cfg, &sz, &mixed, &PlacementRequest::default()).unwrap();
        let l = layers(&p);
        assert!(l[0] > l[1] + 10, "the fast card should be filled first: {l:?}");
    }

    fn layers(p: &Placement) -> Vec<usize> {
        p.shards.iter().map(|s| s.layers.len()).collect()
    }

    /// A fast card and two twins, the model too big for two of them: the
    /// fast one takes the head and the last layers, and the twins share the
    /// rest evenly instead of the first filling up (the prompt pipeline goes
    /// at the busier one's pace).
    #[test]
    fn twins_behind_the_fast_gpu_share_its_leftovers() {
        let mut cfg = config(60);
        cfg.tied_embeddings = false;
        let sz = sizes(60, 600); // ~35 GiB: all three cards
        let devs = vec![device(0, 15, 70, 256), device(1, 15, 36, 128), device(2, 15, 36, 128)];
        let p = plan(&cfg, &sz, &devs, &PlacementRequest::default()).unwrap();
        let l = layers(&p);
        assert_eq!(l.len(), 3, "{l:?}");
        assert_eq!(l.iter().sum::<usize>(), 60);
        assert_eq!(p.shards[2].device, 0, "the fast card holds the head");
        assert!(l[0].abs_diff(l[1]) <= 1, "the twins should share evenly: {l:?}");
        assert!(l[0] <= l[1], "the odd layer goes away from the embedding's card: {l:?}");
        // The fast card is as full as before: one more layer would not fit.
        let fast = &p.shards[2];
        assert!(fast.budget_bytes - fast.total_bytes() < 600 << 20, "{l:?}");
    }

    /// A model that fits the fast card only at a reduced prompt batch, with a
    /// slower card beside it: the embedding and the first layer go to the slow
    /// one and the batch stays whole. A tied head needs the table at both
    /// ends, so that model stays on the fast card at the smaller batch.
    #[test]
    fn a_model_short_of_the_full_batch_lends_the_slow_card_its_first_layer() {
        let mut cfg = config(40);
        cfg.tied_embeddings = false;
        let mut sz = sizes(40, 300);
        sz.output = 600 << 20;
        let req = PlacementRequest::default();
        let whole = plan(&cfg, &sz, &[device(0, 64, 70, 256)], &req).unwrap().shards[0].total_bytes();
        let mut fast = device(0, 16, 70, 256);
        fast.free_mem = whole + req.reserve_bytes - (16 << 20);
        let devs = vec![fast, device(1, 16, 36, 128)];

        let p = plan(&cfg, &sz, &devs, &req).unwrap();
        assert_eq!(layers(&p), [1, 39]);
        assert_eq!((p.shards[0].device, p.shards[1].device), (1, 0));
        assert!(p.shards[0].hosts_embedding && p.shards[1].hosts_output);
        assert_eq!(p.batch, req.batch);

        cfg.tied_embeddings = true;
        let p = plan(&cfg, &sz, &devs, &req).unwrap();
        assert_eq!(layers(&p), [40]);
        assert!(p.batch < req.batch);
    }

    /// An untied model over a fast and a slow card: the fast one takes the
    /// output head and the last layers, and is full; the slow one the first
    /// layers and the embedding, so it holds less than filling from the start
    /// left it (the head it no longer reads every token is bigger than the
    /// embedding it took instead).
    #[test]
    fn unequal_gpus_put_the_output_head_on_the_fast_one() {
        let mut cfg = config(40);
        cfg.tied_embeddings = false;
        let mut sz = sizes(40, 400); // ~15.6 GiB of layers
        sz.output = 2500 << 20;
        let devs = vec![device(0, 16, 70, 256), device(1, 8, 36, 128)];
        let p = plan(&cfg, &sz, &devs, &PlacementRequest::default()).unwrap();

        assert_eq!(p.shards.len(), 2);
        let (slow, fast) = (&p.shards[0], &p.shards[1]);
        assert_eq!((slow.device, fast.device), (1, 0), "slow card first in layer order");
        assert!(slow.hosts_embedding && fast.hosts_output);
        assert_eq!(*fast.layers.last().unwrap(), 39);
        assert_eq!(slow.layers[0], 0);
        assert!(fast.total_bytes() <= fast.budget_bytes && slow.total_bytes() <= slow.budget_bytes);
        let layer = (400u64 << 20) + fast.kv_bytes / fast.layers.len() as u64;
        assert!(fast.budget_bytes - fast.total_bytes() < layer, "the fast card has room for another layer");

        // --main-gpu keeps the old order: the named card from layer 0.
        let req = PlacementRequest { main_gpu: Some(0), ..Default::default() };
        let p = plan(&cfg, &sz, &devs, &req).unwrap();
        assert_eq!(p.shards[0].device, 0);
        assert!(p.shards[1].hosts_output);
    }

    /// Two GPUs are enough: the third is left out instead of taking a layer
    /// and adding a crossing.
    #[test]
    fn auto_uses_only_the_gpus_it_needs() {
        let cfg = config(40);
        let sz = sizes(40, 500); // ~19.5 GiB
        let devs = vec![device(0, 15, 70, 256), device(1, 15, 36, 128), device(2, 15, 36, 128)];
        let p = plan(&cfg, &sz, &devs, &PlacementRequest::default()).unwrap();
        assert_eq!(p.shards.len(), 2, "{:?}", layers(&p));
        let memory = PlacementRequest { alloc: AllocMode::Memory, ..Default::default() };
        let p = plan(&cfg, &sz, &devs, &memory).unwrap();
        assert_eq!(p.shards.len(), 3, "--alloc memory uses every listed GPU: {:?}", layers(&p));
    }

    #[test]
    fn the_main_gpu_is_filled_first() {
        let cfg = config(40);
        let sz = sizes(40, 500);
        let devs = vec![device(0, 15, 70, 256), device(1, 15, 36, 128)];
        let req = PlacementRequest { main_gpu: Some(1), ..Default::default() };
        let p = plan(&cfg, &sz, &devs, &req).unwrap();
        assert_eq!(p.shards[0].device, 1);
        assert!(p.shards[0].layers.len() > p.shards[1].layers.len(), "{:?}", layers(&p));
        let bad = PlacementRequest { main_gpu: Some(7), ..Default::default() };
        assert!(plan(&cfg, &sz, &devs, &bad).is_err());
    }

    /// With several slots the caches go to RAM one (slot, layer) at a time,
    /// the last slot's first: slot 0 keeps its whole cache in VRAM, and no
    /// more than the GPU misses leaves it.
    #[test]
    fn slots_lose_their_kv_cache_from_the_last_one() {
        let mut cfg = config(40);
        cfg.slots = 4;
        let sz = sizes(40, 300);
        let devs = vec![device(0, 15, 70, 256)];
        let req = PlacementRequest { ctx: 8192, ..Default::default() };
        let p = plan(&cfg, &sz, &devs, &req).unwrap();
        assert_eq!(p.ctx, 8192);
        let s = &p.shards[0];
        assert!(!s.kv_ram_cells.is_empty() && s.ram_layers.is_empty());
        assert_eq!(s.kv_ram_cells[0], (3, 39));
        assert_eq!(p.kv_ram_layers_of_slot(0), 0, "slot 0 keeps its cache: {:?}", s.kv_ram_cells);
        assert!(p.kv_in_ram(39, 3) && !p.kv_in_ram(39, 0));
        assert_eq!(s.kv_ram_bytes, s.kv_ram_cells.len() as u64 * cfg.kv_stage_bytes(8192));
    }

    /// Weights that fit with a cache that does not: the cache of the last
    /// layers goes to RAM, the weights stay; --alloc gpu shrinks the context.
    #[test]
    fn the_qsa_scratch_that_grows_with_the_context_is_counted() {
        let mut cfg = config(8);
        cfg.indexer = Some(crate::config::IndexerConfig {
            top_k: 2048, heads: 8, dim: 256, ratios: vec![0, 4, 0, 8, 0, 4, 0, 8],
        });
        let at = |cfg: &Config, ctx: usize| scratch_bytes(cfg, 2048, ctx, true);
        // Up to the cells a query attends to, attention is dense.
        let mut dense = cfg.clone();
        dense.indexer.as_mut().unwrap().ratios = vec![0; 8];
        assert_eq!(at(&cfg, 2048), at(&dense, 2048));
        // 64 rows of a score per 4-token block and per 8 of those, 2048 rows
        // of a bit per cell.
        let ctx = 248_144;
        let grown = at(&cfg, ctx) - at(&cfg, 2048);
        let exact = (64 * (ctx / 4) * 9 / 8 * 4 + 2048 * ctx.div_ceil(32) * 4) as u64;
        assert!(grown >= exact && grown <= exact + (4 << 20), "{grown} for {exact}");
        // A GPU short of half of that gets a smaller batch or context.
        cfg.train_ctx = ctx;
        let sz = sizes(8, 50);
        let req = PlacementRequest { ctx, alloc: AllocMode::Gpu, allow_ctx_shrink: true, ..Default::default() };
        let mut devs = vec![device(0, 15, 70, 256)];
        let whole = plan(&cfg, &sz, &devs, &req).unwrap();
        assert_eq!(whole.ctx, ctx);
        devs[0].free_mem -= whole.shards[0].headroom() as u64 + exact / 2;
        let tight = plan(&cfg, &sz, &devs, &req).unwrap();
        assert!(tight.ctx < ctx || tight.batch < whole.batch, "the plan did not see the scratch");
    }

    #[test]
    fn the_kv_cache_goes_to_ram_before_weights() {
        let cfg = config(40);
        let sz = sizes(40, 300); // ~11.7 GiB of weights, 6.25 GiB of cache at 40960
        let devs = vec![device(0, 15, 70, 256)];
        let req = PlacementRequest { ctx: 40960, ..Default::default() };
        let p = plan(&cfg, &sz, &devs, &req).unwrap();
        assert_eq!(p.ctx, 40960);
        let s = &p.shards[0];
        assert!(s.ram_layers.is_empty(), "no weight leaves VRAM while a cache can");
        assert!(!s.kv_ram_cells.is_empty() && s.kv_ram_cells.len() < 40);
        // The last layers, with one stage for all of them.
        assert_eq!(s.kv_ram_cells[0], (0, 39));
        assert_eq!(s.kv_stage_bytes, cfg.kv_stage_bytes(40960));
        assert_eq!(s.kv_ram_bytes, s.kv_ram_cells.len() as u64 * cfg.kv_cells_bytes_per_layer(40960));
        assert!(s.total_bytes() <= s.budget_bytes);
        assert!(p.kv_in_ram(39, 0) && !p.kv_in_ram(0, 0));

        let gpu_only = PlacementRequest { ctx: 40960, alloc: AllocMode::Gpu, ..Default::default() };
        let p = plan(&cfg, &sz, &devs, &gpu_only).unwrap();
        assert!(p.ctx < 40960 && p.shards[0].kv_ram_cells.is_empty(), "--alloc gpu shrinks the context instead");
    }

    /// The caches the MoE expert plan counted on leaving VRAM stay in RAM
    /// even when the plan would fit without moving them (it would only fit by
    /// eating the margin the expert slots were sized with); --alloc gpu
    /// moves none.
    #[test]
    fn caches_the_expert_plan_counted_on_stay_in_ram() {
        let cfg = config(40);
        let sz = sizes(40, 300);
        let devs = vec![device(0, 15, 70, 256)];
        let free = PlacementRequest { ctx: 8192, ..Default::default() };
        assert!(plan(&cfg, &sz, &devs, &free).unwrap().shards[0].kv_ram_cells.is_empty(), "fits as it is");

        let forced = PlacementRequest { ctx: 8192, kv_ram_min: 3, ..Default::default() };
        let p = plan(&cfg, &sz, &devs, &forced).unwrap();
        let s = &p.shards[0];
        assert_eq!(s.kv_ram_cells, vec![(0, 39), (0, 38), (0, 37)], "exactly the last three, not brought back");
        assert!(s.ram_layers.is_empty());
        assert_eq!(s.kv_stage_bytes, cfg.kv_stage_bytes(8192));

        let gpu_only = PlacementRequest { ctx: 8192, kv_ram_min: 3, alloc: AllocMode::Gpu, ..Default::default() };
        assert!(plan(&cfg, &sz, &devs, &gpu_only).unwrap().shards[0].kv_ram_cells.is_empty());
    }

    /// --disk-offload: of the layers in RAM, the first that fit the RAM budget
    /// stay pinned and the rest are read from the file.
    #[test]
    fn what_the_ram_cannot_hold_goes_to_disk() {
        let cfg = config(40);
        let sz = sizes(40, 500);
        let devs = vec![device(0, 15, 70, 256)];
        let mut p = plan(&cfg, &sz, &devs, &PlacementRequest { ctx: 8192, ..Default::default() }).unwrap();
        let ram: Vec<usize> = p.shards[0].ram_layers.clone();
        assert!(ram.len() > 3);
        let budget = 3 * sz.per_layer[ram[0]] + 1;
        let moved = spill_to_disk(&mut p, &sz, budget);
        let s = &p.shards[0];
        assert_eq!(s.disk_layers, ram[3..].to_vec(), "the first three stay pinned");
        assert_eq!(moved, s.disk_bytes);
        assert_eq!(s.disk_bytes, ram[3..].iter().map(|&l| sz.per_layer[l]).sum::<u64>());
        assert!(p.layer_on_disk(39) && p.layer_in_ram(39) && !p.layer_on_disk(ram[0]));
        // Enough RAM: nothing moves.
        assert_eq!(spill_to_disk(&mut p, &sz, u64::MAX), 0);
        assert!(p.shards[0].disk_layers.is_empty());
    }

    /// Whole layers in RAM become the fewest feed-forward columns of every
    /// layer that balance the budget, with two layers' columns of staging.
    #[test]
    fn ram_layers_become_feed_forward_columns() {
        let cfg = config(40);
        let sz = sizes(40, 400); // ~15.6 GiB on one 15 GiB card
        let devs = vec![device(0, 15, 70, 256)];
        let mut p = plan(&cfg, &sz, &devs, &PlacementRequest { ctx: 8192, ..Default::default() }).unwrap();
        let whole = p.shards[0].clone();
        assert!(!whole.ram_layers.is_empty());
        // A column: 60% of a layer over its ffn_len.
        let col = sz.per_layer[0] * 6 / 10 / cfg.ffn_len as u64;
        let cols = vec![col; 40];
        assert!(cfg.ffn_len % 256 == 0, "the test config's feed-forward splits by 256");
        assert!(split_ffn(&mut p, &cfg, &cols, 512, 256));
        let s = &p.shards[0];
        assert!(s.ram_layers.is_empty() && s.staging_bytes == 0);
        assert!(s.ffn_cpu_cols >= 256 && s.ffn_cpu_cols % 256 == 0 && s.ffn_cpu_cols <= cfg.ffn_len / 2);
        assert_eq!(s.ram_bytes, 40 * s.ffn_cpu_cols as u64 * col);
        assert!(s.ram_bytes < whole.ram_bytes, "less in RAM than whole layers: the layer staging is gone");
        assert!(s.headroom() >= 0);
        assert_eq!(s.weight_bytes + s.ram_bytes, whole.weight_bytes + whole.ram_bytes);
        assert_eq!(p.ffn_cpu_cols(0), Some(s.ffn_cpu_cols));
        // One column step fewer would not fit.
        let step = 40 * 256 * col;
        assert!((s.total_bytes() + step + SPLIT_SLACK) as i64 > s.budget_bytes as i64 + 2 * 256 * col as i64);
        // Nothing in RAM: nothing to split.
        let mut fits = plan(&cfg, &sizes(40, 100), &devs, &PlacementRequest::default()).unwrap();
        assert!(!split_ffn(&mut fits, &cfg, &cols, 512, 256));
    }

    /// A model bigger than the GPU keeps its context and puts the layers that
    /// do not fit in RAM; --alloc gpu shrinks the context instead.
    #[test]
    fn what_no_gpu_holds_goes_to_ram_unless_gpu_only() {
        let cfg = config(40);
        let sz = sizes(40, 500); // ~19.5 GiB on one 15 GiB card
        let devs = vec![device(0, 15, 70, 256)];
        let req = PlacementRequest { ctx: 8192, ..Default::default() };
        let p = plan(&cfg, &sz, &devs, &req).unwrap();
        assert_eq!(p.ctx, 8192);
        let s = &p.shards[0];
        assert_eq!(s.layers.len(), 40);
        assert!(!s.ram_layers.is_empty() && s.ram_layers.len() < 40);
        // The RAM layers are the last ones, and the GPU still fits.
        assert_eq!(*s.ram_layers.last().unwrap(), 39);
        assert!(s.total_bytes() <= s.budget_bytes);
        assert!(s.staging_bytes >= 500 << 20);

        let gpu_only = PlacementRequest { ctx: 8192, alloc: AllocMode::Gpu, allow_ctx_shrink: false, ..Default::default() };
        assert!(plan(&cfg, &sz, &devs, &gpu_only).is_err(), "--alloc gpu must not spill");
    }

    #[test]
    fn an_oversized_model_splits_proportionally() {
        let cfg = config(40);
        let sz = sizes(40, 500); // ~19.5 GiB, over any single card
        let devs = vec![device(0, 15, 70, 256), device(1, 9, 36, 128)];
        let p = plan(&cfg, &sz, &devs, &PlacementRequest::default()).unwrap();

        assert_eq!(p.shards.len(), 2);
        assert_eq!(p.shards.iter().map(|s| s.layers.len()).sum::<usize>(), 40);
        // The 15 GiB card must take more layers than the 9 GiB one.
        assert!(p.shards[0].layers.len() > p.shards[1].layers.len());
        // Layers stay contiguous and in order.
        assert_eq!(p.shards[0].layers[0], 0);
        assert_eq!(
            p.shards[1].layers[0],
            p.shards[0].layers[p.shards[0].layers.len() - 1] + 1
        );
    }

    /// GPU memory only (--alloc gpu): the context shrinks instead of the
    /// weights going to RAM, which is what the other modes do.
    #[test]
    fn context_shrinks_rather_than_failing() {
        let cfg = config(28);
        // Layers alone nearly fill the card, so the KV cache forces a smaller ctx.
        let sz = sizes(28, 380);
        let devs = vec![device(0, 12, 70, 256)];
        let req = PlacementRequest {
            ctx: 32768,
            allow_ctx_shrink: true,
            alloc: AllocMode::Gpu,
            ..Default::default()
        };
        let p = plan(&cfg, &sz, &devs, &req).unwrap();
        assert!(p.ctx < 32768, "planner should have reduced the context");
        assert!(p.ctx >= 512);
        assert!(p.notes.iter().any(|n| n.contains("retrying at")));
    }

    #[test]
    fn a_model_that_cannot_fit_reports_the_shortfall() {
        let cfg = config(80);
        let sz = sizes(80, 1024); // 80 GiB
        let devs = vec![device(0, 15, 70, 256)];
        let req = PlacementRequest {
            allow_ctx_shrink: false,
            alloc: AllocMode::Gpu,
            ..Default::default()
        };
        let err = plan(&cfg, &sz, &devs, &req).unwrap_err();
        assert!(matches!(err, CoreError::DoesNotFit { .. }));
    }

    #[test]
    fn manual_split_is_respected() {
        let cfg = config(40);
        let sz = sizes(40, 300);
        let devs = vec![device(0, 15, 70, 256), device(1, 15, 36, 128)];
        let req = PlacementRequest {
            split: SplitMode::Manual(vec![0.75, 0.25]),
            ..Default::default()
        };
        let p = plan(&cfg, &sz, &devs, &req).unwrap();
        assert_eq!(p.shards[0].layers.len(), 30);
        assert_eq!(p.shards[1].layers.len(), 10);
    }

    #[test]
    fn largest_remainder_keeps_the_layer_count_exact() {
        let devs = vec![device(0, 10, 1, 1), device(1, 10, 1, 1), device(2, 10, 1, 1)];
        let refs: Vec<&Device> = devs.iter().collect();
        // 10 layers over three equal shares: 3.33 each, must still total 10.
        let split = split_by_fraction(&refs, &[1.0, 1.0, 1.0], 3.0, 10);
        assert_eq!(split.iter().map(|(_, c)| c).sum::<usize>(), 10);
    }
}

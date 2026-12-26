//! End-to-end model loading, with automatic recovery from capacity failures.
//!
//! A first-time user's most common experience is an out-of-memory error with no
//! indication of what to change. The loader instead retries down a ladder of
//! progressively smaller configurations and reports exactly what it settled on,
//! so a model that *can* run does run.

use std::path::Path;

use airun_cuda::{Device, Stream, device};
use airun_gguf::GgufFile;

use crate::config::{Architecture, Config};
use crate::error::{CoreError, Result};
use crate::model::Model;
use crate::plan::{AllocMode, Placement, PlacementRequest, SplitMode, WeightSizes, plan};
use crate::runtime::Runtime;
use crate::tokenizer::Tokenizer;

/// What to load and how.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub ctx: usize,
    /// No context was asked for: use the largest the GPUs hold with every
    /// weight in VRAM (see auto_ctx), `ctx` being the floor.
    pub ctx_auto: bool,
    pub batch: usize,
    /// No prompt batch was asked for: a smaller one may be taken when the
    /// weights do not fit (see auto_batch), `batch` being the default.
    pub batch_auto: bool,
    /// GPUs to use. Empty means every supported device.
    pub gpus: Vec<i32>,
    pub split: SplitMode,
    pub gpu_layers: Option<usize>,
    /// Resident slots per MoE tensor; absent keeps all experts on the GPU.
    pub expert_cache: Option<usize>,
    /// KV cache storage; quantized formats trade a little accuracy for
    /// 2x (q8_0) or 3.6x (q4_0) more context per byte.
    pub kv_type: airun_cuda::ops::KvType,
    pub reserve_bytes: u64,
    /// `reserve_bytes` was asked for (`--vram-reserve`); the default covers
    /// what the plan cannot know, and [`QUIET_RESERVE`] is enough once all is
    /// allocated on a GPU that no desktop draws on.
    pub reserve_asked: bool,
    /// Allow the loader to shrink context/batch to make the model fit.
    pub allow_fallback: bool,
    /// Speculative decoding: tokens the model's MTP head drafts per step. 0
    /// leaves the head unloaded; ignored on files without one. None is 0 too,
    /// and the load says how many suit the model.
    pub draft: Option<usize>,
    /// The MTP head in a file of its own (llama.cpp's `convert --mtp` writes
    /// `mtp-<name>.gguf` next to a model converted with `--no-mtp`). None
    /// looks for one next to the model when the model has no head.
    pub mtp_file: Option<std::path::PathBuf>,
    /// Conversations kept side by side (serve --parallel); their caches are
    /// planned for and allocated at load.
    pub slots: usize,
    /// Where weights may live: only VRAM, VRAM then RAM, or airun's choice.
    pub alloc: AllocMode,
    /// The GPU filled first; None picks the fastest.
    pub main_gpu: Option<i32>,
    /// What the RAM cannot hold is read from the model file on disk (see
    /// disk.rs) instead of failing to pin: None turns it on only when the
    /// RAM is short, Some(true) is `--disk-offload` (which also sizes a dense
    /// model's MTP buffers for disk), Some(false) `--no-disk-offload`.
    pub disk_offload: Option<bool>,
    /// RAM left free when deciding what may be pinned (`--ram-reserve`);
    /// None: disk::default_ram_reserve.
    pub ram_reserve: Option<u64>,
    /// What the automatic context favours between GPUs of different speeds.
    pub prefer: Prefer,
    /// A vision encoder comes after this load: the VRAM it needs with all of
    /// its weights resident, and with its blocks uploaded for each image.
    /// The load reserves the first when the text model then still fits the
    /// GPUs whole, else the second (see `LoadReport::vision_streamed`).
    pub vision: Option<(u64, u64)>,
}

/// What the automatic context gives up when the GPUs differ in speed
/// (`--prefer`). Every gigabyte of KV cache on the fast card is a gigabyte
/// of weights the slow one reads instead, on every token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Prefer {
    /// The largest context that costs at most SPEED_SLOWDOWN of the fastest
    /// layout's decode time.
    Speed,
    /// The largest context that costs at most BALANCED_SLOWDOWN of that.
    #[default]
    Balanced,
    /// The largest context the GPUs hold.
    Context,
}

/// Decode time [`Prefer::Balanced`] gives up for context.
pub const BALANCED_SLOWDOWN: f64 = 0.10;

/// What crossing from one GPU to the next costs a decode step, as a share of
/// the step, whatever the number of layers on each side, and what a layer
/// costs more on a card whose memory bus is half as wide, as a share of the
/// layer's. Measured (2026-11-12) on Qwen3.8-27B NVFP4, 5070 Ti (256-bit) +
/// 5060 Ti (128-bit), `serve --draft 4`, one request, by layers on the slow
/// card: 0 -> 120.3 tok/s, 5 -> 110, 18 -> 104, 35 -> 94.8. That is 6.5% for
/// the split and 0.42% a layer (with --parallel 4, 3 -> 115.5 and 25 -> 98.2:
/// 0.7% a layer), where the bus widths alone (twice as slow) would say 1.56%:
/// a step is not all weights, and the verify's matmul is not held by the
/// memory on either card. Waiting on the first GPU from the host instead of
/// by event did not change the split's cost.
const SPLIT_SHARE: f64 = 0.065;
const SLOW_SHARE: f64 = 0.35;

/// The same for [`Prefer::Speed`]: not zero, or a model that just fits the
/// fast card would be left with the 4096-token floor.
pub const SPEED_SLOWDOWN: f64 = 0.03;

impl Prefer {
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "speed" => Ok(Self::Speed),
            "balanced" | "auto" => Ok(Self::Balanced),
            "context" | "ctx" => Ok(Self::Context),
            _ => Err(format!("unknown --prefer '{s}': use speed, balanced or context")),
        }
    }

    /// The decode slowdown the automatic context may cost; None: any.
    fn slowdown(self) -> Option<f64> {
        match self {
            Self::Speed => Some(SPEED_SLOWDOWN),
            Self::Balanced => Some(BALANCED_SLOWDOWN),
            Self::Context => None,
        }
    }
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            ctx: 4096,
            ctx_auto: false,
            batch: 512,
            batch_auto: false,
            vision: None,
            gpus: Vec::new(),
            split: SplitMode::Auto,
            gpu_layers: None,
            expert_cache: None,
            kv_type: Default::default(),
            reserve_bytes: 384 << 20,
            reserve_asked: false,
            allow_fallback: true,
            draft: Some(0),
            mtp_file: None,
            slots: 1,
            alloc: AllocMode::Auto,
            main_gpu: None,
            disk_offload: None,
            ram_reserve: None,
            prefer: Prefer::default(),
        }
    }
}

/// Drafts per step when `--draft` is not given, on dense models with an MTP
/// head (Qwen3.8-27B: 26 -> 68 tok/s on an RTX 5060 Ti). 4 beat 3 in every
/// alternated sweep (2026-11-05, 2x 5060 Ti, 128k q4_0): split 43.2 -> 45.0
/// on prose and 47.6 -> 48.2 on code, one GPU 54.1 -> 55.0; 5 lost on prose.
pub const DEFAULT_DRAFT: usize = 4;

/// The same on MoE models, when every expert fits in VRAM. Fewer than on
/// dense models: each verified row wakes its own experts. Qwen3.8-35B-A3B
/// Q5_K_M on 2x RTX 5060 Ti (2026-11-06): no MTP 109.6, draft 2 137.6, draft 3
/// 128.2 tok/s on prose; 108.8 / 132.1 / 127.4 on code.
pub const MOE_DEFAULT_DRAFT: usize = 2;

/// The same on dense models with layers read from disk (--disk-offload).
/// Each verify pass reads those layers from the SSD once, so tokens per pass
/// is the speed; the drafts' compute is noise next to the read. Qwen3.8-27B
/// NVFP4, 160 tokens of code (2026-11-09): tokens per pass 2.8 / 3.8 / 4.3 /
/// 4.3 at draft 2 / 4 / 6 / 8. With 6.6 GB on an NVMe at 1.6 GB/s that is
/// 0.92 tok/s at draft 4 and 1.05 at 6. (With the file in the OS cache,
/// which is RAM speed, draft 2 wins: 9.9 against 9.1 and 8.0 tok/s.)
pub const DISK_DEFAULT_DRAFT: usize = 6;

/// The highest `--draft` that measured close to the best, per kind of model.
/// Past it each verify pass wakes more experts (MoE) or computes more rows
/// than the extra accepted tokens pay for, and speed falls off quickly: a
/// 35B-A3B on an RTX 5060 Ti ran above 80 tok/s at draft 3 and about 15 at
/// draft 4 (2026-11-12). Layers read from disk are the exception (see
/// DISK_DEFAULT_DRAFT).
pub const MOE_MAX_GOOD_DRAFT: usize = 3;
pub const DENSE_MAX_GOOD_DRAFT: usize = 5;
pub const DISK_MAX_GOOD_DRAFT: usize = 8;

/// A warning when the user asked for more drafts than tested well on this
/// kind of model; None for the defaults or a reasonable value.
pub fn draft_too_high(asked: Option<usize>, draft: usize, moe: bool, on_disk: bool) -> Option<String> {
    asked?;
    let (limit, best, kind) = match (moe, on_disk) {
        (true, _) => (MOE_MAX_GOOD_DRAFT, MOE_DEFAULT_DRAFT, "MoE models"),
        (false, true) => (DISK_MAX_GOOD_DRAFT, DISK_DEFAULT_DRAFT, "models with layers on disk"),
        (false, false) => (DENSE_MAX_GOOD_DRAFT, DEFAULT_DRAFT, "dense models"),
    };
    (draft > limit).then(|| format!(
        "--draft {draft} is above what measured well on {kind} (best {best}, up to {limit}); higher values \
         can slow decoding several times over instead of speeding it up. Try --draft {best}, and compare \
         tok/s with --stats"))
}

/// What the loader did, for reporting.
pub struct LoadReport {
    pub config: Config,
    pub placement: Placement,
    pub weight_bytes: u64,
    pub load_ms: f64,
    /// Adjustments made to get the model to fit.
    pub fallbacks: Vec<String>,
    /// The vision encoder is to upload its blocks for each image
    /// (`LoadOptions::vision`): its VRAM went to the text model's weights.
    pub vision_streamed: bool,
}

/// Opens, plans, uploads and wraps a model into a ready [`Runtime`].
pub fn load(
    path: &Path,
    opts: &LoadOptions,
    mut progress: impl FnMut(&str, usize, usize),
) -> Result<(Runtime, LoadReport)> {
    let start = std::time::Instant::now();

    let gguf = std::sync::Arc::new(GgufFile::open(path)?);
    let mut config = Config::from_gguf(&gguf)?;
    config.kv_type = opts.kv_type;
    config.slots = opts.slots.max(1);

    if let Architecture::Unsupported(reason) = config.architecture {
        return Err(CoreError::UnsupportedArchitecture {
            arch: config.arch_name.clone(),
            reason: reason.to_string(),
        });
    }

    let mut devices = select_devices(&opts.gpus)?;
    // On Windows (WDDM) the free memory CUDA reports counts what other
    // programs hold and Windows could evict; the text model may grow into it,
    // but the vision encoder, loaded after, then finds nothing left and
    // forcing it in moves part of the model to RAM (3x slower). With an
    // encoder to place, the plan starts from what is really free (NVML).
    if opts.vision.is_some() {
        for d in &mut devices {
            if let Some(st) = airun_cuda::nvml::gpu_stats(&d.pci_bus_id()) {
                if let (Some(total), Some(used)) = (st.mem_total, st.mem_used) {
                    d.free_mem = d.free_mem.min(total.saturating_sub(used));
                }
            }
        }
    }
    let mut sizes = WeightSizes::from_gguf(&gguf, config.n_layers);
    // The vision encoder's VRAM, on top of the reserve: all of it when the
    // text model's weights still fit the GPUs at the default context, else
    // only what one block at a time takes (27B Q4_K_M with a 1.72 GiB F32
    // mmproj on a 16 GB card: 5888 feed-forward columns a layer on the CPU
    // with it resident). AIRUN_VISION_RESIDENT=1 keeps it resident.
    let mut vision_streamed = false;
    let mut vision_room: Option<(i32, u64)> = None;
    match opts.vision {
        Some((resident, streamed)) => {
            let mut probe = sizes.clone();
            if crate::model::embeds_on_host(&config) {
                probe.embedding = 0;
            }
            let fits = |reserve: u64| plan(&config, &probe, &devices, &PlacementRequest {
                ctx: opts.ctx,
                batch: opts.batch,
                split: opts.split.clone(),
                gpu_layers: opts.gpu_layers,
                reserve_bytes: reserve,
                allow_ctx_shrink: false,
                alloc: AllocMode::Gpu,
                main_gpu: opts.main_gpu,
                device_order: Vec::new(),
                kv_ram_min: 0,
            }).is_ok();
            let keep = std::env::var("AIRUN_VISION_RESIDENT").is_ok_and(|v| v.trim() == "1");
            vision_streamed = !keep && opts.alloc != AllocMode::Gpu && streamed < resident
                && !fits(opts.reserve_bytes + resident);
            if vision_streamed {
                eprintln!("note: the weights do not fit the GPUs with the vision encoder beside them, so it uploads \
                           its blocks for each image ({} of VRAM instead of {}; an image takes a little longer); \
                           AIRUN_VISION_RESIDENT=1 keeps it in VRAM",
                    airun_cuda::human_bytes(streamed), airun_cuda::human_bytes(resident));
            }
            // Room on the GPU the encoder will run on only: media::load_vision
            // takes the one with the most VRAM free after the load, which the
            // room makes this one. Reserved on every GPU, as much sat idle on
            // the others: on Qwen4 Flash-Next over two RTX 5060 Ti the first
            // now holds 120 experts a layer instead of 110, 39.0 -> 40.5 tok/s.
            let at = match &opts.split {
                SplitMode::Single(t) => devices.iter().position(|d| d.ordinal == *t),
                _ => devices.iter().enumerate().max_by_key(|(_, d)| d.free_mem).map(|(i, _)| i),
            };
            if let Some(i) = at {
                let room = if vision_streamed { streamed } else { resident };
                devices[i].free_mem = devices[i].free_mem.saturating_sub(room);
                vision_room = Some((devices[i].ordinal, room));
            }
        }
        None => {}
    }
    if crate::model::embeds_on_host(&config) {
        sizes.embedding = 0;
    }
    // The n-gram embedding table stays in the file (see model::PleTable).
    if let Some(t) = config.ple.as_ref().and_then(|_| gguf.tensor("per_layer_token_embd.weight")) {
        sizes.other = sizes.other.saturating_sub(t.nbytes);
    }
    // With several slots each keeps its own head cache (Config::slots counts
    // them in kv_bytes_per_layer), and batched steps draft too (spec::verify_rows).
    let draft_wanted = opts.draft != Some(0);
    let config_slots = opts.slots.max(1);
    let mut mtp_src = if draft_wanted { mtp_source(path, &gguf, &config, opts.mtp_file.as_deref())? } else { None };
    let moe_default = opts.draft.is_none() && config.moe.is_some();
    // With --disk-offload the head's buffers are sized for
    // DISK_DEFAULT_DRAFT; if no layer ends up on disk the runtime drafts
    // DEFAULT_DRAFT within them (see set_draft below).
    let disk_draft = opts.draft.is_none() && opts.disk_offload == Some(true) && config.moe.is_none();
    let mut draft = match opts.draft {
        Some(d) => d,
        None if config.moe.is_some() => MOE_DEFAULT_DRAFT,
        None if disk_draft => DISK_DEFAULT_DRAFT,
        None => DEFAULT_DRAFT,
    };
    // With experts in RAM the head pays where the CPU computes them: the tokens
    // of a verify share many of theirs, and the others cost RAM bandwidth.
    // Copied to the GPU for every pass they cost more than the drafts save
    // (35B-A3B on one RTX 5060 Ti: 44.7 -> 34.5 tok/s with draft 2). Same test
    // plan_experts makes below, counting the head and its cache.
    let cpu_experts = crate::moe_cpu::enabled() && (0..config.n_run_layers())
        .flat_map(|l| ["gate", "up", "down"].map(|k| format!("blk.{l}.ffn_{k}_exps.weight")))
        .filter_map(|name| gguf.tensor(&name)).all(|t| crate::cpu::moe_expert_type(t.ty));
    if moe_default && !cpu_experts && opts.alloc != AllocMode::Gpu && opts.expert_cache.is_none() {
        if let Some(src) = &mtp_src {
            let mut with_head = sizes.clone();
            with_head.output += crate::model::mtp_head_bytes(src, &config) + config.kv_bytes_per_layer(opts.ctx);
            if plan_experts(&gguf, &config, &with_head, &devices, opts).is_some() {
                eprintln!("note: the MTP head is off: this MoE model does not fit the GPUs whole, and its \
                           experts in RAM are copied to the GPU for each pass here (the CPU computes them \
                           without AIRUN_MOE_CPU=0, where it has kernels for their type), which drafting \
                           multiplies; --draft {MOE_DEFAULT_DRAFT} turns it on anyway");
                draft = 0;
            }
        }
    }
    // --expert-cache streams the misses from the file, which the head's wider
    // verify only multiplies.
    if moe_default && opts.expert_cache.is_some() {
        draft = 0;
    }
    // The head runs only when asked for: it changes what a run costs in VRAM
    // and, on a near-tie, its text. Without --draft the load says the model
    // has one and which number of drafts measured fastest for its kind.
    if opts.draft.is_none() {
        if draft > 0 && mtp_src.is_some() {
            eprintln!("note: this model has an MTP head (speculative decoding, about twice as fast on dense \
                       models) and it is off; --draft {draft} turns it on");
        }
        draft = 0;
    }
    mtp_src = mtp_src.filter(|_| draft > 0);
    if let Some(src) = &mtp_src {
        config.read_head_ratio(src);
    }
    let load_mtp = mtp_src.is_some();
    config.spec_rows = if load_mtp { draft + 1 } else { 0 };
    if draft > 0 && !load_mtp && opts.draft.is_some() {
        let reason = if config.nextn_predict_layers == 0 {
            "the file has no MTP head, and no mtp-*.gguf for it sits next to it (--mtp names one)"
        } else if config.nextn_predict_layers != 1 {
            "the file declares more than one MTP head"
        } else if !config.is_hybrid() {
            "MTP heads run on Qwen3.5/3.8 hybrid models only"
        } else {
            "the file declares an MTP head but does not carry its weights"
        };
        eprintln!("note: --draft {draft} is ignored: {reason}.");
    }
    let head_bytes = mtp_src.as_ref().map_or(0, |src| crate::model::mtp_head_bytes(src, &config)
        + crate::model::spec_scratch_bytes(&config, opts.batch, draft));
    // Each linear-attention layer keeps the verify's stash on its own GPU.
    // Counted before auto_ctx so its probes are the plan that gets made:
    // without it (Qwen3.8-27B, --draft 3 --parallel 4) the probe had the head
    // on the 5070 Ti at 143616 tokens, the real plan did not fit that layout
    // and put it on the 5060 Ti, 57.7 instead of 68.8 tok/s.
    if load_mtp {
        let stash = crate::model::spec_stash_bytes(&config, draft);
        for l in 0..config.n_run_layers().min(sizes.per_layer.len()) {
            if config.layer_kind(l) == crate::config::LayerKind::LinearAttention {
                sizes.per_layer[l] += stash;
            }
        }
    }
    // A 16/32-bit output head goes in as Q8_0: it is read whole every token
    // and again per MTP draft, so half its bytes is decode time, and the VRAM
    // it frees goes to layers or experts (27B Q4_K_M with a BF16 head, one
    // RTX 5060 Ti 16 GB: 1.1 GiB more of layers in VRAM). Qwen4-35B-A3B
    // ModelOpt NVFP4 (970 MiB BF16 head on the 5060 Ti of a 5070 Ti + 5060 Ti,
    // -c 248144): 93 -> 101 tok/s, 104 -> 111 at --draft 6; wikitext-2
    // perplexity 7.4258 -> 7.4267. AIRUN_NO_HEAD_Q8=1 keeps it as stored.
    if !config.tied_embeddings {
        if let Some((stored, q8)) = crate::model::head_q8_bytes(&gguf) {
            crate::model::set_head_q8();
            sizes.output = sizes.output - stored + q8;
        }
    }
    // With it go the rows its drafts score, in two parts.
    let head_bytes = head_bytes + crate::runtime::draft_parts_bytes(&gguf, &config, if load_mtp { draft } else { 0 });
    let auto;
    let opts = if opts.ctx_auto {
        let ctx = auto_ctx(&config, &sizes, &devices, opts, load_mtp.then_some(head_bytes));
        auto = LoadOptions { ctx, ..opts.clone() };
        &auto
    } else {
        opts
    };
    if load_mtp {
        // The head and its own KV cache sit with the output projection.
        sizes.output += head_bytes + config.kv_bytes_per_layer(opts.ctx);
    }
    let auto_b;
    let opts = match auto_batch(&gguf, &config, &sizes, &devices, opts, load_mtp) {
        Some(batch) => {
            sizes.output = (sizes.output + mtp_rows_bytes(&config, load_mtp, batch))
                .saturating_sub(mtp_rows_bytes(&config, load_mtp, opts.batch));
            auto_b = LoadOptions { batch, ..opts.clone() };
            &auto_b
        }
        None => opts,
    };
    let mut split = opts.split.clone();
    let mut device_order: Vec<i32> = Vec::new();
    let mut expert_note = None;
    let mut kv_ram_min = 0;
    let mut pool: Vec<usize> = Vec::new();
    let mut expert_slots: Option<Vec<usize>> = match opts.expert_cache {
        Some(slots) => {
            let moe = config.moe.as_ref().ok_or_else(|| CoreError::Other(
                "--expert-cache requires a MoE model; omit it for dense models".into()))?;
            if slots < moe.n_experts_used || slots > moe.n_experts {
                return Err(CoreError::Other(format!(
                    "--expert-cache must be between {} and {}; choose enough slots for every active expert",
                    moe.n_experts_used, moe.n_experts)));
            }
            expert_note = Some(format!("MoE expert cache: {slots} slots per layer"));
            Some(vec![slots; config.n_run_layers()])
        }
        // --alloc gpu: no expert goes to RAM; a MoE that does not fit then
        // gets a smaller context or the planner's error.
        None if opts.alloc == AllocMode::Gpu => None,
        None => match plan_experts(&gguf, &config, &sizes, &devices, opts) {
            Some(p) => {
                if let (Some(counts), SplitMode::Auto) = (p.counts, &opts.split) {
                    split = SplitMode::Experts(counts);
                    device_order = p.order;
                }
                expert_note = Some(p.note);
                kv_ram_min = p.kv_ram;
                // The pool sits with the output head, a part of which goes to
                // the GPU with the embedding.
                if let (true, &[home, out]) = (p.pool.0 > 0, &device_order[..]) {
                    pool = vec![p.pool.0; config.n_run_layers()];
                    sizes.embedding += crate::runtime::pool_home_bytes(config.n_embd, opts.batch)
                        + crate::runtime::head_share_bytes(&gguf, &config, if load_mtp { draft } else { 0 }, home, out);
                }
                sizes.output += p.pool.1;
                Some(p.slots)
            }
            None => None,
        },
    };
    // Which experts take the VRAM slots: the most routed ones of earlier runs.
    let mut profile = match (&expert_slots, config.moe.as_ref()) {
        (Some(_), Some(moe)) =>
            crate::expert_profile::ExpertProfile::open(gguf.path(), gguf.file_len(), config.n_run_layers(), moe.n_experts),
        _ => None,
    };
    // One GPU runs every layer: they share its slots by need.
    if let (Some(slots), Some(p), true) = (&mut expert_slots, &profile, opts.expert_cache.is_none()
        && (!pool.is_empty() || devices.len() == 1 || matches!(split, SplitMode::Single(_)))) {
        deal_experts(&gguf, &config, p, slots, &mut pool);
    }
    if let (Some(slots), Some(moe)) = (&expert_slots, config.moe.as_ref()) {
        for l in 0..config.n_run_layers() {
            for kind in ["gate", "up", "down"] {
                if let Some(t) = gguf.tensor(&format!("blk.{l}.ffn_{kind}_exps.weight")) {
                    sizes.per_layer[l] -= t.nbytes - t.nbytes / moe.n_experts as u64 * slots[l] as u64;
                }
            }
        }
    }

    // Each GPU with experts in RAM stages them through VRAM buffers of its own.
    let expert_stage = match (&expert_slots, config.moe.as_ref()) {
        (Some(slots), Some(moe)) if slots.iter().any(|&s| s < moe.n_experts) => expert_stage(&gguf, &config),
        _ => 0,
    };

    // The RAM that may be pinned: what is free now, less the reserve.
    let ram_budget = crate::disk::available_ram().map(|a| a.saturating_sub(
        opts.ram_reserve.unwrap_or_else(crate::disk::default_ram_reserve)));
    if opts.disk_offload == Some(true) && opts.alloc == AllocMode::Gpu {
        eprintln!("note: --disk-offload does nothing with --alloc gpu, which keeps every weight in VRAM; \
                   use --alloc auto or memory");
    }
    // Experts mapped in pinned RAM that the RAM cannot hold: unless
    // --no-disk-offload, they are read from the file on each miss instead.
    // Pinning them anyway failed partway through the load (Qwen4 Flash-Next
    // IQ3_S on 32 GB: 26.9 GiB of experts, 16 GiB free).
    let disk_offload = opts.disk_offload != Some(false);
    let disk_why = if opts.disk_offload == Some(true) { "--disk-offload" }
        else { "automatic when the RAM is short; --no-disk-offload pins them anyway" };
    let mut mapped_expert_bytes = 0u64;
    if let (Some(slots), Some(moe)) = (&expert_slots, config.moe.as_ref()) {
        if crate::model::experts_mapped() {
            for l in 0..config.n_run_layers() {
                for kind in ["gate", "up", "down"] {
                    if let Some(t) = gguf.tensor(&format!("blk.{l}.ffn_{kind}_exps.weight")) {
                        // The spare slots' experts, and as many empty copies.
                        let spare = if slots[l] < moe.n_experts { 2 * crate::model::expert_spares(slots[l]) } else { 0 };
                        mapped_expert_bytes += t.nbytes / moe.n_experts as u64
                            * (moe.n_experts - slots[l] - pool.get(l).copied().unwrap_or(0) + spare) as u64;
                    }
                }
            }
            // Past what the system lets one process pin (4/5 of the free RAM
            // on Windows) the experts are read from the file too.
            let pinnable = crate::disk::pinnable_ram();
            if let Some(budget) = ram_budget.map(|b| b.min(pinnable)).filter(|&b| mapped_expert_bytes > b) {
                if disk_offload {
                    crate::model::stream_experts();
                    // A pinned RAM tier between the VRAM slots and the file
                    // (expert_ram.rs) only when it can hold nearly all of what
                    // is missing. Pinning takes that RAM from the system's file
                    // cache, which otherwise serves the reads: Qwen4 Flash-Next
                    // on 32 GB (25 GiB missing, 13.75 pinned, where Windows
                    // stops) prefilled at 64-71 tok/s against 18-30, but loaded
                    // in 106-122 s against 25 and generated at 5 tok/s against
                    // 8-12, because half of a generation's misses are the tail
                    // the tier left out. EXPERT_RAM_SPARE is left for what the
                    // plan does not count on the host: the upload staging, the
                    // turn snapshot, the tokenizer. AIRUN_EXPERT_RAM (MiB)
                    // sets the tier's size whatever this says.
                    const EXPERT_RAM_SPARE: u64 = 3 << 29;
                    const EXPERT_RAM_COVER: f64 = 0.85;
                    let fits = budget.saturating_sub(EXPERT_RAM_SPARE);
                    let worth = fits as f64 >= EXPERT_RAM_COVER * mapped_expert_bytes as f64;
                    crate::model::set_expert_ram(if worth { fits } else { 0 });
                    let tier = crate::model::expert_ram();
                    if tier > 0 {
                        eprintln!("note: the experts that do not fit in VRAM need {} of RAM, {} can be pinned past \
                                   the reserve: up to {} of the most routed stay pinned in RAM and the rest are read \
                                   from the model file as they are routed ({disk_why})",
                            airun_cuda::human_bytes(mapped_expert_bytes), airun_cuda::human_bytes(budget),
                            airun_cuda::human_bytes(tier));
                    } else {
                        eprintln!("note: the experts that do not fit in VRAM need {} of RAM, {} can be pinned past \
                                   the reserve: they are read from the model file as they are routed ({disk_why}). \
                                   More free RAM, or a smaller quantization, is what makes this model faster here",
                            airun_cuda::human_bytes(mapped_expert_bytes), airun_cuda::human_bytes(budget));
                    }
                    mapped_expert_bytes = tier;
                } else {
                    eprintln!("note: the experts that do not fit in VRAM need {} of pinned RAM, and only {} can \
                               be pinned past the reserve; if loading fails or the system starts paging, drop \
                               --no-disk-offload to read them from the SSD",
                        airun_cuda::human_bytes(mapped_expert_bytes), airun_cuda::human_bytes(budget));
                }
            }
        }
    }

    if let (Some(p), Some(note)) = (&profile, &mut expert_note) {
        let known = (0..config.n_run_layers()).filter(|&l| p.knows(l)).count();
        note.push_str(&if known > 0 {
            format!("; resident experts chosen by the routing profile {}", p.path().display())
        } else {
            format!("; no routing profile yet, it is learned from this run into {}", p.path().display())
        });
    }

    // Ladder of retries. Each rung halves the memory the run needs; the first
    // that both plans and allocates wins.
    let mut fallbacks = Vec::new();
    let mut ctx = opts.ctx;
    let mut batch = opts.batch;
    let mut reserve = opts.reserve_bytes;
    // Kept free on top once buffers did not fit where the plan had room for
    // them: it puts more of the other slots' KV caches in RAM. The VRAM a
    // smaller batch frees would only be filled with more of them.
    let mut margin = 0u64;
    let spills = config.slots > 1 && crate::plan::kv_spills(&config, opts.alloc);
    let no_room = |e: &CoreError, ctx: &mut usize, batch: &mut usize, reserve: &mut u64, margin: &mut u64| {
        let note = if spills && *margin < 1 << 30 {
            *margin += 512 << 20;
            format!("{} of VRAM kept free of the KV caches of --parallel", airun_cuda::human_bytes(*margin))
        } else {
            next_rung(ctx, batch, reserve)?
        };
        eprintln!("note: {e}\nnote: loading again: {note}");
        Some(note)
    };

    loop {
        let req = PlacementRequest {
            ctx,
            batch,
            split: split.clone(),
            gpu_layers: opts.gpu_layers,
            reserve_bytes: reserve + expert_stage + margin,
            allow_ctx_shrink: opts.allow_fallback,
            alloc: opts.alloc,
            main_gpu: opts.main_gpu,
            device_order: device_order.clone(),
            kv_ram_min,
        };

        let mut placement = match plan(&config, &sizes, &devices, &req) {
            Ok(p) => {
                batch = p.batch;
                p
            }
            Err(e) if opts.allow_fallback && e.is_capacity_error() => {
                match next_rung(&mut ctx, &mut batch, &mut reserve) {
                    Some(note) => {
                        fallbacks.push(note);
                        continue;
                    }
                    None => return Err(e),
                }
            }
            Err(e) => return Err(e),
        };

        if let Some(note) = &expert_note {
            let rest = if crate::model::experts_mapped() {
                "the rest in pinned RAM, read by the GPU"
            } else {
                "misses read from the GGUF"
            };
            placement.notes.push(format!("{note}; {rest}"));
        }
        if let Some(ix) = &config.indexer {
            if placement.ctx > ix.top_k && std::env::var("AIRUN_QSA").as_deref() == Ok("off") {
                placement.notes.push(format!(
                    "QSA sparse attention off (AIRUN_QSA=off): past {} tokens every query attends to the whole \
                     context, where the model was trained to see its best-scored {} -- output may drift",
                    ix.top_k, ix.top_k));
            }
        }
        if opts.kv_type != airun_cuda::ops::KvType::F16 {
            placement.notes.push(format!("KV cache {}", opts.kv_type.name()));
        }
        // Each GPU with experts in RAM also keeps the CPU's prompt area
        // pinned and its scratch (moe_cpu.rs), counted with the experts.
        let prompt_ram = match (&expert_slots, config.moe.as_ref()) {
            (Some(slots), Some(moe)) if mapped_expert_bytes > 0 && crate::model::experts_mapped() => {
                let gpus = placement.shards.iter()
                    .filter(|sh| sh.layers.iter().any(|&l| slots.get(l).is_some_and(|&n| n < moe.n_experts)))
                    .count() as u64;
                gpus * crate::moe_cpu::prompt_host_bytes(config.n_embd, moe.expert_ff, moe.n_experts,
                    moe.n_experts_used, batch)
            }
            _ => 0,
        };
        place_on_disk(&mut placement, &sizes, &gguf, &config, ram_budget, mapped_expert_bytes + prompt_ram, disk_offload,
            opts.kv_type == airun_cuda::ops::KvType::Q4_0)?;
        split_ffn_plan(&mut placement, &gguf, &config, batch);
        // AIRUN_SHOW_PLAN=1: the memory plan as `bench` prints it, from any command.
        if std::env::var("AIRUN_SHOW_PLAN").is_ok_and(|v| v.trim() == "1") {
            eprint!("{}", placement.report());
        }

        if placement.ctx != ctx {
            fallbacks.push(format!(
                "context reduced from {ctx} to {} to fit available VRAM",
                placement.ctx
            ));
            ctx = placement.ctx;
        }

        // Streams have to exist before any allocation, since every buffer is
        // filled through one.
        let mut streams = Vec::new();
        for shard in &placement.shards {
            device::set_device(shard.device)?;
            streams.push((shard.device, Stream::new(shard.device)?));
        }

        // Steps of Model::load: embedding, output norm, output, then one per
        // layer. On more than one GPU the stage names where the layers go, so
        // the load shows each GPU taking its share.
        // The KV caches this plan keeps in RAM, pinned and cleared while the
        // weights upload; whatever is not taken is freed with the guard.
        struct Prepinned;
        impl Drop for Prepinned {
            fn drop(&mut self) {
                airun_cuda::release_prepinned();
            }
        }
        let kv_ram: usize = placement.shards.iter().map(|s| s.kv_ram_cells.len()).sum();
        if kv_ram > 0 {
            airun_cuda::prepin(config.n_head_kv * placement.ctx * config.kv_type.row_bytes(config.head_dim), 2 * kv_ram);
        }
        let _prepinned = Prepinned;
        let labels = upload_labels(&placement, config.n_run_layers());
        // The tokenizer (2 s for a 248k vocabulary) builds while the weights
        // upload.
        let (attempt, tokenizer) = std::thread::scope(|scope| {
            let tok = scope.spawn(|| Tokenizer::from_gguf(&gguf));
            let attempt = Model::load(&gguf, config.clone(), placement.clone(), &streams, expert_slots.as_deref(), &pool,
                profile.as_ref(), mtp_src.as_ref(), |d, t| {
                let stage = labels.get(d.min(labels.len().saturating_sub(1))).map_or("uploading weights", |s| s.as_str());
                progress(stage, d, t)
            });
            let tokenizer = tok.join().unwrap_or_else(|_| Err(CoreError::Other(
                "building the tokenizer panicked; run the load again".into()).into()));
            (attempt, tokenizer)
        });

        let mut model = match attempt {
            Ok(m) => m,
            Err(e) if opts.allow_fallback && e.is_capacity_error() => {
                // The plan said it fits but the driver disagreed: fragmentation,
                // or another process took memory in between. Drop everything and
                // try a smaller rung.
                drop(streams);
                match no_room(&e, &mut ctx, &mut batch, &mut reserve, &mut margin) {
                    Some(note) => {
                        fallbacks.push(format!("{note} (allocation failed at the planned size)"));
                        continue;
                    }
                    None => return Err(e),
                }
            }
            Err(e) => return Err(e),
        };
        model.expert_profile = profile.take().map(std::cell::RefCell::new);
        model.draft_profile = crate::expert_profile::profile_path(gguf.path(), gguf.file_len(), "draft",
            "AIRUN_DRAFT_PROFILE");

        let tokenizer = tokenizer?;

        let weight_bytes = model.total_bytes;
        let mut placement_out = model.placement.clone();
        let on_disk = placement_out.shards.iter().any(|s| !s.disk_layers.is_empty());
        let run_draft = if disk_draft && !on_disk { DEFAULT_DRAFT.min(draft) } else { draft };
        if disk_draft && on_disk && load_mtp {
            placement_out.notes.push(format!(
                "MTP drafts {draft} tokens per step (not {DEFAULT_DRAFT}): each verify reads the layers on disk \
                 once, so more tokens per pass is faster; --draft sets it"));
        }
        if load_mtp {
            // Each step stops drafting where one more does not pay; only a
            // fixed length (AIRUN_DRAFT_FIXED) runs every step at N.
            let fixed = std::env::var("AIRUN_DRAFT_FIXED").is_ok_and(|v| v.trim() != "0");
            if let Some(note) = draft_too_high(opts.draft, run_draft, config.moe.is_some(), on_disk)
                .filter(|_| fixed) {
                placement_out.notes.push(note);
            }
        }
        // Every buffer a request needs, now: one that fails here takes the
        // next rung, where on the first request it was an error to the user.
        // The scratch and KV caches too: Qwen4-35B-A3B at --parallel 4 -c
        // 248144 -b 1024 ran out on its last KV cache and the load failed.
        let built = Runtime::new(model, tokenizer, streams, batch).and_then(|mut r| {
            r.set_draft(run_draft);
            r.set_slots(config_slots)?;
            r.reserve_buffers()?;
            r.head_share_init()?;
            Ok(r)
        });
        let mut runtime = match built {
            Ok(r) => r,
            Err(e) if opts.allow_fallback && e.is_capacity_error() => {
                match no_room(&e, &mut ctx, &mut batch, &mut reserve, &mut margin) {
                    Some(note) => {
                        fallbacks.push(format!("{note} (the runtime buffers did not fit)"));
                        continue;
                    }
                    None => return Err(e),
                }
            }
            Err(e) => return Err(e),
        };
        // AIRUN_SHOW_PLAN=1 also says how far the plan was from what the
        // runtime allocated (VRAM taken since the GPUs were listed).
        if std::env::var("AIRUN_SHOW_PLAN").is_ok_and(|v| v.trim() == "1") {
            for s in &runtime.model.placement.shards {
                let (Some(d), Ok((free, _))) = (devices.iter().find(|d| d.ordinal == s.device),
                    device::mem_info(s.device)) else { continue };
                let taken = d.free_mem.saturating_sub(free) as f64 / (1u64 << 20) as f64;
                let planned = (s.total_bytes() + expert_stage) as f64 / (1u64 << 20) as f64;
                eprintln!("  GPU {}: planned {planned:.0} MiB, allocated {taken:.0} MiB ({:+.0} MiB)", s.device,
                    taken - planned);
            }
        }
        // Streamed experts: the ones earlier runs routed most, read now
        // instead of one miss at a time under the first request. A failure
        // here only leaves them to be read as they are routed.
        let warm = std::time::Instant::now();
        match runtime.warm_experts() {
            Ok(0) => {}
            Ok(bytes) => eprintln!("note: read {} of the most routed experts into VRAM and RAM in {:.1} s (the routing \
                                    profile of earlier runs; AIRUN_NO_EXPERT_WARM=1 skips this)",
                airun_cuda::human_bytes(bytes), warm.elapsed().as_secs_f64()),
            Err(e) => eprintln!("note: the experts were not read ahead ({e}); they are read as they are routed"),
        }
        // Windows does not hand out the last megabytes.
        let quiet = |dev: i32| !opts.reserve_asked && !cfg!(windows) && airun_cuda::device::device(dev).ok()
            .and_then(|d| airun_cuda::nvml::display_active(&d.pci_bus_id())) == Some(false);
        runtime.fill_spare_vram(&|dev| (if quiet(dev) { reserve.min(QUIET_RESERVE) } else { reserve })
            + vision_room.filter(|v| v.0 == dev).map_or(0, |v| v.1))?;
        // The weights now in VRAM need no mapping; their pages stay cached.
        if std::env::var("AIRUN_KEEP_MAPPED").map_or(true, |v| v.trim() == "0") {
            gguf.release_mapped_pages();
        }
        let ple_warm_off = std::env::var("AIRUN_NO_PLE_WARM").is_ok_and(|v| v.trim() != "0");
        if let Some(t) = runtime.model.ple_table.as_ref().filter(|_| !ple_warm_off) {
            let reserve = opts.ram_reserve.unwrap_or_else(crate::disk::default_ram_reserve);
            let size = airun_cuda::human_bytes(t.bytes());
            // What the file is still read for keeps its place in the cache.
            let idle = !crate::disk::in_use() && !runtime.model.layers.iter().any(|l| matches!(&l.ffn,
                crate::model::FfnWeights::Moe { gate_exps, .. } if gate_exps.expert_file_paths().is_some()));
            let until = "until it is done, prompts read part of its rows from disk (AIRUN_NO_PLE_WARM=1 skips this)";
            match t.warm(reserve, idle) {
                crate::model::PleWarm::Copy => eprintln!("note: copying the {size} n-gram table into RAM in the \
                    background; {until}"),
                crate::model::PleWarm::Cache(n) if n < t.bytes() => eprintln!("note: reading {} of the {size} n-gram \
                    table into the system's file cache in the background, what the free RAM holds; the other rows are \
                    read from disk as they are needed (AIRUN_NO_PLE_WARM=1 skips this)", airun_cuda::human_bytes(n)),
                crate::model::PleWarm::Cache(_) => eprintln!("note: reading the {size} n-gram table into the system's \
                    file cache in the background; {until}"),
                crate::model::PleWarm::No => eprintln!("note: the {size} n-gram table stays on disk, read as prompts \
                    need it (the free RAM holds too little of it), so prompt speed follows the drive's random reads; \
                    close other programs and start again to have it in RAM"),
            }
        }

        return Ok((
            runtime,
            LoadReport {
                config,
                placement: placement_out,
                weight_bytes,
                load_ms: start.elapsed().as_secs_f64() * 1000.0,
                fallbacks,
                vision_streamed,
            },
        ));
    }
}

/// Turns whole layers in RAM into feed-forward columns of every layer in RAM
/// (plan::split_ffn), where the model and the plan allow: one GPU, dense
/// feed-forwards, the RAM part multiplied on the CPU while the GPU runs the
/// rest (Qwen3.8-27B Q4_K_M on a 16 GB card: 12.4 -> 18.7 tok/s).
/// AIRUN_NO_FFN_SPLIT=1 keeps whole layers.
fn split_ffn_plan(placement: &mut Placement, gguf: &GgufFile, config: &Config, batch: usize) {
    let off = |v: &str| std::env::var(v).is_ok_and(|v| v.trim() != "0");
    if config.moe.is_some() || config.hc.is_some() || config.ple.is_some() || off("AIRUN_NO_FFN_SPLIT")
        || off("AIRUN_RAM_ON_GPU") {
        return;
    }
    let f = config.ffn_len as u64;
    let mut align = 1usize;
    let mut col_bytes = Vec::with_capacity(config.n_run_layers());
    for l in 0..config.n_run_layers() {
        let t = |kind: &str| gguf.tensor(&format!("blk.{l}.ffn_{kind}.weight"));
        let (Some(g), Some(u), Some(d)) = (t("gate"), t("up"), t("down")) else { return };
        let Some(layout) = d.ty.layout() else { return };
        if g.n_rows() != f || u.n_rows() != f || d.row_size() != f || 256 % layout.elements as usize != 0 {
            return;
        }
        align = align.max(layout.elements as usize);
        col_bytes.push((g.nbytes + u.nbytes + d.nbytes).div_ceil(f));
    }
    crate::plan::split_ffn(placement, config, &col_bytes, batch, align);
}

/// Of the weights the plan keeps in RAM, moves what `ram_budget` (free RAM
/// past the reserve) cannot pin, after the other pinned buffers, to the disk
/// unless `--no-disk-offload` turned `disk_offload` off; then it only warns.
/// Fails when what stays pinned (KV cells in RAM, experts, layers) is more
/// than the RAM the system has free: the load would end in the OOM killer,
/// not an error.
fn place_on_disk(placement: &mut Placement, sizes: &WeightSizes, gguf: &GgufFile, config: &Config,
                 ram_budget: Option<u64>, mapped_expert_bytes: u64, disk_offload: bool,
                 kv_q4: bool) -> Result<()> {
    let weights = crate::plan::ram_weight_bytes(placement);
    let Some(free) = ram_budget else {
        if disk_offload && weights > 0 {
            placement.notes.push("disk offload: free RAM could not be read on this system, so every \
                layer in RAM stays pinned".into());
        }
        return Ok(());
    };
    let kv: u64 = placement.shards.iter().map(|s| s.kv_ram_bytes).sum();
    let embed = if crate::model::embeds_on_host(config) {
        gguf.tensor("token_embd.weight").map_or(0, |t| t.nbytes)
    } else {
        0
    };
    let budget = free.saturating_sub(kv + embed + mapped_expert_bytes);
    if weights > budget {
        if disk_offload {
            let moved = crate::plan::spill_to_disk(placement, sizes, budget);
            placement.notes.push(format!(
                "disk offload: {} of RAM is free past the reserve for {} of layers, so {} is read from the \
                 model file as it runs (automatic when the RAM is short; --no-disk-offload pins it all); keep the \
                 model on an SSD/NVMe, a hard disk makes this very slow",
                airun_cuda::human_bytes(budget), airun_cuda::human_bytes(weights), airun_cuda::human_bytes(moved)));
        } else {
            placement.notes.push(format!(
                "layers kept in RAM need {} pinned but only {} is free past the reserve; if loading fails or the \
                 system starts paging, drop --no-disk-offload to read the rest from the SSD, or lower --ram-reserve",
                airun_cuda::human_bytes(weights), airun_cuda::human_bytes(budget)));
        }
    }
    let pinned = kv + embed + mapped_expert_bytes + crate::plan::ram_weight_bytes(placement);
    if pinned > 0 {
        placement.notes.push(format!("pinned RAM: {} ({} of it KV cells) of {} free past --ram-reserve",
            airun_cuda::human_bytes(pinned), airun_cuda::human_bytes(kv), airun_cuda::human_bytes(free)));
    }
    // Pinned pages cannot be reclaimed: past the reserve the file reads of
    // the load itself starve, and the OOM killer (systemd-oomd acts on
    // memory pressure) ends the process instead of an error.
    if kv > 0 && pinned > free {
        return Err(CoreError::Other(format!(
            "context {} does not fit this machine: the KV caches the GPUs cannot hold need {} of pinned RAM, \
             and with the experts and layers kept in RAM ({}) that is {} where {} is free past --ram-reserve.\n  \
             Each --parallel slot keeps its own cache at the full context. Try a smaller -c, \
             fewer --parallel{}{}; `AIRUN_SHOW_PLAN=1` prints the plan",
            placement.ctx, airun_cuda::human_bytes(kv),
            airun_cuda::human_bytes(pinned - kv), airun_cuda::human_bytes(pinned), airun_cuda::human_bytes(free),
            if kv_q4 { "" } else { ", --kv-type q4_0" },
            if disk_offload { "" } else { ", or drop --no-disk-offload to read layers from the SSD" })));
    }
    Ok(())
}

/// Where the MTP head comes from: the model file when it carries one, else
/// `--mtp`'s file, else the one `mtp-*.gguf` next to the model that belongs
/// to it. A file of its own must be the same model: architecture, width,
/// vocabulary and trunk depth.
fn mtp_source(path: &Path, gguf: &std::sync::Arc<GgufFile>, config: &Config, explicit: Option<&Path>)
              -> Result<Option<std::sync::Arc<GgufFile>>> {
    if let Some(file) = explicit {
        let side = GgufFile::open(file).map_err(|e| CoreError::Other(format!(
            "--mtp {}: {e}. Pass the mtp-*.gguf written for this model (llama.cpp: convert_hf_to_gguf.py --mtp)",
            file.display())))?;
        return match mtp_mismatch(config, &side) {
            None => {
                eprintln!("MTP head: {}", file.display());
                Ok(Some(std::sync::Arc::new(side)))
            }
            Some(why) => Err(CoreError::Other(format!(
                "--mtp {} does not fit this model: {why}. Use the mtp-*.gguf converted from the same checkpoint",
                file.display()))),
        };
    }
    if crate::model::mtp_supported(gguf.as_ref(), config) {
        return Ok(Some(std::sync::Arc::clone(gguf)));
    }
    if !config.is_hybrid() {
        return Ok(None);
    }
    let Some(dir) = path.parent() else { return Ok(None) };
    let Ok(entries) = std::fs::read_dir(if dir.as_os_str().is_empty() { Path::new(".") } else { dir }) else {
        return Ok(None);
    };
    let mut found: Vec<(std::path::PathBuf, GgufFile)> = Vec::new();
    for e in entries.flatten() {
        let p = e.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
        if !name.starts_with("mtp-") || !name.ends_with(".gguf") || p == path {
            continue;
        }
        if let Ok(side) = GgufFile::open(&p) {
            if mtp_mismatch(config, &side).is_none() {
                found.push((p, side));
            }
        }
    }
    match found.len() {
        0 => Ok(None),
        1 => {
            let (p, side) = found.pop().unwrap();
            eprintln!("MTP head: {} (found next to the model; --mtp picks another, --draft 0 skips it)", p.display());
            Ok(Some(std::sync::Arc::new(side)))
        }
        _ => {
            let names: Vec<String> = found.iter()
                .map(|(p, _)| p.file_name().unwrap_or_default().to_string_lossy().into_owned()).collect();
            eprintln!("note: several MTP heads fit this model ({}); --mtp <file> picks one", names.join(", "));
            Ok(None)
        }
    }
}

/// Why `side` cannot be this model's MTP head, or None when it can.
fn mtp_mismatch(config: &Config, side: &GgufFile) -> Option<String> {
    let arch = side.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("?");
    if arch != config.arch_name {
        return Some(format!("it is a {arch} file and the model is {}", config.arch_name));
    }
    // Not a whole model: a head file may leave out the tokenizer and the
    // embedding (the drafts read the model's), so only what the head needs to
    // fit is compared.
    let key = |k: &str| Config::arch_key(side, arch, k).and_then(|v| v.as_usize());
    let width = key("embedding_length").unwrap_or(0);
    if width != config.n_embd {
        return Some(format!("its width is {width} and the model's {}", config.n_embd));
    }
    let vocab = side.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len())
        .or_else(|| side.tensor("token_embd.weight").and_then(|t| t.dims.get(1)).map(|&d| d as usize));
    if let Some(v) = vocab.filter(|&v| v != config.vocab_size) {
        return Some(format!("its vocabulary has {v} tokens and the model's {}", config.vocab_size));
    }
    let heads = key("nextn_predict_layers").unwrap_or(0);
    if heads != 1 {
        return Some(format!("it declares {heads} MTP heads, and airun runs exactly one"));
    }
    let trunk = key("block_count").unwrap_or(0).saturating_sub(heads);
    if trunk != config.n_run_layers() {
        return Some(format!("its head follows {trunk} layers and the model has {}", config.n_run_layers()));
    }
    if !crate::model::mtp_head_present(side, config) {
        return Some(format!("it has no blk.{}.nextn.eh_proj tensor", config.n_run_layers()));
    }
    // Qwen4 mixes the head's streams before the output (nextn.hc_head_*);
    // the first conversions of its heads left those tensors out.
    if config.hc.is_some() && side.tensor(&format!("blk.{}.nextn.hc_head_norm.weight", config.n_run_layers())).is_none() {
        return Some(format!("it has no blk.{}.nextn.hc_head_norm tensor (an early conversion; newer ones carry it)",
            config.n_run_layers()));
    }
    None
}

/// The context to use when none was asked for: the largest the GPUs hold
/// with every weight still in VRAM, up to what the model was trained for.
///
/// The GPUs are the ones the model takes at the default context (`opts.ctx`)
/// and any as fast. A slower one is used for context only as far as
/// `--prefer` allows (see [`Prefer`]): spreading the model onto it slows
/// every token. When the weights do not fit the
/// GPUs even then (a MoE whose experts go to RAM), the default stays: each
/// gigabyte of KV cache would push weights out of VRAM.
fn auto_ctx(config: &Config, sizes: &WeightSizes, devices: &[Device], opts: &LoadOptions,
            mtp_head: Option<u64>) -> usize {
    let base = opts.ctx;
    let sizes_at = |ctx: usize| {
        let mut s = sizes.clone();
        if let Some(head) = mtp_head {
            s.output += head + config.kv_bytes_per_layer(ctx);
        }
        s
    };
    let req_at = |ctx: usize, split: SplitMode| PlacementRequest {
        ctx,
        batch: opts.batch,
        split,
        gpu_layers: None,
        reserve_bytes: opts.reserve_bytes,
        allow_ctx_shrink: false,
        alloc: AllocMode::Gpu,
        main_gpu: opts.main_gpu,
        device_order: Vec::new(),
        kv_ram_min: 0,
    };
    let Ok(at_base) = plan(config, &sizes_at(base), devices, &req_at(base, opts.split.clone())) else {
        return base;
    };
    // Plus any GPU as fast as those: across equal cards a split costs only
    // the handoff, each card running its share of the layers at the same
    // speed (two RTX 5060 Ti: the 27B goes from 4k to the context both hold).
    let slowest = devices.iter().filter(|d| at_base.devices().contains(&d.ordinal))
        .map(|d| d.perf_score()).fold(f64::INFINITY, f64::min);
    // A slower GPU joins too: the model spreads onto it as the context
    // grows, as far as the pace limit below (--prefer) lets it.
    let used: Vec<Device> = devices.iter()
        .filter(|d| at_base.devices().contains(&d.ordinal) || d.perf_score() >= 0.9 * slowest
            || matches!(opts.split, SplitMode::Auto))
        .cloned().collect();
    let split = match used.as_slice() {
        [one] => SplitMode::Single(one.ordinal),
        _ => opts.split.clone(),
    };
    // Same GPUs, and no smaller prefill batch than the default context got.
    let fits = |ctx: usize| plan(config, &sizes_at(ctx), &used, &req_at(ctx, split.clone()))
        .is_ok_and(|p| p.ctx == ctx && p.batch >= at_base.batch);
    let cap = config.train_ctx.max(base);
    let (mut lo, mut hi) = (base, cap);
    if fits(hi) {
        lo = hi;
    } else {
        while hi - lo > 256 {
            let mid = (lo + (hi - lo) / 2) / 256 * 256;
            if mid <= lo {
                break;
            }
            if fits(mid) { lo = mid } else { hi = mid }
        }
    }
    // Between unequal cards the plan wants the output head on the fastest one
    // (fill_fastest_last): it is read whole every token and again per MTP
    // draft. At the very largest context that layout can stop fitting -- the
    // slow card then holds the embedding *and* layers -- and the planner falls
    // back to filling the fast card first, which leaves the head on the slow
    // one. Qwen3.8-27B NVFP4 on a 5070 Ti + 5060, --draft 3: 127488 tokens with
    // the head on the 5060, 52.5 tok/s, against 63.8 with it on the 5070 Ti.
    // Give up to a quarter of the context to keep the head on the fast card.
    let best = used.iter().map(|d| d.perf_score()).fold(0.0, f64::max);
    let fastest = used.iter().find(|d| d.perf_score() >= best).map(|d| d.ordinal);
    let unequal = used.iter().any(|d| d.perf_score() < 0.9 * best);
    let mut head_note = None;
    let head_fast_at = |ctx: usize| plan(config, &sizes_at(ctx), &used, &req_at(ctx, split.clone()))
        .is_ok_and(|p| p.ctx == ctx && p.batch >= at_base.batch && Some(p.output_device()) == fastest);
    if unequal && opts.main_gpu.is_none() && matches!(opts.split, SplitMode::Auto) && !head_fast_at(lo) {
        let floor = (lo / 4 * 3).max(base);
        let (mut a, mut b) = (floor, lo);
        if head_fast_at(a) {
            while b - a > 256 {
                let mid = (a + (b - a) / 2) / 256 * 256;
                if mid <= a {
                    break;
                }
                if head_fast_at(mid) { a = mid } else { b = mid }
            }
            head_note = Some(format!("note: context {a} instead of {lo}, so the output head stays on the fastest \
                GPU (decoding is faster; -c {lo} takes the larger context)"));
            lo = a;
        }
    }
    // Between unequal cards the context is paid for in speed: the fast card's
    // VRAM holds either cache or weights, and the weights it cannot hold are
    // read at the slow card's pace on every token. The predicted time of a
    // step, in units of the weights read: a card's weights count
    // 1 + SLOW_SHARE for each time its memory bus is narrower than the
    // fastest card's (the embedding is only gathered from), plus SPLIT_SHARE
    // of the whole for each hop between cards. Keep the largest context
    // within `--prefer`'s share of the fastest layout's.
    let bus = |ordinal: i32| used.iter().find(|d| d.ordinal == ordinal)
        .map_or(64.0, |d| d.mem_bus_width_bits.max(64) as f64);
    let widest = used.iter().map(|d| d.mem_bus_width_bits.max(64) as f64).fold(64.0, f64::max);
    let cost_at = |ctx: usize| -> Option<f64> {
        let p = plan(config, &sizes_at(ctx), &used, &req_at(ctx, split.clone())).ok()?;
        let read = |s: &crate::plan::Shard| {
            s.weight_bytes.saturating_sub(if s.hosts_embedding { sizes.embedding } else { 0 }) as f64
        };
        let handoffs = p.shards.len().saturating_sub(1) as f64;
        (p.ctx == ctx && p.batch >= at_base.batch).then(|| {
            p.shards.iter().map(|s| read(s) * (1.0 + SLOW_SHARE * (widest / bus(s.device) - 1.0))).sum::<f64>()
                + handoffs * SPLIT_SHARE * p.shards.iter().map(read).sum::<f64>()
        })
    };
    let mut note = "the most the GPUs hold with every weight in VRAM".to_string();
    if let (true, Some(share), Some(fastest), Some(at_lo)) = (unequal, opts.prefer.slowdown(), cost_at(base), cost_at(lo)) {
        let limit = fastest * (1.0 + share) * 1.0001;
        if at_lo > limit {
            let (mut a, mut b) = (base, lo);
            while b - a > 256 {
                let mid = (a + (b - a) / 2) / 256 * 256;
                if mid <= a {
                    break;
                }
                if cost_at(mid).is_some_and(|c| c <= limit) { a = mid } else { b = mid }
            }
            let slower = (at_lo / cost_at(a).unwrap_or(fastest) - 1.0) * 100.0;
            let kept = format!("within {:.0}% of its fastest", share * 100.0);
            note = format!("the most that keeps decoding {kept} (the {lo} the GPUs hold would put more layers \
                on the slower one, about {slower:.0}% slower per token; --prefer context takes it)");
            head_note = None;
            lo = a;
        }
    }
    if let Some(n) = head_note {
        eprintln!("{n}");
    }
    if lo > base {
        eprintln!("context: {lo} tokens, {note} (-c sets it)");
    }
    lo
}

/// What a weight byte read by the CPU costs a decode step against one read
/// from VRAM: about their bandwidths' ratio (RTX 5060 Ti 448 GB/s against
/// dual-channel DDR4's 27 GB/s through the AVX2 kernels; DDR5 and wider
/// cards keep it in the same range).
const CPU_BYTE_COST: f64 = 16.0;

/// Predicted decode gain a smaller prompt batch must bring to be chosen.
const AUTO_BATCH_GAIN: f64 = 0.05;

/// The prompt batch to use when none was asked for and the weights do not
/// fit the GPUs: a smaller one, when its smaller prefill scratch keeps enough
/// layers off the CPU to make decoding at least AUTO_BATCH_GAIN faster.
/// Qwen3.8-27B Q4_K_M on one RTX 5060 Ti 16 GB, feed-forward columns in RAM
/// (plan::split_ffn): 256 leaves 1536 columns a layer to the CPU where 512
/// leaves 1792, 16.8 -> 18.3 tok/s, for 5% slower long prompts (881 -> 832
/// tok/s at 3.8k tokens); 128 moves no more. Dense models only: a MoE's
/// experts in RAM are planned apart.
fn auto_batch(gguf: &GgufFile, config: &Config, sizes: &WeightSizes, devices: &[Device], opts: &LoadOptions,
    mtp: bool) -> Option<usize> {
    if !opts.batch_auto || opts.gpu_layers.is_some() {
        return None;
    }
    if let Some(b) = larger_batch(gguf, config, sizes, devices, opts, mtp) {
        return Some(b);
    }
    if opts.alloc == AllocMode::Gpu || config.moe.is_some() {
        return None;
    }
    // The embedding is only gathered from, a row per token.
    let total = sizes.total().saturating_sub(sizes.embedding) as f64;
    let cost = |batch: usize| -> Option<f64> {
        let req = PlacementRequest {
            ctx: opts.ctx,
            batch,
            split: opts.split.clone(),
            gpu_layers: None,
            reserve_bytes: opts.reserve_bytes,
            allow_ctx_shrink: false,
            alloc: opts.alloc,
            main_gpu: opts.main_gpu,
            device_order: Vec::new(),
            kv_ram_min: 0,
        };
        let mut p = plan(config, sizes, devices, &req).ok().filter(|p| p.ctx == opts.ctx && p.batch == batch)?;
        // As the load does: feed-forward columns in RAM where that applies.
        split_ffn_plan(&mut p, gguf, config, batch);
        Some(total + (CPU_BYTE_COST - 1.0) * crate::plan::ram_weight_bytes(&p) as f64)
    };
    let base = cost(opts.batch)?;
    if base <= total {
        return None;
    }
    // The largest batch within half a percent of the best.
    let tries: Vec<(usize, f64)> = [256, 128].into_iter().filter(|&b| b < opts.batch)
        .filter_map(|b| cost(b).map(|c| (b, c))).collect();
    let best = tries.iter().map(|&(_, c)| c).fold(base, f64::min);
    let (batch, c) = tries.into_iter().find(|&(_, c)| c <= best * 1.005)?;
    let gain = base / c - 1.0;
    if gain < AUTO_BATCH_GAIN {
        return None;
    }
    eprintln!("note: prompt batch {batch} instead of {}: its smaller scratch keeps more weights in VRAM, about {:.0}% \
               faster decoding (-b {} ingests long prompts faster)", opts.batch, gain * 100.0, opts.batch);
    Some(batch)
}

/// The part of model::spec_scratch_bytes that grows with the prompt batch.
fn mtp_rows_bytes(config: &Config, mtp: bool, batch: usize) -> u64 {
    if mtp { crate::model::spec_scratch_bytes(config, batch, 0) - crate::model::spec_scratch_bytes(config, 0, 0) } else { 0 }
}

/// Larger prompt batches tried, largest first, when none was asked for.
const AUTO_BATCH_UP: [usize; 2] = [2048, 1024];

/// Share of a MoE's VRAM expert slots a larger prompt batch may take.
const AUTO_BATCH_SLOT_LOSS: f64 = 0.05;

/// A prompt batch above the default when its larger scratch costs the run
/// next to nothing: the weights that fit the GPUs at the default batch still
/// do, at the same context, or (MoE experts in RAM) it takes at most
/// AUTO_BATCH_SLOT_LOSS of the expert slots. Each forward pass reads every
/// weight once whatever its token count, so long prompts ingest faster.
/// Qwen4-35B-A3B Q4_K_M on two GPUs, n-gram table in RAM: 2865-2952 tok/s at
/// 4k tokens with 512, 2967-3136 with 2048 (32k: 2312 against 2750), decode
/// unchanged.
fn larger_batch(gguf: &GgufFile, config: &Config, sizes: &WeightSizes, devices: &[Device], opts: &LoadOptions,
    mtp: bool) -> Option<usize> {
    let at = |batch: usize| LoadOptions { batch, ..opts.clone() };
    // The MTP head's rows grow with the batch too (sizes.output holds them).
    let sized = |batch: usize| {
        let mut s = sizes.clone();
        s.output = (s.output + mtp_rows_bytes(config, mtp, batch)).saturating_sub(mtp_rows_bytes(config, mtp, opts.batch));
        s
    };
    let fits_whole = |batch: usize| {
        let req = PlacementRequest {
            ctx: opts.ctx,
            batch,
            split: opts.split.clone(),
            gpu_layers: None,
            reserve_bytes: opts.reserve_bytes,
            allow_ctx_shrink: false,
            alloc: opts.alloc,
            main_gpu: opts.main_gpu,
            device_order: Vec::new(),
            kv_ram_min: 0,
        };
        plan(config, &sized(batch), devices, &req).ok().is_some_and(|mut p| {
            split_ffn_plan(&mut p, gguf, config, batch);
            p.ctx == opts.ctx && p.batch == batch && crate::plan::ram_weight_bytes(&p) == 0
        })
    };
    let slots = |batch: usize| match plan_experts_at(gguf, config, &sized(batch), devices, &at(batch), opts.ctx) {
        ExpertFit::Plan(p) => p.slots.iter().copied().min(),   // as many in every layer (deal_experts comes later)
        _ => None,
    };
    let base_slots = if config.moe.is_some() && opts.alloc != AllocMode::Gpu && !fits_whole(opts.batch) {
        Some(slots(opts.batch)?)
    } else {
        None
    };
    let batch = AUTO_BATCH_UP.into_iter().filter(|&b| b > opts.batch).find(|&b| match base_slots {
        None => fits_whole(b),
        Some(s) => slots(b).is_some_and(|t| t as f64 >= s as f64 * (1.0 - AUTO_BATCH_SLOT_LOSS)),
    })?;
    eprintln!("note: prompt batch {batch}: the GPUs have room for its scratch, so long prompts ingest faster \
               (-b {} uses less VRAM)", opts.batch);
    Some(batch)
}

/// How a MoE model too big for the GPUs is spread: expert slots per layer,
/// and (when it decides the split) layers per device in the planner's order.
struct ExpertPlan {
    slots: Vec<usize>,
    counts: Option<Vec<f32>>,
    /// The device order `counts` is in, which the planner must follow.
    order: Vec<i32>,
    note: String,
    /// KV caches the slots were sized on leaving VRAM (PlacementRequest::kv_ram_min).
    kv_ram: usize,
    /// Experts of every layer the last GPU of `order` holds and computes, and
    /// their bytes (see [`plan_pool`]); 0 without a pool.
    pool: (usize, u64),
}

/// Host-to-device bandwidth below which a GPU only takes layers whose experts
/// all fit in its VRAM: reading experts across a PCIe 3.0 x4 slot (measured
/// 1.6 GB/s on a 5060 Ti) cost more than the rest of the layer.
const SLOW_LINK_GBPS: f64 = 8.0;

/// Plans expert residency for a MoE model too big for the GPUs, or `None`
/// when it fits whole or is not MoE. GPUs with a slow host link get whole
/// layers, all experts resident; the rest of the layers go to the fast-link
/// GPUs with as many expert slots per layer as their VRAM holds, the other
/// experts left in host memory.
/// What [`plan_experts_at`] found at one context size.
enum ExpertFit {
    /// The whole model fits the GPUs: no expert stays in RAM.
    NotNeeded,
    Plan(ExpertPlan),
    /// Not even the active experts fit beside the rest.
    TooFew,
}

/// VRAM a GPU with experts in RAM stages them through (runtime::expert_stage_bytes).
fn expert_stage(gguf: &GgufFile, config: &Config) -> u64 {
    let Some(moe) = config.moe.as_ref() else { return 0 };
    let stride = (0..config.n_run_layers()).flat_map(|l| ["gate", "up", "down"].map(|k| (l, k)))
        .filter_map(|(l, k)| gguf.tensor(&format!("blk.{l}.ffn_{k}_exps.weight")))
        .map(|t| t.nbytes / moe.n_experts as u64).max().unwrap_or(0);
    crate::runtime::expert_stage_bytes(stride)
}

/// VRAM kept per layer a slow-link GPU holds whole: its few allocations (the
/// expert stacks, the matrices' arena, the caches) round up to 2 MiB each.
const WHOLE_LAYER_SLACK: u64 = 12 << 20;

/// Whether a GPU with a slow host link may hold a pool of experts instead of
/// whole layers (see [`plan_pool`]); AIRUN_EXPERT_POOL=0 says no.
fn pool_enabled() -> bool {
    std::env::var("AIRUN_EXPERT_POOL").map_or(true, |v| v.trim() != "0")
}

/// The plan for two GPUs, the second behind a slow host link, that gives the
/// second no layer: it holds the output head, the MTP head and as many experts
/// of every layer as fit beside them, and computes those while the first GPU,
/// which runs every layer, computes the ones it holds (expert_pool.rs). Only a
/// pass's activations cross the slow link. With whole layers there instead the
/// GPUs take turns on a decode pass, and half of the VRAM is filled with
/// experts that are hardly ever routed to.
///
/// None when the first GPU cannot hold the layers' other weights and state
/// with a few times the active experts, or the experts are of a type the
/// decode's integer kernels do not take.
#[allow(clippy::too_many_arguments)]
fn plan_pool(gguf: &GgufFile, config: &Config, sizes: &WeightSizes, used: &[&Device], opts: &LoadOptions, ctx: usize,
    experts: &[u64], state: &dyn Fn(usize) -> u64, main_budget: u64) -> Option<ExpertPlan> {
    let moe = config.moe.as_ref()?;
    let ne = moe.n_experts as u64;
    let n_layers = config.n_run_layers();
    let taken = |l: usize| ["gate", "up", "down"].iter().all(|k| gguf.tensor(&format!("blk.{l}.ffn_{k}_exps.weight"))
        .is_some_and(|t| airun_cuda::hybrid::moe_q8_takes(airun_cuda::ops::KernelType(t.ty.id() as i32), 1)))
        && !crate::model::expert_scales_in(gguf, l);
    if !pool_enabled() || used.len() != 2 || config.tied_embeddings || !(0..n_layers).all(taken) {
        return None;
    }
    // Its share of a prompt batch goes through the tensor-core grouped kernels.
    let grouped = |l: usize| {
        let row = |k: &str| gguf.tensor(&format!("blk.{l}.ffn_{k}_exps.weight"))
            .map_or(0, |t| (t.nbytes / (t.n_elements() / t.dims[0].max(1)).max(1)) as usize);
        airun_cuda::device::set_device(used[1].ordinal).is_ok()
            && airun_cuda::hybrid::moe_grouped_mma(16, config.n_embd, moe.expert_ff, row("gate"), row("down"))
    };
    if !(0..n_layers).all(grouped) {
        return None;
    }
    // One expert of every layer, and what else the first GPU holds.
    let per_slot: u64 = (0..n_layers).map(|l| experts[l] / ne).sum();
    let base: u64 = sizes.embedding + crate::runtime::pool_home_bytes(config.n_embd, opts.batch)
        + (0..n_layers).map(|l| sizes.per_layer[l] - experts[l] + state(l)).sum::<u64>();
    let (_, freed) = other_slots_kv(config, opts, ctx, n_layers, 1);
    let slots = (main_budget.saturating_sub(base - freed.min(base)) / per_slot.max(1)) as usize;
    // What it does for the first besides (index_share.rs, pool_ahead.rs, ple_share.rs).
    let besides = crate::runtime::index_share_bytes(config, ctx) + crate::runtime::pool_ahead_bytes(config)
        + crate::runtime::ple_share_bytes(gguf, config);
    let room = used[1].free_mem.saturating_sub(opts.reserve_bytes + expert_stage(gguf, config) + POOL_SLACK
        + crate::plan::scratch_bytes(config, opts.batch, ctx, true) + sizes.output + sizes.other + besides);
    let pool = (room / per_slot.max(1)) as usize;
    let k = moe.n_experts_used;
    if slots < 4 * k || pool < k || slots + pool > moe.n_experts {
        return None;
    }
    Some(ExpertPlan {
        slots: vec![slots; n_layers],
        counts: Some(vec![n_layers as f32, 0.0]),
        order: used.iter().map(|d| d.ordinal).collect(),
        note: format!("MoE experts: {slots} of {} per layer in VRAM on GPU {}, which runs every layer; {pool} more on \
                       GPU {}, computed there at the same time (AIRUN_EXPERT_POOL=0 gives it whole layers)",
                      moe.n_experts, used[0].ordinal, used[1].ordinal),
        kv_ram: 0,
        pool: (pool, pool as u64 * per_slot + besides),
    })
}

/// Deals the same VRAM out unevenly: `slots` of each layer on its own GPU and
/// `pool` on the other, as many in every layer until here, by how far the
/// layer's routing spreads (expert_profile::deal_slots). A layer keeps at least
/// half of what it had, for text unlike what the profile has seen.
fn deal_experts(gguf: &GgufFile, config: &Config, profile: &crate::expert_profile::ExpertProfile, slots: &mut [usize],
    pool: &mut [usize]) {
    let Some(ne) = config.moe.as_ref().map(|m| m.n_experts) else { return };
    let layers: Vec<usize> = (0..slots.len()).filter(|&l| slots[l] < ne).collect();
    if layers.is_empty() || !layers.iter().all(|&l| profile.knows(l)) {
        return;
    }
    let away = |pool: &[usize], l: usize| pool.get(l).copied().unwrap_or(0);
    let bytes: Vec<u64> = layers.iter().map(|&l| ["gate", "up", "down"].iter()
        .filter_map(|k| gguf.tensor(&format!("blk.{l}.ffn_{k}_exps.weight")).map(|t| t.nbytes / ne as u64)).sum()).collect();
    let of = |n: &dyn Fn(usize) -> usize| layers.iter().zip(&bytes).map(|(&l, b)| n(l) as u64 * b).sum::<u64>();
    let (own, all) = (of(&|l| slots[l]), of(&|l| slots[l] + away(pool, l)));
    let least: Vec<usize> = layers.iter().map(|&l| (slots[l] + away(pool, l)) / 2).collect();
    let next: Vec<Vec<f32>> = layers.iter().zip(&least).map(|(&l, &n)| {
        let mut s = profile.shares(l).unwrap_or_default();
        s.sort_by(|a, b| b.total_cmp(a));
        s.split_off(n)
    }).collect();
    let held: u64 = least.iter().zip(&bytes).map(|(&n, b)| n as u64 * b).sum();
    let more = crate::expert_profile::deal_slots(&next, &bytes, all.saturating_sub(held));
    let share = own as f64 / all.max(1) as f64;
    for (i, &l) in layers.iter().enumerate() {
        let n = least[i] + more[i];
        slots[l] = (n as f64 * share) as usize;
        if let Some(p) = pool.get_mut(l) {
            *p = (n as f64 * (1.0 - share)) as usize;
        }
    }
}

/// VRAM the pool's GPU keeps free of experts: its buffers' rounding, and the
/// pool's own.
const POOL_SLACK: u64 = 192 << 20;

/// The expert plan at the requested context or, if that leaves no room for
/// the active experts and fallback is allowed, at the largest halving of it
/// that does; the planner then shrinks the context to the same size. Before,
/// a context too large for the experts gave up on the plan and the planner
/// shrank to 512 with every expert counted in VRAM, then failed.
fn plan_experts(gguf: &GgufFile, config: &Config, sizes: &WeightSizes, devices: &[Device],
    opts: &LoadOptions) -> Option<ExpertPlan> {
    let mut ctx = opts.ctx;
    loop {
        match plan_experts_at(gguf, config, sizes, devices, opts, ctx) {
            ExpertFit::NotNeeded => return None,
            ExpertFit::Plan(p) => return Some(p),
            ExpertFit::TooFew if opts.allow_fallback && ctx > 512 => ctx = (ctx / 2).max(512),
            ExpertFit::TooFew => return None,
        }
    }
}

fn plan_experts_at(gguf: &GgufFile, config: &Config, sizes: &WeightSizes, devices: &[Device],
    opts: &LoadOptions, ctx: usize) -> ExpertFit {
    let Some(moe) = config.moe.as_ref() else { return ExpertFit::NotNeeded };
    let ne = moe.n_experts as u64;
    let mut used: Vec<&Device> = match &opts.split {
        SplitMode::Single(target) => devices.iter().filter(|d| d.ordinal == *target).collect(),
        _ => devices.iter().collect(),
    };
    // The planner's order: the main GPU (by default the fastest) first, which
    // takes the first layers.
    used.sort_by(|a, b| b.perf_score().partial_cmp(&a.perf_score())
        .unwrap_or(std::cmp::Ordering::Equal).then(a.ordinal.cmp(&b.ordinal)));
    if let Some(i) = opts.main_gpu.and_then(|m| used.iter().position(|d| d.ordinal == m)) {
        let d = used.remove(i);
        used.insert(0, d);
    }
    let n_layers = config.n_run_layers();
    let state = |l: usize| match config.layer_kind(l) {
        crate::config::LayerKind::Attention => config.kv_bytes_per_layer(ctx),
        crate::config::LayerKind::LinearAttention => config.ssm_bytes_per_layer(),
    };
    let experts: Vec<u64> = (0..n_layers).map(|l| ["gate", "up", "down"].iter()
        .filter_map(|k| gguf.tensor(&format!("blk.{l}.ffn_{k}_exps.weight")).map(|t| t.nbytes)).sum()).collect();
    let budget = |d: &Device| {
        let b = d.free_mem.saturating_sub(opts.reserve_bytes);
        b - b / 16 - crate::plan::scratch_bytes(config, opts.batch, ctx, true)
    };
    let total_budget: u64 = used.iter().map(|d| budget(d)).sum();
    let fixed = sizes.embedding + sizes.output + sizes.other;
    let full: u64 = (0..n_layers).map(|l| sizes.per_layer[l] + state(l)).sum::<u64>() + fixed;
    if full <= total_budget {
        return ExpertFit::NotNeeded;
    }

    // Measured on one GPU too, before the weights take the VRAM: the CPU
    // weighs it against its own speed for prompt batches (moe_cpu.rs).
    let gbps: Vec<Option<f64>> = used.iter().map(|d| h2d_gbps(d.ordinal)).collect();
    let mut slow: Vec<bool> = if used.len() > 1 { slow_links(&gbps) } else { vec![false] };
    // Slow-link GPUs take the last layers, so they go last in the order the
    // planner lays layers out in. On two identical cards the performance
    // order falls back to the ordinal, and a slow-link card at ordinal 0 used
    // to get the first layers with the last layers' expert counts: Qwen4 on
    // two RTX 5060 Ti failed to load, one card 7 GiB over.
    let mut paired: Vec<(&Device, bool)> = used.iter().copied().zip(slow.iter().copied()).collect();
    paired.sort_by_key(|&(_, s)| s);
    used = paired.iter().map(|&(d, _)| d).collect();
    slow = paired.iter().map(|&(_, s)| s).collect();
    if slow == [false, true] && matches!(opts.split, SplitMode::Auto) {
        if let Some(p) = plan_pool(gguf, config, sizes, &used, opts, ctx, &experts, &state, budget(used[0])) {
            return ExpertFit::Plan(p);
        }
    }
    // Whole layers for the slow-link GPUs, taken from the end, where the
    // planner puts its last devices; the output head sits with the last one.
    let mut counts = vec![0usize; used.len()];
    let mut end = n_layers;
    for di in (0..used.len()).rev() {
        if !slow[di] || slow.iter().all(|&s| s) {
            continue;
        }
        // The planner's own budget and scratch for this GPU, not the margin
        // the fast GPUs' slots leave (`budget`): only whole layers go here,
        // so what is left over serves nothing.
        let last = di == used.len() - 1;
        let mut room = used[di].free_mem.saturating_sub(opts.reserve_bytes + expert_stage(gguf, config)
            + crate::plan::scratch_bytes(config, opts.batch, ctx, last)
            + if last { sizes.output + sizes.other } else { 0 });
        while end > 0 {
            let cost = sizes.per_layer[end - 1] + state(end - 1) + WHOLE_LAYER_SLACK;
            if cost > room { break; }
            room -= cost;
            end -= 1;
            counts[di] += 1;
        }
    }
    // The fast GPUs share layers 0..end with uniform slots.
    let fast: Vec<usize> = (0..used.len()).filter(|&i| !(slow[i] && !slow.iter().all(|&s| s))).collect();
    let fast_budget: u64 = fast.iter().map(|&i| budget(used[i])).sum();
    let out_on_fast = counts.last().copied().unwrap_or(0) == 0;
    let fast_fixed = sizes.embedding + if out_on_fast { sizes.output + sizes.other } else { 0 };
    let base: u64 = (0..end).map(|l| sizes.per_layer[l] - experts[l] + state(l)).sum::<u64>() + fast_fixed;
    let per_slot: u64 = (0..end).map(|l| experts[l] / ne).sum();
    let fit = |base: u64| if per_slot == 0 { moe.n_experts } else {
        ((fast_budget.saturating_sub(base) / per_slot) as usize).min(moe.n_experts)
    };
    let mut slots_fast = fit(base);
    // Too little room for the active experts: count on the planner keeping
    // the fewest KV caches in RAM (plan.rs, kv_spill_order) that make it,
    // each read through one VRAM stage per GPU. Qwen4-35B-A3B on an RTX 5060
    // 8 GB at -c 262144 --kv-type q8_0: 3.4 GiB of cache left room for 2.
    let mut kv_moved = 0;
    if slots_fast < moe.n_experts_used && crate::plan::kv_spills(config, opts.alloc) {
        let one = config.kv_stage_bytes(ctx);
        let cells = (0..end).filter(|&l| config.layer_kind(l) == crate::config::LayerKind::Attention).count()
            * config.slots.max(1);
        for m in 1..=cells {
            let freed = (m as u64 * one).saturating_sub(fast.len() as u64 * one);
            let s = fit(base.saturating_sub(freed));
            if s >= moe.n_experts_used {
                slots_fast = s;
                kv_moved = m;
                break;
            }
        }
    }
    if slots_fast < moe.n_experts_used {
        return ExpertFit::TooFew;
    }
    let (others, freed) = other_slots_kv(config, opts, ctx, end, fast.len());
    if slots_fast < moe.n_experts && others > kv_moved {
        slots_fast = slots_fast.max(fit(base.saturating_sub(freed)));
    }
    // Split the fast layers in proportion to the fast GPUs' budgets.
    let mut left = end;
    for (k, &i) in fast.iter().enumerate() {
        let c = if k + 1 == fast.len() { left } else {
            ((end as u64 * budget(used[i]) / fast_budget.max(1)) as usize).min(left)
        };
        counts[i] = c;
        left -= c;
    }
    let slots: Vec<usize> = (0..n_layers).map(|l| if l < end { slots_fast } else { moe.n_experts }).collect();
    let whole = n_layers - end;
    let note = if whole > 0 {
        format!("MoE experts: {slots_fast} of {} per layer in VRAM on layers 0..{}; layers {end}..{} whole on the \
                 GPU(s) with a slow host link", moe.n_experts, end.saturating_sub(1), n_layers - 1)
    } else {
        format!("MoE expert cache: {slots_fast} slots per layer (sized to fill the GPUs; --expert-cache overrides)")
    };
    ExpertFit::Plan(ExpertPlan {
        slots,
        counts: (whole > 0).then(|| counts.iter().map(|&c| c as f32).collect()),
        order: used.iter().map(|d| d.ordinal).collect(),
        note,
        kv_ram: kv_moved,
        pool: (0, 0),
    })
}

/// With --parallel, the other slots' KV caches go to RAM before experts do: a
/// pass reads a cache only as far as it is filled, an expert missing from VRAM
/// every pass. The experts' slots are sized as if slots 1.. had the caches of
/// layers `0..end` in RAM, and the planner spills what it must
/// (plan::kv_spill_order, slot 0 last). Returns how many caches those are, and
/// the VRAM they free on `gpus` GPUs, each of which reads them through a stage.
///
/// Qwen4-35B-A3B at --parallel 4 -c 248144 --kv-type q4_0: 168 -> 218 of 256
/// experts in VRAM, a 17k-token prompt 495 -> 960 tok/s (1592 at --parallel
/// 1). Passing the count as kv_ram_min instead left GPU 0 with 1.2 GiB unused
/// and two of slot 0's caches in RAM.
fn other_slots_kv(config: &Config, opts: &LoadOptions, ctx: usize, end: usize, gpus: usize) -> (usize, u64) {
    if config.slots < 2 || !crate::plan::kv_spills(config, opts.alloc) || std::env::var_os("AIRUN_KV_VRAM_SLOTS").is_some() {
        return (0, 0);
    }
    let one = config.kv_stage_bytes(ctx);
    let caches = (0..end).filter(|&l| config.layer_kind(l) == crate::config::LayerKind::Attention).count()
        * (config.slots - 1);
    (caches, (caches as u64 * crate::config::vram_alloc_bytes(one)).saturating_sub(gpus as u64 * one))
}

/// Which GPUs, with these host-to-device bandwidths, count as having a slow
/// link: below [`SLOW_LINK_GBPS`] and under half the best link. Every card
/// below the threshold used to make none slow: a 5060 Ti on PCIe 3.0 x8
/// (~6.5 GB/s) next to a 3060 on x1 (~0.8) spread the missing experts over
/// both, and the 3060's layers read theirs at 0.8 GB/s every prompt pass.
fn slow_links(gbps: &[Option<f64>]) -> Vec<bool> {
    let best = gbps.iter().flatten().copied().fold(0.0f64, f64::max);
    gbps.iter().map(|g| g.is_some_and(|g| g < SLOW_LINK_GBPS && 2.0 * g < best)).collect()
}

/// Pinned host-to-device bandwidth of `ordinal` in GB/s, measured once per
/// process (see [`measure_h2d_gbps`]).
pub fn h2d_gbps(ordinal: i32) -> Option<f64> {
    static SEEN: std::sync::Mutex<Vec<(i32, Option<f64>)>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, g)) = seen.iter().find(|(o, _)| *o == ordinal) {
        return g;
    }
    // Once the weights are in, 64 MiB of VRAM may not be free: smaller
    // copies then, which still give the link's speed within a few percent.
    let g = measure_h2d_gbps(ordinal, 64 << 20).or_else(|| measure_h2d_gbps(ordinal, 8 << 20));
    seen.push((ordinal, g));
    g
}

/// Pinned host-to-device bandwidth of `ordinal`, from a few copies of
/// `bytes`; leaves `ordinal` the current device.
fn measure_h2d_gbps(ordinal: i32, bytes: usize) -> Option<f64> {
    device::set_device(ordinal).ok()?;
    let stream = Stream::new(ordinal).ok()?;
    let host = airun_cuda::PinnedBuffer::<u8>::new(bytes).ok()?;
    let dev = airun_cuda::DeviceBuffer::<u8>::new(ordinal, bytes).ok()?;
    dev.copy_from_host_at(0, host.as_slice(), &stream).ok()?;
    stream.synchronize().ok()?;
    let t = std::time::Instant::now();
    for _ in 0..3 {
        dev.copy_from_host_at(0, host.as_slice(), &stream).ok()?;
    }
    stream.synchronize().ok()?;
    Some(3.0 * bytes as f64 / t.elapsed().as_secs_f64() / 1e9)
}

/// The progress stage after each of Model::load's steps (index = steps done):
/// "uploading weights" on one GPU; on several, the embedding/output steps and
/// then, per layer, the GPU it goes to ("-> GPU 1 RTX 5060, layers 52..63"),
/// or RAM for layers kept there.
fn upload_labels(placement: &Placement, n_run: usize) -> Vec<String> {
    let total = n_run + 3;
    if placement.shards.len() < 2 {
        return vec!["uploading weights".to_string(); total + 1];
    }
    let label = |l: usize| -> String {
        let Some(s) = placement.shards.iter().find(|s| s.layers.contains(&l)) else {
            return "uploading weights".to_string();
        };
        let range = |v: &[usize]| match (v.first(), v.last()) {
            (Some(a), Some(b)) => format!("{a}..{b}"),
            _ => String::new(),
        };
        if s.disk_layers.contains(&l) {
            format!("-> disk via GPU {}, layers {}", s.device, range(&s.disk_layers))
        } else if s.ram_layers.contains(&l) {
            format!("-> RAM via GPU {}, layers {}", s.device, range(&s.ram_layers))
        } else {
            let vram: Vec<usize> = s.layers.iter().copied().filter(|x| !s.ram_layers.contains(x)).collect();
            let name = s.device_name.trim_start_matches("NVIDIA ").trim_start_matches("GeForce ");
            format!("-> GPU {} {name}, layers {}", s.device, range(&vram))
        }
    };
    (0..=total)
        .map(|d| if d < 3 { "embedding + output".to_string() } else { label((d - 3).min(n_run.saturating_sub(1))) })
        .collect()
}

/// VRAM that stays free of experts on a GPU without a desktop.
const QUIET_RESERVE: u64 = 128 << 20;

/// The next smaller configuration to try, or `None` when out of options.
///
/// Batch shrinks first because it costs only prefill speed; context shrinks
/// second because it changes what the model can do; the reserve is given up last
/// because eating into it risks a driver-level failure.
fn next_rung(ctx: &mut usize, batch: &mut usize, reserve: &mut u64) -> Option<String> {
    if *batch > 64 {
        *batch = (*batch / 2).max(64);
        return Some(format!("batch size reduced to {batch}"));
    }
    if *ctx > 512 {
        *ctx = (*ctx / 2).max(512);
        return Some(format!("context reduced to {ctx}"));
    }
    if *reserve > (128 << 20) {
        *reserve = 128 << 20;
        return Some("VRAM reserve reduced to 128 MiB".to_string());
    }
    None
}

/// Resolves the requested GPU ordinals, or every usable device.
fn select_devices(requested: &[i32]) -> Result<Vec<Device>> {
    let all = device::devices()?;
    if all.is_empty() {
        return Err(CoreError::NoDevices);
    }

    let usable: Vec<Device> = all
        .into_iter()
        .filter(|d| d.generation().is_supported())
        .collect();
    if usable.is_empty() {
        return Err(CoreError::NoDevices);
    }

    if requested.is_empty() {
        return Ok(usable);
    }

    let mut out = Vec::new();
    for &ord in requested {
        match usable.iter().find(|d| d.ordinal == ord) {
            Some(d) => out.push(d.clone()),
            None => {
                return Err(CoreError::Other(format!(
                    "GPU {ord} was requested with --gpus but is not usable. \
                     Run `airun gpu` to see the available ordinals."
                )));
            }
        }
    }
    Ok(out)
}

/// Formats messages into the ChatML layout Qwen and most chat models use.
///
/// The GGUF ships a Jinja template, which airun stores but does not evaluate;
/// ChatML covers the models the runtime supports today. Anything else should be
/// passed pre-formatted with `--raw`.
pub fn apply_chat_template(system: Option<&str>, user: &str, prefill: Option<&str>) -> String {
    let mut out = String::new();
    if let Some(sys) = system {
        out.push_str("<|im_start|>system\n");
        out.push_str(sys);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>user\n");
    out.push_str(user);
    out.push_str("<|im_end|>\n");
    out.push_str("<|im_start|>assistant\n");
    if let Some(p) = prefill {
        out.push_str(p);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_warning_only_past_the_tested_range() {
        // Defaults never warn, whatever their value.
        assert!(draft_too_high(None, 6, false, true).is_none());
        // MoE: 3 is fine, 4 is the cliff seen on a 35B-A3B.
        assert!(draft_too_high(Some(3), 3, true, false).is_none());
        let w = draft_too_high(Some(4), 4, true, false).unwrap();
        assert!(w.starts_with("--draft 4") && w.contains("--draft 2"), "{w}");
        // Dense: 5 fine, 6 warns; on disk 8 is still fine.
        assert!(draft_too_high(Some(5), 5, false, false).is_none());
        assert!(draft_too_high(Some(6), 6, false, false).is_some());
        assert!(draft_too_high(Some(8), 8, false, true).is_none());
    }

    #[test]
    fn fallback_ladder_shrinks_batch_then_context_then_reserve() {
        let (mut ctx, mut batch, mut reserve) = (4096usize, 512usize, 384u64 << 20);

        assert!(next_rung(&mut ctx, &mut batch, &mut reserve).unwrap().contains("batch"));
        assert_eq!(batch, 256);
        assert_eq!(ctx, 4096, "context should not move while batch can shrink");

        while batch > 64 {
            next_rung(&mut ctx, &mut batch, &mut reserve);
        }
        assert!(next_rung(&mut ctx, &mut batch, &mut reserve).unwrap().contains("context"));
        assert_eq!(ctx, 2048);
    }

    #[test]
    fn fallback_ladder_terminates() {
        let (mut ctx, mut batch, mut reserve) = (4096usize, 512usize, 384u64 << 20);
        let mut steps = 0;
        while next_rung(&mut ctx, &mut batch, &mut reserve).is_some() {
            steps += 1;
            assert!(steps < 64, "ladder did not terminate");
        }
        assert_eq!(batch, 64);
        assert_eq!(ctx, 512);
    }

    #[test]
    fn chat_template_is_well_formed_chatml() {
        let s = apply_chat_template(Some("Be brief."), "Hello", None);
        assert!(s.starts_with("<|im_start|>system\nBe brief.<|im_end|>\n"));
        assert!(s.ends_with("<|im_start|>assistant\n"));
        assert_eq!(s.matches("<|im_start|>").count(), 3);

        let no_sys = apply_chat_template(None, "Hi", None);
        assert!(no_sys.starts_with("<|im_start|>user\n"));
    }
}

#[cfg(test)]
mod slow_link_tests {
    use super::slow_links;

    #[test]
    fn a_much_slower_link_is_slow_even_when_the_best_is_under_the_threshold() {
        assert_eq!(slow_links(&[Some(6.5), Some(0.8)]), vec![false, true]);
        assert_eq!(slow_links(&[Some(25.0), Some(1.6)]), vec![false, true]);
        assert_eq!(slow_links(&[Some(25.0), Some(24.0)]), vec![false, false]);
        assert_eq!(slow_links(&[Some(6.5), Some(6.0)]), vec![false, false]);
        assert_eq!(slow_links(&[Some(6.5), None]), vec![false, false]);
    }
}

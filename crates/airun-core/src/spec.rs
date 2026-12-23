//! Speculative decoding with the model's own MTP head (Qwen3.5/3.8 `nextn`).
//!
//! Each step drafts `k` tokens with the MTP block, then runs the main model
//! once over the newest token plus the drafts. Greedy decoding keeps the
//! longest prefix of drafts the main model agrees with, plus the main model's
//! own next token, so the output is exactly what plain greedy decoding writes:
//! the drafts only decide how many tokens one pass over the weights yields.
//!
//! Attention layers need no undo: cache rows past the accepted prefix are
//! overwritten before anything attends to them. A delta-net layer's state
//! absorbs every token it sees, so the verify pass runs those layers without
//! writing their state (`Runtime::defer`), stashing their inputs, and
//! [`Runtime::commit`] then pushes only the accepted tokens.
//!
//! The MTP head's KV row at position q holds the pair (h_{q-1}, x_q) -- the
//! main model's normed final hidden at q-1 and the token at q -- which is the
//! convention of llama.cpp's draft-mtp. Rows the drafting writes from the
//! head's own hiddens are rewritten from the verify pass's before anything
//! attends to them.

use super::*;

pub(super) struct Spec {
    /// Drafts per step.
    k: usize,
    /// The PLE convolution's input rows of the last verify (qwen4exp), on the
    /// PLE layer's GPU: the verify leaves the conv history alone and the
    /// commit advances it over the accepted rows from here.
    pub(super) ple_stash: Option<DeviceBuffer<f32>>,
    /// The MTP head's KV cache, on the output device.
    kv: LayerState,
    /// Hidden rows the next MTP call reads, one per token.
    h: DeviceBuffer<f32>,
    /// Embedding rows, normed in place.
    e: DeviceBuffer<f32>,
    /// `[enorm(e) | hnorm(h)]` rows: eh_proj's input.
    cat: DeviceBuffer<f32>,
    /// The main model's hidden at the last position in the caches: the h of
    /// the first row the next prefill gives the head.
    pub(super) pending: DeviceBuffer<f32>,
    /// k + 1 rows of logits from a verify.
    logits: DeviceBuffer<f32>,
    picks: DeviceBuffer<i32>,
    picks_host: airun_cuda::PinnedBuffer<i32>,
    scratch: DeviceBuffer<i32>,
    /// A verify's best logits per row for sparse sampling
    /// ([`Runtime::verify_candidates`]): values then indices, its scratch,
    /// and the host copy. None when the vocabulary is too wide for the kernel.
    topk: Option<(DeviceBuffer<f32>, DeviceBuffer<f32>, airun_cuda::PinnedBuffer<f32>)>,
    /// The head's cache and `pending` describe exactly the first `n_past`
    /// positions, less the last `lag`. Anything that advances the caches
    /// without the head clears it, plain batched steps aside
    /// ([`Runtime::heads_lag`]).
    pub(super) synced: bool,
    /// How many tokens the head has yet to see, and the hiddens their head
    /// rows pair with, [HEAD_LAG][head_width].
    pub(super) lag: usize,
    behind: DeviceBuffer<f32>,
    /// The verify of k + 1 tokens as CUDA graphs, in pieces per shard.
    pub(super) vsgraph: Option<ShardedVerifyGraph>,
    /// The one-row head step as a CUDA graph.
    mgraph: Option<VerifyGraph>,
    /// [`Runtime::advance_graphed`]'s graphs, by accepted count - 1.
    pub(super) agraphs: Vec<Option<AdvanceGraph>>,
    /// The verify and advance graphs of the draft lengths not in use, by
    /// length: vsgraph and agraphs hold those of `tuner.now`.
    pub(super) parked: Vec<(usize, Option<ShardedVerifyGraph>, Vec<Option<AdvanceGraph>>)>,
    /// Picks the drafts per step (see [`DraftTuner`]).
    tuner: DraftTuner,
    /// The delta-net commit of a model split across GPUs, one graph per
    /// device and accepted count - 1 ([`Runtime::commit_graphed`]).
    pub(super) cgraphs: Vec<Vec<Option<airun_cuda::Graph>>>,
    /// [`Runtime::commit_rows`]' graphs per device, keyed by what they bake
    /// in: the rows' token count, accepted counts and state addresses.
    pub(super) rows_cgraphs: Vec<Vec<(Vec<u64>, airun_cuda::Graph)>>,
    /// The draft's extra head rows ([`Runtime::draft_extend`]), when the
    /// draft vocabulary is a prefix of the head.
    extra: Option<DraftExtra>,
    /// Batched steps (verify_rows / accept_rows / draft_rows): each row's
    /// head hidden for the next draft, the draft logits and the picks
    /// ([step][row] for drafts, [row][token] for a verify).
    rows_hsel: DeviceBuffer<f32>,
    rows_osel: DeviceBuffer<f32>,
    rows_logits: DeviceBuffer<f32>,
    rows_picks: DeviceBuffer<i32>,
    rows_picks_host: airun_cuda::PinnedBuffer<i32>,
}

/// Output-head rows for tokens past the draft vocabulary's prefix that the
/// server has seen (prompts and replies), copied into one buffer the draft
/// scores after the prefix. Much of Qwen's vocabulary lies past the first 64k
/// rows; on chat replies the prefix alone drafted at 22% acceptance where the
/// whole head gave 34% (at four times the reads). The learned rows are saved
/// with the model's profiles (draft_save) and loaded at the next start; warm,
/// the same replies drafted at ~36% and ran 53 -> 69 tok/s.
struct DraftExtra {
    rows: DeviceBuffer<u8>,
    /// Token of each row, on the device and on the host; free rows repeat
    /// token 0's row and map to it.
    map: DeviceBuffer<i32>,
    tokens: Vec<i32>,
    /// Whether a token has a row, by id.
    has: Vec<bool>,
    /// The row the next new token takes (oldest first once full).
    next: usize,
    /// Rows changed since the last save.
    dirty: bool,
}

const DRAFT_MAGIC: &[u8; 8] = b"AIRUNDRF";

/// The tokens a saved draft profile holds, oldest first, when it was written
/// for a vocabulary of `vocab`.
fn draft_load(path: &std::path::Path, vocab: usize) -> Vec<u32> {
    let Ok(b) = std::fs::read(path) else { return Vec::new() };
    if b.len() < 16 || &b[..8] != DRAFT_MAGIC
        || u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize != vocab {
        return Vec::new();
    }
    b[16..].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// AIRUN_NO_EH_STREAMS=1: Qwen4's MTP head multiplies eh_proj by each
/// hyper-connection stream's input in turn instead of all of them at once.
fn eh_streams_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_EH_STREAMS").is_ok_and(|v| v.trim() != "0"))
}

/// How many extra rows the draft keeps (AIRUN_DRAFT_EXTRA; 0 turns them
/// off). 8192 rows of a 5120-wide Q5_K head are 29 MB, ~40 us a draft step.
const DEFAULT_DRAFT_EXTRA: usize = 8192;
fn draft_extra_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("AIRUN_DRAFT_EXTRA").ok()
        .and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_DRAFT_EXTRA))
}

/// The MTP head state of a slot that is not the active one (the active
/// slot's lives in [`Spec`]): its cache, the hidden its next row pairs with,
/// and whether both cover exactly what the slot holds.
pub(super) struct SlotHead {
    kv: LayerState,
    pending: DeviceBuffer<f32>,
    synced: bool,
    lag: usize,
    behind: DeviceBuffer<f32>,
}

/// How many plain batched steps a head may lag before it catches up
/// ([`Runtime::catch_up_heads`]).
const HEAD_LAG: usize = 8;

/// [`Runtime::commit_rows`] graphs kept per device (accepted-count patterns
/// times row orders; the oldest goes first).
const ROWS_COMMIT_GRAPHS: usize = 64;

/// What a batched verify ran, for [`Runtime::accept_rows`]: each row's slot
/// and tokens (the newest, then its drafts), all of `t` tokens.
pub(super) struct RowsSpec {
    rows: Vec<(usize, Vec<u32>)>,
    t: usize,
}

/// A batched verify's result: every row's greedy pick after each of its
/// tokens (`t` per row), and the logits behind them when asked for.
pub struct RowsVerify<'a> {
    pub picks: Vec<u32>,
    pub t: usize,
    pub logits: Option<&'a mut [f32]>,
    /// Asked for `sparse`: each token's best SPARSE_CANDIDATES logits, token
    /// after token, (token, logit) best first; a token's full row then comes
    /// from [`Runtime::rows_logits_row`].
    pub cands: Option<Vec<(u32, f32)>>,
}

impl Spec {
    /// Puts `incoming` (the newly active slot's head) in place and returns
    /// the one it replaces. A slot without a head of its own gets this one,
    /// out of sync.
    pub(super) fn swap_head(&mut self, incoming: Option<SlotHead>) -> Option<SlotHead> {
        let Some(h) = incoming else {
            self.synced = false;
            return None;
        };
        Some(SlotHead {
            kv: std::mem::replace(&mut self.kv, h.kv),
            pending: std::mem::replace(&mut self.pending, h.pending),
            synced: std::mem::replace(&mut self.synced, h.synced),
            lag: std::mem::replace(&mut self.lag, h.lag),
            behind: std::mem::replace(&mut self.behind, h.behind),
        })
    }

    /// Drops the graph that captured the head cache's address.
    pub(super) fn forget_head_graph(&mut self) {
        self.mgraph = None;
    }
}

/// Chooses how many tokens to draft per step, up to `--draft`, by what each
/// length measures on this machine and this text: tokens a step yields over
/// the step's wall time. The best length moves with both -- on the 27B over
/// two 5060 Ti, chat replies ran fastest at 4 drafts (61.5 tok/s against 59.7
/// at 5) and code at 5-6 (74.7 against 71.9 at 4), and a faster GPU or a
/// cheaper head moves it again. Each draft position's acceptance (given the
/// ones before it were taken) and each length's step time are running
/// averages; a length not measured yet, or not for STALE steps, is estimated
/// from its nearest measured neighbour, optimistically, which makes it worth
/// one try. AIRUN_DRAFT_FIXED=1 always drafts `--draft`.
pub(super) struct DraftTuner {
    max: usize,
    now: usize,
    /// Per draft position: decayed counts of times it was reached and taken.
    reached: Vec<f64>,
    taken: Vec<f64>,
    /// Per length (index k): step milliseconds, once measured, and the step
    /// count at the last measurement.
    ms: Vec<Option<f64>>,
    at: Vec<usize>,
    /// Steps seen, and steps since the length last changed (the first two at
    /// a new length capture its graphs).
    steps: usize,
    since: usize,
    fixed: bool,
}

impl DraftTuner {
    /// About the last 30 visits' acceptance counts of a position.
    const DECAY: f64 = 0.967;
    const IDLE_DECAY: f64 = 0.995;
    /// Steps between decisions (each length's first two capture graphs), and
    /// the gain a change must promise.
    const EVERY: usize = 16;
    const MARGIN: f64 = 1.03;
    /// What one more draft is assumed to add to a step before it is measured.
    const STEP_PER_DRAFT: f64 = 0.05;
    /// Steps after which a length's time counts as not measured: the
    /// context, the text and the experts' placement have moved since.
    const STALE: usize = 512;
    /// A step's time counts at most this many times the length's mean: a
    /// step that also rebalanced the experts in RAM, or met another
    /// request's prompt, says nothing about the length. Unheld, one such
    /// step left 2 drafts at 32 ms against 21 measured before it, and the
    /// tuner on 1 for the rest of the reply.
    const SPIKE: f64 = 1.5;

    fn new(max: usize) -> Self {
        let fixed = std::env::var("AIRUN_DRAFT_FIXED").is_ok_and(|v| v.trim() != "0");
        Self { max, now: max.min(crate::loader::DEFAULT_DRAFT).max(1).min(max.max(1)),
            reached: vec![0.0; max], taken: vec![0.0; max], ms: vec![None; max + 1], at: vec![0; max + 1], steps: 0,
            since: 0, fixed }
    }

    /// One step: `k` drafts verified, the first `accepted` taken, in `ms`.
    fn observe(&mut self, k: usize, accepted: usize, ms: f64) {
        // A position reached this step averages over its last ~30 visits;
        // one not reached keeps its rate and fades over ~400 steps, after
        // which it is estimated (and so tried) again.
        let reached = k.min(accepted + 1).min(self.max);
        for i in 0..self.max {
            let d = if i < reached { Self::DECAY } else { Self::IDLE_DECAY };
            self.reached[i] *= d;
            self.taken[i] *= d;
            if i < reached {
                self.reached[i] += 1.0;
                if i < accepted {
                    self.taken[i] += 1.0;
                }
            }
        }
        self.since += 1;
        self.steps += 1;
        // The first step at a new length captures its graphs; a shortened
        // step near the context's end says nothing about the length.
        if self.since > 2 && k == self.now && k <= self.max {
            self.ms[k] = Some(self.ms[k].map_or(ms, |m| 0.75 * m + 0.25 * ms.min(Self::SPIKE * m)));
            self.at[k] = self.steps;
        }
    }

    /// Tokens a step at `k` drafts is expected to yield.
    fn yield_at(&self, k: usize) -> f64 {
        let (mut e, mut p, mut last) = (1.0, 1.0, 0.5);
        for i in 0..k {
            // A position not reached lately is taken as often as the one
            // before it: optimistic, so the tuner tries one more draft when
            // that would pay, and measures it.
            let a = if self.reached[i] >= 4.0 { self.taken[i] / self.reached[i] } else { last };
            last = a;
            p *= a;
            e += p;
        }
        e
    }

    /// Milliseconds a step at `k` takes: measured within STALE steps, else
    /// estimated from the nearest length that is: a longer one costs
    /// STEP_PER_DRAFT more a draft, a shorter one its share of the verify's
    /// tokens. Both are optimistic, so the estimate earns a length one try,
    /// and measuring settles it. A draft's real cost ranges from a few
    /// percent of a step (dense layers, read once for all the rows) to near
    /// its share (a mixture of experts reads others for each row: Qwen4-35B-
    /// A3B with experts in RAM, 4 drafts 32.8 ms against 24 at 3), and with
    /// only the first estimate the tuner never tried 3 from 4.
    fn ms_at(&self, k: usize) -> Option<f64> {
        let fresh = |j: usize| self.ms[j].filter(|_| j == self.now || self.steps - self.at[j] <= Self::STALE);
        if let Some(m) = fresh(k) {
            return Some(m);
        }
        (1..=self.max).filter_map(|j| fresh(j).map(|m| (j, m)))
            .min_by_key(|&(j, _)| j.abs_diff(k))
            .map(|(j, m)| if k > j {
                m * (1.0 + Self::STEP_PER_DRAFT * (k - j) as f64)
            } else {
                m * (k + 1) as f64 / (j + 1) as f64
            })
    }

    /// The length for the next step: the current one or a neighbour.
    fn choose(&mut self) -> usize {
        if self.fixed || self.max <= 1 || self.since < Self::EVERY {
            return self.now;
        }
        let rate = |k: usize| self.ms_at(k).map(|m| self.yield_at(k) / m);
        let Some(here) = rate(self.now) else { return self.now };
        let mut best = (self.now, here * Self::MARGIN);
        for k in [self.now - 1, self.now + 1] {
            if (1..=self.max).contains(&k) {
                if let Some(r) = rate(k).filter(|&r| r > best.1) {
                    best = (k, r);
                }
            }
        }
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *TRACE.get_or_init(|| std::env::var("AIRUN_DRAFT_TRACE").is_ok()) {
            let r: Vec<String> = (1..=self.max).map(|k| format!("{k}:{:.1}/{}={}", self.yield_at(k),
                self.ms[k].map_or("-".into(), |m| format!("{m:.1}")),
                rate(k).map_or("-".into(), |r| format!("{:.1}", 1000.0 * r)))).collect();
            eprintln!("draft tuner now {} -> {}  {}", self.now, best.0, r.join(" "));
        }
        if best.0 != self.now {
            self.now = best.0;
            self.since = 0;
        }
        self.now
    }
}

/// A verify split across GPUs, captured per shard in the decode step's pieces
/// ([`Runtime::decode_pieces`]) and replayed on each device's stream; the
/// residual rows cross between GPUs outside the graphs (handoff), as in
/// [`DecodeGraph`]. Issued launch by launch, a split verify of the 27B took
/// 50.7 ms against 40.5 ms graphed on one GPU. As one graph per shard, the
/// GPU waited for the host to submit all of it: 3.4 ms of every verify for
/// the 31 layers (1928 nodes) of Qwen4-35B-A3B's first GPU on an i5-10400F.
pub(super) struct ShardedVerifyGraph {
    /// Per shard, its pieces in launch order; empty until captured.
    graphs: Vec<Vec<airun_cuda::Graph>>,
    tokens: airun_cuda::PinnedBuffer<i32>,
    positions: airun_cuda::PinnedBuffer<i32>,
}

/// How many tokens the draft head chooses among: the first rows of the output
/// head, which in a byte-level BPE are the earliest merges and so roughly the
/// most frequent tokens (FR-Spec, arXiv 2502.14856, ranks by corpus counts).
/// Every draft is still checked by the full-vocabulary verify, so this trades
/// acceptance for a cheaper head step, never the output. Default
/// DEFAULT_DRAFT_VOCAB: on Qwen's 248k vocabulary each draft read the whole
/// head; the first 64k rows keep most of the acceptance on code while the
/// drafts' head reads fall by ~4x, and DraftExtra adds the rows past them that
/// the server's own text uses.
/// AIRUN_DRAFT_VOCAB sets it; 0 or anything at least the vocabulary means all
/// of it.
const DEFAULT_DRAFT_VOCAB: usize = 65536;
fn draft_vocab(vocab: usize) -> usize {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let k = *K.get_or_init(|| std::env::var("AIRUN_DRAFT_VOCAB").ok()
        .and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_DRAFT_VOCAB));
    if k == 0 { vocab } else { k.min(vocab) }
}

/// Drafts per conversation in a batched step of 2, 3, 4... (see
/// Runtime::rows_draft); past the end, a plain batched step. Qwen3.8-27B
/// NVFP4 on 5070 Ti + 5060, --draft 3, tok/s summed (plain batching in
/// brackets): 2 rows 81.5 with 2 drafts, 78.5 with 3 [59]; 3 rows 98 with
/// 1, 81 with 2 [82]; 4 rows 117 with 1, 98 with 2 [106].
const ROWS_DRAFT: &[usize] = &[2, 1, 1];

/// [`ROWS_DRAFT`] for qwen4exp (PLE, hyper-connections). Qwen4-35B-A3B NVFP4
/// on 5070 Ti + 2x 5060 Ti, --draft 6, temperature 0.7, tok/s summed (plain
/// batching in brackets): 2 rows 153 [120], 3 rows 180 [157], 4 rows 199
/// [188]; [2, 1, 1] was no better. Before the batched commit was a graph its
/// launches cost more than the drafts saved.
const ROWS_DRAFT_PLE: &[usize] = &[1, 1, 1];

/// Whether batched steps draft exactly what [`Runtime::rows_draft`] says:
/// with AIRUN_ROWS_DRAFT or AIRUN_DRAFT_FIXED=1.
pub fn rows_draft_fixed() -> bool {
    static FIXED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FIXED.get_or_init(|| std::env::var_os("AIRUN_ROWS_DRAFT").is_some()
        || std::env::var("AIRUN_DRAFT_FIXED").is_ok_and(|v| v.trim() != "0"))
}

/// AIRUN_NO_VERIFY_SHARD_GRAPHS=1 issues a split verify launch by launch.
fn shard_graphs_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_VERIFY_SHARD_GRAPHS").is_ok_and(|v| v.trim() != "0"))
}

/// A captured advance (commit, head rows, k drafts) and its pinned inputs.
pub(super) struct AdvanceGraph {
    graph: Option<airun_cuda::Graph>,
    tokens: airun_cuda::PinnedBuffer<i32>,
    positions: airun_cuda::PinnedBuffer<i32>,
}

/// A captured pass and the pinned staging its replays read, as
/// [`DecodeGraph`] for decode: the one-row head step ([`Runtime::mtp_run_graphed`]).
pub(super) struct VerifyGraph {
    graph: Option<airun_cuda::Graph>,
    tokens: airun_cuda::PinnedBuffer<i32>,
    positions: airun_cuda::PinnedBuffer<i32>,
}

impl Runtime {
    /// Drafts per speculative step; 0 turns speculation off. Has an effect only
    /// when the model was loaded with its MTP head.
    pub fn set_draft(&mut self, k: usize) {
        self.draft = if self.model.mtp.is_some() { k } else { 0 };
    }

    /// Whether greedy generation speculates.
    pub fn speculates(&self) -> bool {
        self.draft > 0 && self.model.mtp.is_some()
    }

    pub fn draft(&self) -> usize {
        self.draft
    }

    /// Whether a speculative [`Runtime::generate`] of `prompt` keeps the
    /// prefix the caches already hold. It does only when the head's cache
    /// covers that prefix too; otherwise it prefills the whole prompt again
    /// (after another --parallel slot ran, say), and a long conversation is
    /// better continued without drafts.
    pub fn spec_keeps_prefix(&self, prompt: &[u32]) -> bool {
        let cached = self.reusable_prefix(prompt);
        if cached == 0 {
            return true;
        }
        if cached < self.history.len() {
            self.snapshot_has_head()
        } else {
            self.spec.as_ref().is_some_and(|s| s.synced && s.lag == 0)
        }
    }

    /// Allocates up front what requests would otherwise allocate on first
    /// use: the speculative verify's buffers and head caches, and the batched
    /// step's logits at their largest. The loader calls it, so a model loaded
    /// at the edge of VRAM fails (and falls back) while loading, not on a
    /// user's first message; and the VRAM in use stays flat across requests.
    pub fn reserve_buffers(&mut self) -> Result<()> {
        let rows = if self.speculates() {
            self.spec_init()?;
            self.ensure_heads()?;
            self.draft + 1
        } else {
            1
        };
        let n = self.slots.len();
        if n > 1 {
            let need = n * rows * self.model.config.vocab_size;
            if self.rows_logits.as_ref().is_none_or(|(_, h)| h.len() < need) {
                let st = self.states.last().expect("a runtime has at least one device");
                device::set_device(st.device)?;
                self.rows_logits = None;
                self.rows_logits = Some((DeviceBuffer::<f32>::new(st.device, need)?, airun_cuda::PinnedBuffer::new(need)?));
            }
        }
        Ok(())
    }

    fn spec_init(&mut self) -> Result<()> {
        let k = self.draft;
        if self.spec.as_ref().is_some_and(|s| s.k == k) {
            return Ok(());
        }
        let cfg = self.model.config.clone();
        let ssm = cfg.ssm.as_ref().ok_or_else(|| CoreError::Other(
            "speculative decoding needs the delta-net config of a hybrid model".into()))?;
        let rows = k + 1;
        if rows > self.max_batch {
            return Err(CoreError::Other(format!(
                "--draft {k} verifies {rows} tokens at once; raise --batch-size to at least {rows}")));
        }

        for st in &mut self.states {
            device::set_device(st.device)?;
            let dev = st.device;
            // The verify's queries split across the cache (split_verify).
            st.verify_partial = Some(DeviceBuffer::new(dev,
                rows * cfg.n_head * ops::attention_splits(self.ctx) * (cfg.head_dim + 2))?);
            // Room for a batched verify of every slot (verify_rows).
            let all = rows * self.slots.len().max(1);
            st.stash = st.layers.iter().map(|&l| -> Result<Option<DeltaStash>> {
                Ok(match cfg.layer_kind(l) {
                    LayerKind::LinearAttention => Some(DeltaStash {
                        raw: DeviceBuffer::new(dev, all * ssm.qkv_dim())?,
                        q: DeviceBuffer::new(dev, all * ssm.k_dim())?,
                        k: DeviceBuffer::new(dev, all * ssm.k_dim())?,
                        v: DeviceBuffer::new(dev, all * ssm.v_dim())?,
                        decay: DeviceBuffer::new(dev, all * ssm.n_v_heads)?,
                        beta: DeviceBuffer::new(dev, all * ssm.n_v_heads)?,
                    }),
                    LayerKind::Attention => None,
                })
            }).collect::<Result<Vec<_>>>()?;
        }

        let ple_stash = match (&cfg.ple, &cfg.hc) {
            (Some(pc), Some(h)) => match self.states.iter().find(|s| s.layers.contains(&pc.layer)) {
                Some(st) => {
                    device::set_device(st.device)?;
                    Some(DeviceBuffer::new(st.device, rows * self.slots.len().max(1) * h.count * cfg.n_embd)?)
                }
                None => None,
            },
            _ => None,
        };
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        let dev = st.device;
        let b = self.max_batch;
        let kv_bytes = cfg.n_head_kv * self.ctx * cfg.kv_type.row_bytes(cfg.head_dim);
        self.spec = Some(Spec {
            k,
            ple_stash,
            kv: LayerState::Kv {
                k: DeviceBuffer::zeroed(dev, kv_bytes, &st.stream)?,
                v: DeviceBuffer::zeroed(dev, kv_bytes, &st.stream)?,
                qsa: None,
            },
            h: DeviceBuffer::new(dev, b * cfg.head_width())?,
            e: DeviceBuffer::new(dev, b * cfg.n_embd)?,
            cat: DeviceBuffer::new(dev, b * 2 * cfg.n_embd)?,
            pending: DeviceBuffer::zeroed(dev, cfg.head_width(), &st.stream)?,
            logits: DeviceBuffer::new(dev, rows * cfg.vocab_size)?,
            picks: DeviceBuffer::new(dev, rows)?,
            picks_host: airun_cuda::PinnedBuffer::new(rows)?,
            scratch: DeviceBuffer::new(dev, ops::ARGMAX_SCRATCH)?,
            topk: match ops::topk_scratch(rows, cfg.vocab_size, crate::sample::SPARSE_CANDIDATES) {
                Some(f) => Some((DeviceBuffer::new(dev, 2 * rows * crate::sample::SPARSE_CANDIDATES)?,
                    DeviceBuffer::new(dev, f)?,
                    airun_cuda::PinnedBuffer::new(2 * rows * crate::sample::SPARSE_CANDIDATES)?)),
                None => None,
            },
            synced: false,
            lag: 0,
            behind: DeviceBuffer::new(dev, HEAD_LAG * cfg.head_width())?,
            vsgraph: None,
            mgraph: None,
            agraphs: Vec::new(),
            parked: Vec::new(),
            tuner: DraftTuner::new(k),
            cgraphs: Vec::new(),
            rows_cgraphs: Vec::new(),
            extra: None,
            rows_hsel: DeviceBuffer::new(dev, self.slots.len().max(1) * cfg.head_width())?,
            rows_osel: DeviceBuffer::new(dev, self.slots.len().max(1) * cfg.n_embd)?,
            rows_logits: DeviceBuffer::new(dev, self.slots.len().max(1) * draft_vocab(cfg.vocab_size))?,
            rows_picks: DeviceBuffer::new(dev, self.slots.len().max(1) * rows)?,
            rows_picks_host: airun_cuda::PinnedBuffer::new(self.slots.len().max(1) * rows)?,
        });
        for s in 0..self.slots.len() {
            self.slots[s].head = None;
        }
        self.ensure_heads()?;
        self.draft_extra_init()?;
        Ok(())
    }

    /// Allocates the draft's extra rows (see [`DraftExtra`]) when the draft
    /// vocabulary leaves part of a VRAM head out, every row a copy of token
    /// 0's. VRAM short of it leaves the draft on the prefix.
    fn draft_extra_init(&mut self) -> Result<()> {
        let vocab = self.model.config.vocab_size;
        let base = draft_vocab(vocab);
        let out_w = self.model.output_tensor();
        let st = self.states.last().expect("a runtime has at least one device");
        let n = draft_extra_rows().min(vocab - base);
        if n == 0 || out_w.ram.is_some() || out_w.data.is_empty() || out_w.device != st.device {
            return Ok(());
        }
        device::set_device(st.device)?;
        let rb = out_w.row_bytes;
        let (Ok(rows), Ok(map)) = (DeviceBuffer::<u8>::new(st.device, n * rb),
                                   DeviceBuffer::<i32>::zeroed(st.device, n, &st.stream)) else {
            return Ok(());
        };
        // Row 0 into the first slot, then doubling copies fill the rest.
        ops::copy_2d(rows.as_mut_ptr(), rb, out_w.ptr(), rb, rb, 1, &st.stream)?;
        let mut have = 1;
        while have < n {
            let c = have.min(n - have);
            ops::copy_2d(rows.offset_ptr(have * rb), c * rb, rows.as_ptr(), c * rb, c * rb, 1, &st.stream)?;
            have += c;
        }
        let sp = self.spec.as_mut().expect("set up by spec_init");
        sp.extra = Some(DraftExtra { rows, map, tokens: vec![0; n], has: vec![false; vocab], next: 0, dirty: false });
        if let Some(path) = self.model.draft_profile.clone() {
            let saved = draft_load(&path, vocab);
            self.draft_extend(&saved)?;
            if let Some(x) = self.spec.as_mut().and_then(|sp| sp.extra.as_mut()) {
                x.dirty = false;
            }
        }
        Ok(())
    }

    /// Writes the draft's extra rows' tokens, oldest first, when they changed
    /// (through a temporary file, so an interrupted save leaves the old one).
    /// A failure only costs the next start its warm rows.
    pub(super) fn draft_save(&mut self) {
        let vocab = self.model.config.vocab_size;
        let Some(path) = self.model.draft_profile.clone() else { return };
        let Some(x) = self.spec.as_mut().and_then(|sp| sp.extra.as_mut()) else { return };
        if !x.dirty {
            return;
        }
        let base = draft_vocab(vocab);
        let n = x.tokens.len();
        let mut out = Vec::with_capacity(16 + 4 * n);
        out.extend_from_slice(DRAFT_MAGIC);
        out.extend_from_slice(&(vocab as u32).to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        for i in 0..n {
            let t = x.tokens[(x.next + i) % n] as usize;
            if t >= base {
                out.extend_from_slice(&(t as u32).to_le_bytes());
            }
        }
        let tmp = path.with_extension("draft.tmp");
        let written = path.parent().map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|_| std::fs::write(&tmp, &out))
            .and_then(|_| std::fs::rename(&tmp, &path));
        if written.is_ok() {
            x.dirty = false;
        }
    }

    /// Gives every token of `toks` past the draft prefix a row in the
    /// draft's extra rows, replacing the oldest once they are full. Queued on
    /// the output device's stream, ahead of the next draft.
    pub(super) fn draft_extend(&mut self, toks: &[u32]) -> Result<()> {
        let vocab = self.model.config.vocab_size;
        let base = draft_vocab(vocab);
        let si = self.states.len() - 1;
        let Some(sp) = self.spec.as_mut() else { return Ok(()) };
        let Some(x) = sp.extra.as_mut() else { return Ok(()) };
        let out_w = if self.model.config.tied_embeddings && self.model.output.data.is_empty() {
            &self.model.token_embd
        } else {
            &self.model.output
        };
        let st = &self.states[si];
        let rb = out_w.row_bytes;
        let n = x.tokens.len();
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &t in toks {
            let t = t as usize;
            if t < base || t >= vocab || x.has[t] {
                continue;
            }
            if lo == usize::MAX {
                device::set_device(st.device)?;
            }
            let r = x.next;
            let old = x.tokens[r] as usize;
            if old >= base {
                x.has[old] = false;
            }
            x.tokens[r] = t as i32;
            x.has[t] = true;
            x.next = (r + 1) % n;
            x.dirty = true;
            // SAFETY of the offset: t < vocab rows of rb bytes.
            let src = unsafe { (out_w.ptr() as *const u8).add(t * rb) } as *const std::ffi::c_void;
            ops::copy_2d(x.rows.offset_ptr(r * rb), rb, src, rb, rb, 1, &st.stream)?;
            lo = lo.min(r);
            hi = hi.max(r + 1);
        }
        if lo < hi {
            x.map.copy_from_host_at(lo, &x.tokens[lo..hi], &st.stream)?;
        }
        Ok(())
    }

    /// A head cache for every slot that has none (the planner counted one
    /// per slot: Config::kv_bytes_per_layer).
    fn ensure_heads(&mut self) -> Result<()> {
        let cfg = &self.model.config;
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        let kv_bytes = cfg.n_head_kv * self.ctx * cfg.kv_type.row_bytes(cfg.head_dim);
        for s in 0..self.slots.len() {
            if s == self.active_slot || self.slots[s].head.is_some() {
                continue;
            }
            self.slots[s].head = Some(SlotHead {
                kv: LayerState::Kv {
                    k: DeviceBuffer::zeroed(st.device, kv_bytes, &st.stream)?,
                    v: DeviceBuffer::zeroed(st.device, kv_bytes, &st.stream)?,
                    qsa: None,
                },
                pending: DeviceBuffer::zeroed(st.device, cfg.head_width(), &st.stream)?,
                synced: false,
                lag: 0,
                behind: DeviceBuffer::new(st.device, HEAD_LAG * cfg.head_width())?,
            });
        }
        Ok(())
    }

    /// Slot `slot`'s head cache.
    pub(super) fn head_kv(&self, slot: usize) -> Result<&LayerState> {
        if slot == self.active_slot {
            return Ok(&self.sp().kv);
        }
        self.slots[slot].head.as_ref().map(|h| &h.kv).ok_or_else(|| CoreError::Other(
            "a batched draft reached a slot without a head cache; this is a bug, run with --draft 0".into()))
    }

    fn head_pending(&self, slot: usize) -> Option<&DeviceBuffer<f32>> {
        if slot == self.active_slot {
            self.spec.as_ref().map(|sp| &sp.pending)
        } else {
            self.slots[slot].head.as_ref().map(|h| &h.pending)
        }
    }

    /// Whether slot `slot`'s head covers exactly what the slot holds, so its
    /// drafts are worth verifying.
    pub fn head_synced(&self, slot: usize) -> bool {
        self.head_lag(slot) == Some(0)
    }

    /// Whether slot `slot`'s head can draft, once [`Self::catch_up_heads`]
    /// has run where it lags.
    pub fn head_follows(&self, slot: usize) -> bool {
        self.head_lag(slot).is_some()
    }

    /// How many of slot `slot`'s last tokens its head has yet to see
    /// ([`Self::catch_up_heads`]); None when it missed more than it can make up.
    pub(super) fn head_lag(&self, slot: usize) -> Option<usize> {
        let sp = self.spec.as_ref()?;
        let (synced, lag) = if slot == self.active_slot {
            (sp.synced, sp.lag)
        } else {
            self.slots.get(slot)?.head.as_ref().map(|h| (h.synced, h.lag))?
        };
        synced.then_some(lag)
    }

    fn set_head_lag(&mut self, slot: usize, to: Option<usize>) {
        let (synced, lag) = (to.is_some(), to.unwrap_or(0));
        if slot == self.active_slot {
            if let Some(sp) = self.spec.as_mut() {
                (sp.synced, sp.lag) = (synced, lag);
            }
        } else if let Some(h) = self.slots.get_mut(slot).and_then(|s| s.head.as_mut()) {
            (h.synced, h.lag) = (synced, lag);
        }
    }

    pub(super) fn set_head_synced(&mut self, slot: usize, synced: bool) {
        self.set_head_lag(slot, synced.then_some(0));
    }

    /// Before a plain batched step over `slots`: which of their heads can
    /// follow it, and how far behind each is. A head with no room left for
    /// another token catches up first.
    pub(super) fn heads_follow(&mut self, slots: &[usize]) -> Result<Vec<Option<usize>>> {
        if !self.speculates() {
            return Ok(vec![None; slots.len()]);
        }
        let full: Vec<usize> = slots.iter().copied().filter(|&s| self.head_lag(s) == Some(HEAD_LAG)).collect();
        self.catch_up_heads(&full)?;
        Ok(slots.iter().map(|&s| self.head_lag(s)).collect())
    }

    /// After that step, its hidden rows still on the output device: keeps for
    /// each head that can follow (`lags`, from [`Self::heads_follow`]) the
    /// hidden its new token pairs with, and makes the token's own pending.
    pub(super) fn heads_lag(&mut self, slots: &[usize], lags: &[Option<usize>]) -> Result<()> {
        let hw = self.model.config.head_width();
        let row = hw * std::mem::size_of::<f32>();
        for (b, (&slot, &lag)) in slots.iter().zip(lags).enumerate() {
            let Some(lag) = lag else { continue };
            let st = self.states.last().expect("a runtime has at least one device");
            device::set_device(st.device)?;
            let (pending, behind) = if slot == self.active_slot {
                (&self.sp().pending, &self.sp().behind)
            } else {
                let Some(h) = self.slots[slot].head.as_ref() else { continue };
                (&h.pending, &h.behind)
            };
            let (src, _) = self.hidden_rows(st);
            ops::copy_2d(behind.offset_ptr(lag * hw), row, pending.as_ptr(), row, row, 1, &st.stream)?;
            ops::copy_2d(pending.as_mut_ptr(), row, src.offset_ptr(b * hw), row, row, 1, &st.stream)?;
            self.set_head_lag(slot, Some(lag + 1));
        }
        Ok(())
    }

    /// Runs the heads of `slots` over the tokens plain batched steps left
    /// them behind by, so they draft again. Running each head beside every
    /// plain step would cost a head pass a step; up to [`HEAD_LAG`] tokens a
    /// slot go in one. Before, a plain batched step put a conversation's head
    /// out for good, so it never drafted again, batched or alone.
    pub fn catch_up_heads(&mut self, slots: &[usize]) -> Result<()> {
        for t in 1..=HEAD_LAG {
            let group: Vec<usize> = slots.iter().copied().filter(|&s| self.head_lag(s) == Some(t)).collect();
            for part in group.chunks((self.max_batch / t).max(1)) {
                self.spec_init()?;
                let hw = self.model.config.head_width();
                let row = hw * std::mem::size_of::<f32>();
                let (mut ids, mut pos) = (Vec::new(), Vec::new());
                for (b, &slot) in part.iter().enumerate() {
                    let past = if slot == self.active_slot { self.n_past } else { self.slots[slot].n_past };
                    let history = self.slot_history(slot);
                    ids.extend(history[history.len() - t..].iter().map(|&x| x as i32));
                    pos.extend((past - t..past).map(|p| p as i32));
                    let st = self.states.last().expect("a runtime has at least one device");
                    device::set_device(st.device)?;
                    let behind = if slot == self.active_slot { &self.sp().behind } else {
                        &self.slots[slot].head.as_ref().expect("head_lag found it").behind
                    };
                    ops::copy_2d(self.sp().h.offset_ptr(b * t * hw), row, behind.as_ptr(), row, row, t, &st.stream)?;
                }
                self.head_rows(part, t, &ids, &pos, &vec![t - 1; part.len()], 0)?;
                for &slot in part {
                    self.set_head_lag(slot, Some(0));
                }
            }
        }
        Ok(())
    }

    /// Drafts per conversation for a batched speculative step over `rows`
    /// of them; 0 means a plain batched step. A verify of rows x (1 + k)
    /// tokens costs more per token the more there are (an NVFP4 matmul of the
    /// 27B: 50 us for 4 tokens, 86 for 8, ~175 for 16), so k shrinks as rows
    /// grow. This is the most worth trying: the scheduler measures whether
    /// fewer hand out more (rows_tuner.rs), unless [`rows_draft_fixed`].
    /// AIRUN_ROWS_DRAFT="k2,k3,k4,..." sets it for 2, 3, 4... rows.
    pub fn rows_draft(&self, rows: usize) -> usize {
        if !self.speculates() || !self.batches_rows() || rows < 2 || rows > self.slots.len()
            || std::env::var("AIRUN_NO_ROWS_SPEC").is_ok() {
            return 0;
        }
        static TABLE: std::sync::OnceLock<Option<Vec<usize>>> = std::sync::OnceLock::new();
        let table = TABLE.get_or_init(|| std::env::var("AIRUN_ROWS_DRAFT").ok()
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()));
        let k = match table {
            Some(t) => t.get(rows - 2).or(t.last()).copied().unwrap_or(0),
            None if self.model.config.ple.is_some() => ROWS_DRAFT_PLE.get(rows - 2).copied().unwrap_or(0),
            None => ROWS_DRAFT.get(rows - 2).copied().unwrap_or(0),
        };
        let k = k.min(self.draft);
        if rows * (k + 1) > self.max_batch { 0 } else { k }
    }

    /// The prefill's head step for the chunk just run through the main model
    /// (`pos0` its first position): rows pairing each token with the hidden
    /// before it, as generate_spec does. Queued, not waited on.
    pub(super) fn head_prefill_chunk(&mut self, chunk: &[u32], pos0: usize) -> Result<()> {
        self.spec_init()?;
        self.stage_h(true, chunk.len() - 1)?;
        self.save_pending(chunk.len() - 1)?;
        let ids: Vec<i32> = chunk.iter().map(|&t| t as i32).collect();
        let pos: Vec<i32> = (0..chunk.len()).map(|i| (pos0 + i) as i32).collect();
        self.mtp_queue(&ids, &pos)
    }

    /// Zeroes the active slot's `pending` (a prefill from position 0).
    pub(super) fn head_reset(&mut self) -> Result<()> {
        self.spec_init()?;
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        self.sp().pending.fill_zero(&st.stream)?;
        Ok(())
    }

    /// One batched speculative verify: row b runs `rows[b].1` (the slot's
    /// newest token, then its drafts; every row the same length) through the
    /// main model at the slot's next positions, advancing nothing. Returns
    /// each token's greedy pick, plus the logits when `logits` (for sampled
    /// rows). Complete it with [`Self::accept_rows`] before anything else
    /// runs on these slots.
    pub fn verify_rows(&mut self, rows: &[(usize, Vec<u32>)], logits: bool, sparse: bool)
        -> Result<RowsVerify<'_>> {
        self.spec_init()?;
        self.ensure_heads()?;
        let n_rows = rows.len();
        let t = rows.first().map_or(0, |r| r.1.len());
        if t == 0 || rows.iter().any(|r| r.1.len() != t) || n_rows * t > self.max_batch {
            return Err(CoreError::Other("verify_rows needs rows of one length within the batch".into()));
        }
        let n = n_rows * t;
        self.kv_loan_guard(self.n_past + t)?;
        self.kick_cpu_experts(n);
        let mut seen = std::collections::HashSet::new();
        let (mut ids, mut positions, mut rope, mut past) = (Vec::with_capacity(n), Vec::with_capacity(n),
            vec![0i32; 3 * n], Vec::with_capacity(n_rows));
        for (b, (slot, toks)) in rows.iter().enumerate() {
            let slot = *slot;
            if slot >= self.slots.len() || !seen.insert(slot) {
                return Err(CoreError::Other(format!("verify_rows needs distinct, existing slots (row {b})")));
            }
            let (p, shift) = if slot == self.active_slot { (self.n_past, self.rope_shift) }
                else { (self.slots[slot].n_past, self.slots[slot].rope_shift) };
            if p + t > self.ctx {
                return Err(CoreError::Other(format!(
                    "slot {slot} has no room for {t} tokens in its {} context; this is a bug", self.ctx)));
            }
            past.push(p);
            for (i, &tok) in toks.iter().enumerate() {
                ids.push(tok as i32);
                positions.push((p + i) as i32);
                for a in 0..3 {
                    rope[a * n + b * t + i] = (p + i) as i32 - shift;
                }
            }
        }
        for st in &self.states {
            device::set_device(st.device)?;
            st.mpos.copy_from_host_at(0, &rope, &st.stream)?;
        }
        let slot_rows: Vec<(usize, u32)> = rows.iter().map(|(s, v)| (*s, v[0])).collect();
        self.fill_rows_tab(&slot_rows)?;
        self.mixed = Some(rows.iter().map(|r| r.0).collect());
        self.mixed_t = t;
        self.mixed_past = past;
        self.image_rows = Some(n);
        self.defer = true;
        self.skip_logits = true;
        let graphed = !graphs_disabled() && !mixed_graphs_disabled() && !self.mixed_graph_off
            && !self.states.iter().any(|s| s.moe.as_ref().is_some_and(|m| m.upload.is_some()));
        let queued = if graphed {
            let mut launched = false;
            match self.queue_rows_graphed(&ids, &positions, &mut launched) {
                Err(e) if !launched => {
                    eprintln!("note: batched verify runs without CUDA graphs: {e}");
                    self.mixed_graph_off = true;
                    self.queue_forward(&ids, &positions)
                }
                r => r,
            }
        } else {
            self.queue_forward(&ids, &positions)
        };
        self.mixed = None;
        self.mixed_t = 1;
        self.image_rows = None;
        self.defer = false;
        self.skip_logits = false;
        queued?;

        // Every token's logits and pick on the output device, and its hidden
        // kept for the head.
        let cfg = &self.model.config;
        let vocab = cfg.vocab_size;
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        let (src, hw) = self.hidden_rows(st);
        let hrow = hw * std::mem::size_of::<f32>();
        ops::copy_2d(self.sp().h.as_mut_ptr(), hrow, src.as_ptr(), hrow, hrow, n, &st.stream)?;
        let out_w = self.model.output_tensor();
        let need = n * vocab;
        if self.rows_logits.as_ref().is_none_or(|(_, h)| h.len() < need) {
            self.rows_logits = None;
            self.rows_logits = Some((DeviceBuffer::<f32>::new(st.device, need)?, airun_cuda::PinnedBuffer::new(need)?));
        }
        let sp = self.spec.as_mut().expect("set up by spec_init");
        let (dev, host) = self.rows_logits.as_mut().expect("allocated above");
        // One product for all the rows, as decode_rows (global scale
        // included): the f32 kernel reads the whole head once a token.
        matvec(out_w, &st.xb, dev, n, &st.q8act, &st.stream)?;
        for i in 0..n {
            ops::argmax(dev.offset_ptr(i * vocab), vocab, sp.rows_picks.offset_ptr(i), sp.scratch.as_mut_ptr(),
                std::ptr::null_mut(), &st.stream)?;
        }
        sp.rows_picks.copy_to_host(&mut sp.rows_picks_host.as_mut_slice()[..n], &st.stream)?;
        // Sampled rows from their best candidates (the whole rows were 1 MB a
        // token on a 248k vocabulary, over the output GPU's link).
        let k = crate::sample::SPARSE_CANDIDATES;
        let mut cands = None;
        if logits && sparse && !sparse_off() {
            if let Some(f) = ops::topk_scratch(n, vocab, k) {
                if self.rows_topk.as_ref().is_none_or(|(o, s, _)| o.len() < 2 * n * k || s.len() < f) {
                    self.rows_topk = None;
                    self.rows_topk = Some((DeviceBuffer::new(st.device, 2 * n * k)?, DeviceBuffer::new(st.device, f)?,
                        airun_cuda::PinnedBuffer::new(2 * n * k)?));
                }
                let (out, scratch, h) = self.rows_topk.as_mut().expect("allocated above");
                ops::topk_rows(dev.as_ptr(), n, vocab, k, out.as_mut_ptr(), scratch.as_mut_ptr(), &st.stream)?;
                out.copy_to_host(&mut h.as_mut_slice()[..2 * n * k], &st.stream)?;
                cands = Some(());
            }
        }
        if logits && cands.is_none() {
            dev.copy_to_host(&mut host.as_mut_slice()[..need], &st.stream)?;
        }
        st.stream.synchronize()?;
        let picks = sp.rows_picks_host.as_slice()[..n].iter().map(|&p| p as u32).collect();
        self.rows_spec = Some(RowsSpec { rows: rows.to_vec(), t });
        self.rows_last = n;
        let cands = cands.map(|_| {
            let h = self.rows_topk.as_ref().expect("filled above").2.as_slice();
            (0..n * k).map(|i| (h[n * k + i].to_bits(), h[i])).collect()
        });
        let logits = if logits && cands.is_none() {
            Some(&mut self.rows_logits.as_mut().expect("allocated above").1.as_mut_slice()[..need])
        } else {
            None
        };
        Ok(RowsVerify { picks, t, logits, cands })
    }

    /// Completes the last [`Self::verify_rows`]: `accept[b] = (m, next)` --
    /// row b's first m tokens go into its slot's caches (the newest and the
    /// m - 1 drafts accepted), and `next`, the token after them, starts its
    /// next step. Feeds every row's head and returns its next drafts.
    pub fn accept_rows(&mut self, accept: &[(usize, u32)], k: usize) -> Result<Vec<Vec<u32>>> {
        let RowsSpec { rows, t } = self.rows_spec.take().ok_or_else(|| CoreError::Other(
            "accept_rows without a verify_rows before it; this is a bug".into()))?;
        if accept.len() != rows.len() || accept.iter().any(|&(m, _)| m == 0 || m > t) {
            return Err(CoreError::Other("accept_rows needs 1..=t tokens for every verified row".into()));
        }
        self.commit_rows(&rows, t, accept)?;
        self.rebalance_experts()?;
        let mut bases = Vec::with_capacity(rows.len());
        for ((slot, toks), &(m, _)) in rows.iter().zip(accept) {
            let slot = *slot;
            let p = if slot == self.active_slot {
                let p = self.n_past;
                self.n_past += m;
                self.history.extend_from_slice(&toks[..m]);
                p
            } else {
                let s = &mut self.slots[slot];
                let p = s.n_past;
                s.n_past += m;
                s.history.extend_from_slice(&toks[..m]);
                p
            };
            bases.push(p);
        }
        // The head's rows p+1 .. p+t pair the verify's hiddens (already in
        // spec.h) with the tokens after them: the accepted drafts and next,
        // then filler rows past the end, rewritten before anything attends to
        // them. Its pick after row m - 1 is the first draft.
        let n = rows.len() * t;
        let (mut ids, mut pos, mut sel) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::new());
        for (b, ((_, toks), &(m, next))) in rows.iter().zip(accept).enumerate() {
            for i in 0..t {
                ids.push(if i + 1 < m { toks[i + 1] } else { next } as i32);
                pos.push((bases[b] + 1 + i).min(self.ctx - 1) as i32);
            }
            sel.push(m - 1);
        }
        {
            let st = self.states.last().expect("a runtime has at least one device");
            device::set_device(st.device)?;
            let hw = self.model.config.head_width();
            let row = hw * std::mem::size_of::<f32>();
            for (b, ((slot, _), &(m, _))) in rows.iter().zip(accept).enumerate() {
                if let Some(pend) = self.head_pending(*slot) {
                    ops::copy_2d(pend.as_mut_ptr(), row, self.sp().h.offset_ptr((b * t + m - 1) * hw), row, row, 1,
                        &st.stream)?;
                }
            }
        }
        let slots: Vec<usize> = rows.iter().map(|r| r.0).collect();
        let first: Vec<usize> = (0..rows.len()).map(|b| bases[b] + accept[b].0).collect();
        self.head_rows(&slots, t, &ids, &pos, &sel, 0)?;
        self.chain_rows(&slots, &first, k)
    }

    /// First drafts for slots that have none: row b's head row at the
    /// slot's next position pairs its `pending` hidden with `rows[b].1`.
    pub fn draft_rows(&mut self, rows: &[(usize, u32)], k: usize) -> Result<Vec<Vec<u32>>> {
        self.spec_init()?;
        self.ensure_heads()?;
        let d = self.model.config.head_width();
        let mut pos = Vec::with_capacity(rows.len());
        {
            let st = self.states.last().expect("a runtime has at least one device");
            device::set_device(st.device)?;
            let row = d * std::mem::size_of::<f32>();
            for (b, &(slot, _)) in rows.iter().enumerate() {
                let pend = self.head_pending(slot).ok_or_else(|| CoreError::Other(
                    "a batched draft reached a slot without a head cache; this is a bug".into()))?;
                ops::copy_2d(self.sp().h.offset_ptr(b * d), row, pend.as_ptr(), row, row, 1, &st.stream)?;
                pos.push(if slot == self.active_slot { self.n_past } else { self.slots[slot].n_past });
            }
        }
        let slots: Vec<usize> = rows.iter().map(|r| r.0).collect();
        let ids: Vec<i32> = rows.iter().map(|r| r.1 as i32).collect();
        let p32: Vec<i32> = pos.iter().map(|&p| p as i32).collect();
        self.head_rows(&slots, 1, &ids, &p32, &vec![0; rows.len()], 0)?;
        self.chain_rows(&slots, &pos, k)
    }

    /// The remaining k - 1 drafts after [`Self::head_rows`] left each row's
    /// first in picks[0..rows] and its hidden in rows_hsel: one head row per
    /// slot at a time, at `first[b] + i`. Returns every row's k drafts.
    fn chain_rows(&mut self, slots: &[usize], first: &[usize], k: usize) -> Result<Vec<Vec<u32>>> {
        let k = k.clamp(1, self.draft.max(1));
        let r = slots.len();
        let d = self.model.config.head_width();
        for i in 1..k {
            {
                let st = self.states.last().expect("a runtime has at least one device");
                let sp = self.sp();
                let row = d * std::mem::size_of::<f32>();
                ops::copy_2d(sp.h.as_mut_ptr(), row, sp.rows_hsel.as_ptr(), row, row, r, &st.stream)?;
                ops::copy_2d(st.tokens.as_mut_ptr(), 4, sp.rows_picks.offset_ptr((i - 1) * r), 4, 4, r, &st.stream)?;
            }
            let pos: Vec<i32> = first.iter().map(|&p| (p + i).min(self.ctx - 1) as i32).collect();
            self.head_rows(slots, 1, &[], &pos, &vec![0; r], i)?;
        }
        let st = self.states.last().expect("a runtime has at least one device");
        let sp = self.spec.as_mut().expect("set up by spec_init");
        sp.rows_picks.copy_to_host(&mut sp.rows_picks_host.as_mut_slice()[..k * r], &st.stream)?;
        st.stream.synchronize()?;
        let h = sp.rows_picks_host.as_slice();
        Ok((0..r).map(|b| (0..k).map(|i| h[i * r + b] as u32).collect()).collect())
    }

    /// The head over `t` tokens for each of `slots` (row b: tokens
    /// `ids[b*t..]` at `pos[b*t..]`; empty `ids` keeps the tokens already on
    /// the device), reading spec.h, against each slot's own head cache. Row
    /// b's output at token `sel[b]` lands in rows_hsel[b] and its draft pick
    /// in picks[step * rows + b].
    fn head_rows(&mut self, slots: &[usize], t: usize, ids: &[i32], pos: &[i32], sel: &[usize], step: usize)
        -> Result<()> {
        let r = slots.len();
        let n = r * t;
        let mut rope = vec![0i32; 3 * n];
        for (b, &slot) in slots.iter().enumerate() {
            let shift = if slot == self.active_slot { self.rope_shift } else { self.slots[slot].rope_shift };
            for i in 0..t {
                for a in 0..3 {
                    rope[a * n + b * t + i] = pos[b * t + i] - shift;
                }
            }
        }
        {
            let st = self.states.last().expect("a runtime has at least one device");
            device::set_device(st.device)?;
            if !ids.is_empty() {
                st.tokens.copy_from_host_at(0, ids, &st.stream)?;
            }
            st.positions.copy_from_host_at(0, pos, &st.stream)?;
            st.mpos.copy_from_host_at(0, &rope, &st.stream)?;
        }
        self.mixed = Some(slots.to_vec());
        self.mixed_t = t;
        self.mixed_past = (0..r).map(|b| pos[b * t] as usize).collect();
        self.mixed_head = true;
        self.image_rows = Some(n);
        let ran = self.head_rows_body(n, sel, t, step);
        self.mixed = None;
        self.mixed_t = 1;
        self.mixed_head = false;
        self.image_rows = None;
        ran
    }

    fn head_rows_body(&self, n: usize, sel: &[usize], t: usize, step: usize) -> Result<()> {
        let cfg = &self.model.config;
        let mtp = self.model.mtp.as_ref().ok_or_else(|| CoreError::Other(
            "speculative decoding without an MTP head; this is a bug".into()))?;
        let sp = self.sp();
        let si = self.states.len() - 1;
        let st = &self.states[si];
        let stream = &st.stream;
        let d = cfg.n_embd;
        let embd = &self.model.token_embd;
        ops::embed(embd.kernel_type(), sp.e.as_mut_ptr(), self.model.embedding_ptr(st.device)?,
            st.tokens.as_ptr(), n, d, embd.row_bytes, embd.rows, stream)?;
        ops::rmsnorm(sp.e.as_mut_ptr(), sp.e.as_ptr(), mtp.enorm.as_ptr(), d, n, cfg.rms_eps, stream)?;
        let row = d * std::mem::size_of::<f32>();
        if cfg.hc.is_some() {
            // Qwen4's head block, its attention against each row's slot head
            // cache (self.mixed_head); the output rows in xb, the streams the
            // next draft reads in x.
            self.mtp_hc_block(si, n)?;
        } else {
            ops::rmsnorm(st.xb2.as_mut_ptr(), sp.h.as_ptr(), mtp.hnorm.as_ptr(), d, n, cfg.rms_eps, stream)?;
            ops::copy_2d(sp.cat.as_mut_ptr(), 2 * row, sp.e.as_ptr(), row, row, n, stream)?;
            ops::copy_2d(sp.cat.offset_ptr(d), 2 * row, st.xb2.as_ptr(), row, row, n, stream)?;
            matvec(&mtp.eh_proj, &sp.cat, &st.x, n, &st.q8act, stream)?;
            self.run_block(si, &mtp.layer, &sp.kv, None, cfg.n_run_layers(), n, cfg, true, None)?;
            ops::rmsnorm(st.xb.as_mut_ptr(), st.x.as_ptr(), mtp.head_norm.as_ptr(), d, n, cfg.rms_eps, stream)?;
        }
        // Row b's selected output: its hidden for the next draft (rows_hsel,
        // head_width wide) and the row the head scores (rows_osel).
        let r = sel.len();
        let (hsrc, hw) = self.hidden_rows(st);
        let hrow = hw * std::mem::size_of::<f32>();
        for (b, &i) in sel.iter().enumerate() {
            ops::copy_2d(sp.rows_hsel.offset_ptr(b * hw), hrow, hsrc.offset_ptr((b * t + i) * hw), hrow, hrow, 1,
                stream)?;
            ops::copy_2d(sp.rows_osel.offset_ptr(b * d), row, st.xb.offset_ptr((b * t + i) * d), row, row, 1, stream)?;
        }
        let out_w = self.model.output_tensor();
        let vocab = draft_vocab(cfg.vocab_size);
        // Several rows on the integer kernels, which read the head once for
        // all of them (the f32 one reads it once a row). In passes of 8, the
        // most the few-token kernels take. Not matvec(): the draft scores only
        // the head's first rows. Their global scale stays out: it does not
        // move the argmax.
        const AT_ONCE: usize = 8;
        let int8 = r > 1 && takes_q8(out_w, r.min(AT_ONCE));
        if int8 {
            let q8 = &st.q8act;
            q8.valid.set(false);
            q8.fp4_valid.set(false);
            q8.host_valid.set(false);
            ops::quantize_act(sp.rows_osel.as_ptr(), q8.buf.as_mut_ptr(), r * d, stream)?;
        }
        for r0 in (0..r).step_by(AT_ONCE) {
            let m = AT_ONCE.min(r - r0);
            let out = sp.rows_logits.offset_ptr(r0 * vocab);
            if int8 {
                // block_q8a: 36 bytes per 32 activations.
                ops::matvec_q8(out_w.kernel_type(), out_w.ptr(), st.q8act.buf.offset_ptr(r0 * d / 32 * 36), out, d,
                    vocab, m, out_w.row_bytes, stream)?;
            } else {
                ops::matvec(out_w.kernel_type(), out_w.ptr(), sp.rows_osel.offset_ptr(r0 * d), out, d, vocab, m,
                    out_w.row_bytes, stream)?;
            }
        }
        for b in 0..r {
            ops::argmax(sp.rows_logits.offset_ptr(b * vocab), vocab, sp.rows_picks.offset_ptr(step * r + b),
                sp.scratch.as_mut_ptr(), std::ptr::null_mut(), stream)?;
        }
        Ok(())
    }

    /// Pushes row b's first `accept[b].0` verified tokens into its slot's
    /// delta-net states (the batched [`Self::commit`]), as one graph per
    /// device. Issued launch by launch, its copy, convolution and recurrence
    /// per linear layer and row were ~360 launches a step at 4 rows on
    /// Qwen4-35B-A3B: ~4.3 ms of host time, more than the drafts saved.
    fn commit_rows(&mut self, rows: &[(usize, Vec<u32>)], t: usize, accept: &[(usize, u32)]) -> Result<()> {
        if graphs_disabled() || mixed_graphs_disabled() {
            for si in 0..self.states.len() {
                self.commit_rows_device(si, rows, t, accept)?;
            }
            return Ok(());
        }
        let n = self.states.len();
        {
            let sp = self.spec.as_mut().expect("set up by spec_init");
            if sp.rows_cgraphs.len() < n {
                sp.rows_cgraphs.resize_with(n, Vec::new);
            }
        }
        for si in 0..n {
            let key = self.commit_rows_key(si, rows, t, accept)?;
            device::set_device(self.states[si].device)?;
            let found = self.sp().rows_cgraphs[si].iter().position(|(k, _)| *k == key);
            let g = match found {
                Some(i) => self.spec.as_mut().expect("set up by spec_init").rows_cgraphs[si].remove(i).1,
                None => {
                    // SAFETY of the capture: it reads the stash and writes the
                    // states at the addresses in `key`; a graph is replayed
                    // only for the same addresses.
                    let stream = &self.states[si].stream;
                    airun_cuda::Graph::begin_capture(stream)?;
                    let queued = self.commit_rows_device(si, rows, t, accept);
                    let ended = airun_cuda::Graph::end_capture(stream);
                    queued?;
                    ended?
                }
            };
            let launched = g.launch(&self.states[si].stream);
            let list = &mut self.spec.as_mut().expect("set up by spec_init").rows_cgraphs[si];
            if list.len() >= ROWS_COMMIT_GRAPHS {
                list.remove(0);
            }
            list.push((key, g));
            launched?;
        }
        Ok(())
    }

    /// What a [`Self::commit_rows`] graph of shard `si` depends on: the
    /// rows' token count, each row's accepted count and the addresses of the
    /// states it writes (a slot's buffers move when slots swap).
    fn commit_rows_key(&self, si: usize, rows: &[(usize, Vec<u32>)], t: usize, accept: &[(usize, u32)])
        -> Result<Vec<u64>> {
        let cfg = &self.model.config;
        let st = &self.states[si];
        let mut key = vec![t as u64];
        key.extend(accept.iter().map(|&(m, _)| m as u64));
        if let Some(pc) = &cfg.ple {
            if cfg.hc.is_some() && st.layers.contains(&pc.layer) {
                let ps = st.hc.as_ref().and_then(|h| h.ple.as_ref())
                    .ok_or_else(|| CoreError::Other("the PLE layer's GPU has no PLE scratch".into()))?;
                for (slot, _) in rows {
                    key.push(if *slot == self.active_slot { ps.hist.as_ptr() as u64 } else {
                        self.slots[*slot].ple_hist.as_ref().ok_or_else(|| CoreError::Other(
                            format!("slot {slot} has no PLE history")))?.as_ptr() as u64
                    });
                }
            }
        }
        if let Some(stash) = self.sp().ple_stash.as_ref() {
            key.push(stash.as_ptr() as u64);
        }
        for (local, sh) in st.stash.iter().enumerate() {
            let Some(sh) = sh else { continue };
            if !matches!(self.model.layers[st.layers[local]].block, Block::Linear(_)) {
                continue;
            }
            key.push(sh.raw.as_ptr() as u64);
            for (slot, _) in rows {
                if let LayerState::Delta { state, conv } = self.slot_state(*slot, si, local) {
                    key.push(state.as_ptr() as u64);
                    key.push(conv.as_ptr() as u64);
                }
            }
        }
        Ok(key)
    }

    /// [`Self::commit_rows`] on shard `si` alone, on its stream.
    fn commit_rows_device(&self, si: usize, rows: &[(usize, Vec<u32>)], t: usize, accept: &[(usize, u32)])
        -> Result<()> {
        let cfg = &self.model.config;
        let ssm = cfg.ssm.as_ref().expect("speculation runs on hybrids");
        let (qd, kd, vd, nv) = (ssm.qkv_dim(), ssm.k_dim(), ssm.v_dim(), ssm.n_v_heads);
        {
            let st = &self.states[si];
            device::set_device(st.device)?;
            // Each slot's PLE convolution history, over its accepted rows only
            // (the verify left them as they were; see run_ple).
            if let (Some(pc), Some(hcfg)) = (&cfg.ple, &cfg.hc) {
                if st.layers.contains(&pc.layer) {
                    let ps = st.hc.as_ref().and_then(|h| h.ple.as_ref())
                        .ok_or_else(|| CoreError::Other("the PLE layer's GPU has no PLE scratch".into()))?;
                    let stash = self.sp().ple_stash.as_ref().ok_or_else(|| CoreError::Other(
                        "a speculative commit without the PLE stash; this is a bug".into()))?;
                    let ch = hcfg.count * cfg.n_embd;
                    for (b, ((slot, _), &(m, _))) in rows.iter().zip(accept).enumerate() {
                        let hist = if *slot == self.active_slot { ps.hist.as_mut_ptr() } else {
                            self.slots[*slot].ple_hist.as_ref().ok_or_else(|| CoreError::Other(
                                format!("slot {slot} has no PLE history")))?.as_mut_ptr()
                        };
                        hc::ple_hist_advance(stash.offset_ptr(b * t * ch), hist, ps.hist_scratch.as_mut_ptr(), m, ch,
                            pc.conv_kernel, pc.ngram, &st.stream)?;
                    }
                }
            }
            for (local, sh) in st.stash.iter().enumerate() {
                let Some(sh) = sh else { continue };
                if !matches!(self.model.layers[st.layers[local]].block, Block::Linear(_)) {
                    continue;
                }
                for (b, ((slot, _), &(m, _))) in rows.iter().zip(accept).enumerate() {
                    let LayerState::Delta { state, conv } = self.slot_state(*slot, si, local) else { continue };
                    let r = b * t;
                    // The verify convolved these rows; only the history
                    // advances, over the accepted ones (as in commit_device).
                    hybrid::conv_state_push(sh.raw.offset_ptr(r * qd), conv.as_mut_ptr(), m, qd, ssm.conv_kernel,
                        &st.stream)?;
                    hybrid::delta_rule_ex(state.as_mut_ptr(), sh.q.offset_ptr(r * kd), sh.k.offset_ptr(r * kd),
                        sh.v.offset_ptr(r * vd), sh.decay.offset_ptr(r * nv), sh.beta.offset_ptr(r * nv),
                        st.attn.as_mut_ptr(), m, ssm.n_k_heads, nv, ssm.head_k_dim(), ssm.head_v_dim(), true,
                        &st.stream)?;
                }
            }
        }
        Ok(())
    }

    fn sp(&self) -> &Spec {
        self.spec.as_ref().expect("speculation was set up by spec_init")
    }

    /// Fills the head's hidden rows: `pending` first when `from_pending`, then
    /// rows `0..count` of xb on the output device (the last pass's hiddens).
    fn stage_h(&self, from_pending: bool, count: usize) -> Result<()> {
        let st = self.states.last().expect("a runtime has at least one device");
        let sp = self.sp();
        let (src, d) = self.hidden_rows(st);
        let row = d * std::mem::size_of::<f32>();
        device::set_device(st.device)?;
        let at = from_pending as usize;
        if from_pending {
            ops::copy_2d(sp.h.as_mut_ptr(), row, sp.pending.as_ptr(), row, row, 1, &st.stream)?;
        }
        ops::copy_2d(sp.h.offset_ptr(at * d), row, src.as_ptr(), row, row, count, &st.stream)?;
        Ok(())
    }

    /// Where the hidden rows the head reads next sit after a pass of the main
    /// model or of the head, and their width: xb (the normed output) on most
    /// models; on a hyper-connection model the streams in x, before the final
    /// mix (vLLM's qwen4_exp MTP reads the residual).
    fn hidden_rows<'s>(&self, st: &'s DeviceState) -> (&'s DeviceBuffer<f32>, usize) {
        let cfg = &self.model.config;
        if cfg.hc.is_some() { (&st.x, cfg.head_width()) } else { (&st.xb, cfg.n_embd) }
    }

    /// `pending` = row `i` of xb on the output device.
    fn save_pending(&self, i: usize) -> Result<()> {
        let st = self.states.last().expect("a runtime has at least one device");
        let (src, d) = self.hidden_rows(st);
        let row = d * std::mem::size_of::<f32>();
        device::set_device(st.device)?;
        ops::copy_2d(self.sp().pending.as_mut_ptr(), row, src.offset_ptr(i * d), row, row, 1, &st.stream)?;
        Ok(())
    }

    /// The MTP head over `tokens` at positions from `pos0`, reading the hidden
    /// rows already in `spec.h`. Leaves the head's normed output rows in xb of
    /// the output device and returns the greedy pick after the last row.
    fn mtp_run(&mut self, tokens: &[u32], pos0: usize) -> Result<u32> {
        if tokens.len() == 1 && !graphs_disabled() && !self.uploads_experts() {
            return self.mtp_run_graphed(tokens[0], pos0);
        }
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let pos: Vec<i32> = (0..tokens.len()).map(|i| (pos0 + i) as i32).collect();
        self.mtp_queue(&ids, &pos)?;
        let st = self.states.last().expect("a runtime has at least one device");
        st.stream.synchronize()?;
        Ok(self.sp().picks_host.as_slice()[0] as u32)
    }

    /// A one-row head step (each draft after the first) as a captured graph:
    /// ~80 small launches and a readback, which issued one by one were a third
    /// of the step. The head lives on the output device, so this is captured
    /// on its stream even when the model is split across GPUs.
    fn mtp_run_graphed(&mut self, token: u32, pos: usize) -> Result<u32> {
        let si = self.states.len() - 1;
        let mut mg = match self.spec.as_mut().expect("set up by spec_init").mgraph.take() {
            Some(mg) => mg,
            None => VerifyGraph {
                graph: None,
                tokens: airun_cuda::PinnedBuffer::new(1)?,
                positions: airun_cuda::PinnedBuffer::new(1)?,
            },
        };
        mg.tokens.as_mut_slice()[0] = token as i32;
        mg.positions.as_mut_slice()[0] = pos as i32;
        device::set_device(self.states[si].device)?;
        let built = if mg.graph.is_none() {
            // SAFETY of the capture: everything queued lives in `self` or `mg`,
            // and `mg` goes back into `self.spec` below.
            airun_cuda::Graph::begin_capture(&self.states[si].stream)?;
            let queued = self.mtp_queue(mg.tokens.as_slice(), mg.positions.as_slice());
            let ended = airun_cuda::Graph::end_capture(&self.states[si].stream);
            queued.and_then(|_| Ok(ended?)).map(|g| mg.graph = Some(g))
        } else {
            Ok(())
        };
        let launched = built.and_then(|_| {
            Ok(mg.graph.as_ref().expect("graph was just built").launch(&self.states[si].stream)?)
        });
        self.spec.as_mut().expect("set up by spec_init").mgraph = Some(mg);
        launched?;
        self.states[si].stream.synchronize()?;
        Ok(self.sp().picks_host.as_slice()[0] as u32)
    }

    /// The MTP head over `ids` at `pos`, reading the hidden rows already in
    /// `spec.h`. Leaves the head's normed output rows in xb of the output device
    /// and queues the last row's greedy pick into `picks_host[0]`.
    fn mtp_queue(&mut self, ids: &[i32], pos: &[i32]) -> Result<()> {
        {
            let st = self.states.last().expect("a runtime has at least one device");
            device::set_device(st.device)?;
            st.tokens.copy_from_host_at(0, ids, &st.stream)?;
            st.positions.copy_from_host_at(0, pos, &st.stream)?;
        }
        self.mtp_body(ids.len(), 0)?;
        let st = self.states.last().expect("a runtime has at least one device");
        let sp = self.spec.as_mut().expect("set up by spec_init");
        sp.picks.copy_to_host(&mut sp.picks_host.as_mut_slice()[..1], &st.stream)?;
        Ok(())
    }

    /// The head's rows for `len` image slots from cache position `pos0`, just
    /// run through the main model (prefill_image): each pairs the hidden
    /// before it with the image's embedding row, as text rows pair it with
    /// the token's. RoPE reads the image's (t, row, col) positions, which
    /// prefill_image left in every shard's `mpos`. Before this, a chat that
    /// held an image drafted nothing: 27B, 73 -> ~25 tok/s from that turn on.
    pub(super) fn head_image_rows(&mut self, embeds: &[f32], pos0: usize, len: usize) -> Result<()> {
        self.spec_init()?;
        self.stage_h(true, len - 1)?;
        self.save_pending(len - 1)?;
        {
            let st = self.states.last().expect("a runtime has at least one device");
            device::set_device(st.device)?;
            self.sp().e.copy_from_host_at(0, embeds, &st.stream)?;
        }
        let ids = vec![0i32; len];
        let pos: Vec<i32> = (0..len).map(|i| (pos0 + i) as i32).collect();
        self.image_rows = Some(len);
        self.head_embeds = true;
        let r = self.mtp_queue(&ids, &pos);
        self.head_embeds = false;
        self.image_rows = None;
        r
    }

    /// The head over the `n` tokens and positions already on the output
    /// device, reading `spec.h`; its normed output rows land in xb and the last
    /// row's greedy pick in `picks[slot]`.
    fn mtp_body(&self, n: usize, slot: usize) -> Result<()> {
        let cfg = &self.model.config;
        let mtp = self.model.mtp.as_ref().ok_or_else(|| CoreError::Other(
            "speculative decoding without an MTP head; this is a bug".into()))?;
        let sp = self.sp();
        let si = self.states.len() - 1;
        let st = &self.states[si];
        let stream = &st.stream;
        let d = cfg.n_embd;
        let embd = &self.model.token_embd;
        if !self.head_embeds {
            ops::embed(embd.kernel_type(), sp.e.as_mut_ptr(), self.model.embedding_ptr(st.device)?,
                st.tokens.as_ptr(), n, d, embd.row_bytes, embd.rows, stream)?;
        }
        if !self.head_embeds && embd.global_scale != 1.0 {
            ops::scale(sp.e.as_mut_ptr(), embd.global_scale, n * d, stream)?;
        }
        ops::rmsnorm(sp.e.as_mut_ptr(), sp.e.as_ptr(), mtp.enorm.as_ptr(), d, n, cfg.rms_eps, stream)?;
        if cfg.hc.is_some() {
            self.mtp_hc_block(si, n)?;
        } else {
            ops::rmsnorm(st.xb2.as_mut_ptr(), sp.h.as_ptr(), mtp.hnorm.as_ptr(), d, n, cfg.rms_eps, stream)?;
            let row = d * std::mem::size_of::<f32>();
            ops::copy_2d(sp.cat.as_mut_ptr(), 2 * row, sp.e.as_ptr(), row, row, n, stream)?;
            ops::copy_2d(sp.cat.offset_ptr(d), 2 * row, st.xb2.as_ptr(), row, row, n, stream)?;
            matvec(&mtp.eh_proj, &sp.cat, &st.x, n, &st.q8act, stream)?;

            self.run_block(si, &mtp.layer, &sp.kv, None, cfg.n_run_layers(), n, cfg, true, None)?;
            ops::rmsnorm(st.xb.as_mut_ptr(), st.x.as_ptr(), mtp.head_norm.as_ptr(), d, n, cfg.rms_eps, stream)?;
        }

        // The draft picks among the first rows of the output head only (see
        // draft_vocab) and the extra rows after them; the verify still scores
        // the whole vocabulary.
        let out_w = self.model.output_tensor();
        let vocab = draft_vocab(cfg.vocab_size);
        ops::matvec(out_w.kernel_type(), out_w.ptr(), st.xb.offset_ptr((n - 1) * d),
            sp.logits.as_mut_ptr(), d, vocab, 1, out_w.row_bytes, stream)?;
        if let Some(x) = sp.extra.as_ref() {
            let e = x.tokens.len();
            ops::matvec(out_w.kernel_type(), x.rows.as_ptr(), st.xb.offset_ptr((n - 1) * d),
                sp.logits.offset_ptr(vocab), d, e, 1, out_w.row_bytes, stream)?;
            ops::argmax_map(sp.logits.as_ptr(), vocab + e, sp.picks.offset_ptr(slot), sp.scratch.as_mut_ptr(),
                x.map.as_ptr(), vocab, stream)?;
        } else {
            ops::argmax(sp.logits.as_ptr(), vocab, sp.picks.offset_ptr(slot), sp.scratch.as_mut_ptr(),
                std::ptr::null_mut(), stream)?;
        }
        Ok(())
    }

    /// Qwen4's head block (qwen4exp): every stream s of the head's residual is
    /// `eh_proj [enorm(e) | hnorm(h)_s]`, hnorm one RMS over all the streams
    /// of h (vLLM's qwen4_exp MTP; `AIRUN_MTP_HNORM_STREAM=1` norms each
    /// stream alone, as llama.cpp's graph does); then the block with its
    /// mixes, then the head's own final mix into xb. The block's streams stay
    /// in x: the next draft step's hidden.
    fn mtp_hc_block(&self, si: usize, n: usize) -> Result<()> {
        static PER_STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let per_stream = *PER_STREAM.get_or_init(|| std::env::var("AIRUN_MTP_HNORM_STREAM").is_ok_and(|v| v.trim() == "1"));
        let cfg = &self.model.config;
        let mtp = self.model.mtp.as_ref().ok_or_else(|| CoreError::Other(
            "speculative decoding without an MTP head; this is a bug".into()))?;
        let head = mtp.hc_head.as_ref().ok_or_else(|| CoreError::Other(
            "the Qwen4 MTP head was loaded without its final mix; this is a bug".into()))?;
        let sp = self.sp();
        let st = &self.states[si];
        let stream = &st.stream;
        let hs = st.hc.as_ref().ok_or_else(|| CoreError::Other("hyper-connection model without its scratch".into()))?;
        let (d, hw) = (cfg.n_embd, cfg.head_width());
        let count = hw / d;
        if per_stream {
            hc::rmsnorm_grouped(hs.xn.as_mut_ptr(), sp.h.as_ptr(), mtp.hnorm.as_ptr(), d, n * count, count,
                cfg.rms_eps, stream)?;
        } else {
            ops::rmsnorm(hs.xn.as_mut_ptr(), sp.h.as_ptr(), mtp.hnorm.as_ptr(), hw, n, cfg.rms_eps, stream)?;
        }
        let (row, hrow) = (d * std::mem::size_of::<f32>(), hw * std::mem::size_of::<f32>());
        if n * count <= self.max_batch && !eh_streams_disabled() {
            // Every stream in one product: row (t, s) of cat is
            // [enorm(e_t) | hnorm(h)_t,s], and the product's rows in that
            // order are x's streams, so eh_proj (BF16 in the NVFP4 exports)
            // is read once a draft instead of once a stream.
            for s in 0..count {
                ops::copy_2d(sp.cat.offset_ptr(2 * d * s), 2 * row * count, sp.e.as_ptr(), row, row, n, stream)?;
            }
            ops::copy_2d(sp.cat.offset_ptr(d), 2 * row, hs.xn.as_ptr(), row, row, n * count, stream)?;
            matvec(&mtp.eh_proj, &sp.cat, &st.x, n * count, &st.q8act, stream)?;
        } else {
            ops::copy_2d(sp.cat.as_mut_ptr(), 2 * row, sp.e.as_ptr(), row, row, n, stream)?;
            for s in 0..count {
                ops::copy_2d(sp.cat.offset_ptr(d), 2 * row, hs.xn.offset_ptr(s * d), hrow, row, n, stream)?;
                matvec(&mtp.eh_proj, &sp.cat, &st.xb2, n, &st.q8act, stream)?;
                ops::copy_2d(st.x.offset_ptr(s * d), hrow, st.xb2.as_ptr(), row, row, n, stream)?;
            }
        }
        self.run_block_hc(si, &mtp.layer, &sp.kv, None, cfg.n_run_layers(), n, cfg)?;
        self.hc_mix(si, head, n, cfg).map(|_| ())
    }

    /// Everything between two verifies as one captured graph per accepted
    /// count `m`: push the m tokens into the delta-net states, feed the head
    /// the verify's rows, and draft k tokens, each step's pick written straight
    /// into the next step's token on the device. One launch and one readback,
    /// where the host had waited on each head step in turn. `toks` are the m
    /// tokens after the verify's first, `pos0` the position of the first.
    fn advance_graphed(&mut self, toks: &[u32], pos0: usize, prev: u32) -> Result<Vec<u32>> {
        let k = self.draft_now();
        let m = toks.len();
        let ahead = self.ple_ahead();
        // The slots read_ahead and the wait below poll; the graph's copies
        // overwrite them.
        self.spec.as_mut().expect("set up by spec_init").picks_host.as_mut_slice()[..k].fill(-1);
        let taken = {
            let sp = self.spec.as_mut().expect("set up by spec_init");
            if sp.agraphs.len() < m {
                sp.agraphs.resize_with(m, || None);
            }
            sp.agraphs[m - 1].take()
        };
        let mut g = match taken {
            Some(g) => g,
            None => AdvanceGraph {
                graph: None,
                tokens: airun_cuda::PinnedBuffer::new(m)?,
                positions: airun_cuda::PinnedBuffer::new(m + k)?,
            },
        };
        for (i, &t) in toks.iter().enumerate() {
            g.tokens.as_mut_slice()[i] = t as i32;
        }
        // The head's rows at pos0 .. pos0+m-1, then the chained steps after.
        for i in 0..m + k {
            g.positions.as_mut_slice()[i] = (pos0 + i) as i32;
        }
        // The drafts run on the output device, where the head lives. The
        // commit touches every device and the drafts do not read it, so it
        // is queued on each device's stream after this graph (no wait: each
        // stream orders it before its next pass): the other devices' beside
        // the drafts, the output device's right behind them. Queued first it
        // held the drafts back -- ~0.15-0.25 ms a step over two GPUs; on one
        // GPU the last draft, and so the read of its PLE rows, came the whole
        // commit later. Behind them it runs while the host reads those rows
        // and queues the verify.
        let si = self.states.len() - 1;
        device::set_device(self.states[si].device)?;
        let built = if g.graph.is_none() {
            // SAFETY of the capture: everything queued lives in `self` or `g`,
            // and `g` goes back into `self.spec` below.
            airun_cuda::Graph::begin_capture(&self.states[si].stream)?;
            let queued = self.queue_advance(m, g.tokens.as_slice(), g.positions.as_slice());
            let ended = airun_cuda::Graph::end_capture(&self.states[si].stream);
            queued.and_then(|_| Ok(ended?)).map(|gr| g.graph = Some(gr))
        } else {
            Ok(())
        };
        let launched = built.and_then(|_| {
            Ok(g.graph.as_ref().expect("graph was just built").launch(&self.states[si].stream)?)
        });
        self.spec.as_mut().expect("set up by spec_init").agraphs[m - 1] = Some(g);
        launched?;
        self.commit_graphed(m, 0..si + 1)?;
        if ahead {
            self.ple_read_ahead(prev, toks, k)?;
        }
        // The drafts once the graph's last copy lands, the commit still
        // running behind it; the whole stream if that copy does not show up.
        if self.wait_pick(k - 1)?.is_none() {
            device::set_device(self.states[si].device)?;
            self.states[si].stream.synchronize()?;
        }
        Ok(self.sp().picks_host.as_slice()[..k].iter().map(|&t| t as u32).collect())
    }

    /// Whether the drafting step reads the next verify's PLE rows ahead
    /// (`ple_read_ahead`); AIRUN_NO_PLE_AHEAD=1 leaves them all to the verify.
    fn ple_ahead(&self) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var("AIRUN_NO_PLE_AHEAD").is_ok_and(|v| v.trim() != "0"));
        !off && self.model.ple_table.is_some() && self.mixed.is_none()
    }

    /// Reads the next verify's PLE rows while the head drafts: the main
    /// model's token at once, each draft but the last as the graph copies it
    /// out. The verify then reads only the last draft's, beside its first
    /// layer; the table sits on a drive (~0.35 ms a token's 16 rows, ~0.65 ms
    /// for 48), and read there after the drafts its rows held the first GPU
    /// ~0.75 ms a step. `prev` and `toks` are the step's committed tokens.
    fn ple_read_ahead(&self, prev: u32, toks: &[u32], k: usize) -> Result<()> {
        let m = toks.len();
        let mut before = Vec::with_capacity(m);
        before.push(prev);
        before.extend_from_slice(&toks[..m - 1]);
        let mut ids = vec![toks[m - 1] as i32];
        self.ple_fill_after(&before, &ids)?;
        for i in 0..k.saturating_sub(1) {
            let Some(d) = self.wait_pick(i)? else { break };
            ids.push(d as i32);
            self.ple_fill_after(&before, &ids)?;
        }
        Ok(())
    }

    /// Draft `i` once the advance graph has copied it to `picks_host`; None
    /// if the graph finished without it (the slot was not reset) or takes
    /// unusually long, which leaves its rows to the verify.
    fn wait_pick(&self, i: usize) -> Result<Option<u32>> {
        let st = self.states.last().expect("a runtime has at least one device");
        let at = self.sp().picks_host.as_slice()[i..].as_ptr();
        let start = std::time::Instant::now();
        let mut spins = 0u32;
        loop {
            // SAFETY: a slot of the live pinned picks, written by the graph's copy.
            let v = unsafe { std::ptr::read_volatile(at) };
            if v >= 0 {
                return Ok(Some(v as u32));
            }
            spins += 1;
            if spins % 64 == 0 {
                if st.stream.query()? {
                    // SAFETY: as above; the copies have all landed.
                    let v = unsafe { std::ptr::read_volatile(at) };
                    return Ok((v >= 0).then_some(v as u32));
                }
                if start.elapsed() > std::time::Duration::from_millis(100) {
                    return Ok(None);
                }
            }
            std::hint::spin_loop();
        }
    }

    /// The advance on the output device's stream: the drafts, without the
    /// delta-net commit (advance_graphed queues it after them).
    fn queue_advance(&mut self, m: usize, toks: &[i32], positions: &[i32]) -> Result<()> {
        let k = self.draft_now();
        let si = self.states.len() - 1;
        let d = self.hidden_rows(&self.states[si]).1;
        let row = d * std::mem::size_of::<f32>();
        self.stage_h(false, m)?;
        self.save_pending(m - 1)?;
        {
            let st = &self.states[si];
            st.tokens.copy_from_host_at(0, toks, &st.stream)?;
            st.positions.copy_from_host_at(0, &positions[..m], &st.stream)?;
        }
        // Each draft but the last also goes to the host as it is picked, for
        // ple_read_ahead (the last comes with the rest at the end).
        let ahead = self.ple_ahead();
        self.mtp_body(m, 0)?;
        if ahead && k > 1 {
            self.pick_to_host(0)?;
        }
        for i in 1..k {
            let st = &self.states[si];
            let sp = self.sp();
            let last = if i == 1 { m - 1 } else { 0 };
            ops::copy_2d(sp.h.as_mut_ptr(), row, self.hidden_rows(st).0.offset_ptr(last * d), row, row, 1,
                &st.stream)?;
            ops::copy_2d(st.tokens.as_mut_ptr(), 4, sp.picks.offset_ptr(i - 1), 4, 4, 1, &st.stream)?;
            st.positions.copy_from_host_at(0, &positions[m - 1 + i..m + i], &st.stream)?;
            self.mtp_body(1, i)?;
            if ahead && i + 1 < k {
                self.pick_to_host(i)?;
            }
        }
        let st = &self.states[si];
        let sp = self.spec.as_mut().expect("set up by spec_init");
        sp.picks.copy_to_host(&mut sp.picks_host.as_mut_slice()[..k], &st.stream)?;
        Ok(())
    }

    /// Queues the copy of draft `i` into its `picks_host` slot.
    fn pick_to_host(&mut self, i: usize) -> Result<()> {
        let st = self.states.last().expect("a runtime has at least one device");
        let sp = self.spec.as_mut().expect("set up by spec_init");
        sp.picks.copy_to_host_at(i, &mut sp.picks_host.as_mut_slice()[i..i + 1], &st.stream)?;
        Ok(())
    }

    /// Drafts per step right now (the tuner's choice, at most `--draft`).
    fn draft_now(&self) -> usize {
        self.spec.as_ref().map_or(self.draft, |sp| sp.tuner.now.min(self.draft))
    }

    /// Lets the tuner see a step and switches to the length it picks for the
    /// next one, swapping in that length's graphs.
    fn tune_draft(&mut self, k: usize, accepted: usize, ms: f64) {
        let sp = self.spec.as_mut().expect("set up by spec_init");
        let before = sp.tuner.now;
        sp.tuner.observe(k, accepted, ms);
        let after = sp.tuner.choose();
        if after == before {
            return;
        }
        let vs = sp.vsgraph.take();
        let a = std::mem::take(&mut sp.agraphs);
        sp.parked.push((before, vs, a));
        if let Some(i) = sp.parked.iter().position(|p| p.0 == after) {
            let (_, vs, a) = sp.parked.swap_remove(i);
            sp.vsgraph = vs;
            sp.agraphs = a;
        }
    }

    /// The best [`crate::sample::SPARSE_CANDIDATES`] logits of each of the
    /// last verify's `n` rows, best first: (token, logit) per row, padded
    /// with (vocab, -inf). None when the kernel cannot take this vocabulary
    /// or AIRUN_NO_SPARSE_SAMPLING=1.
    fn verify_candidates(&mut self, n: usize) -> Result<Option<Vec<(u32, f32)>>> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| std::env::var("AIRUN_NO_SPARSE_SAMPLING").is_ok_and(|v| v.trim() != "0")) {
            return Ok(None);
        }
        let vocab = self.model.config.vocab_size;
        let k = crate::sample::SPARSE_CANDIDATES;
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        let sp = self.spec.as_mut().expect("set up by spec_init");
        let Some((out, scratch, host)) = sp.topk.as_mut() else { return Ok(None) };
        ops::topk_rows(sp.logits.as_ptr(), n, vocab, k, out.as_mut_ptr(), scratch.as_mut_ptr(), &st.stream)?;
        out.copy_to_host(&mut host.as_mut_slice()[..2 * n * k], &st.stream)?;
        st.stream.synchronize()?;
        let h = host.as_slice();
        Ok(Some((0..n * k).map(|i| (h[n * k + i].to_bits(), h[i])).collect()))
    }

    /// Every row of the last verify's logits, to the host.
    fn verify_logits(&self, n: usize, dst: &mut Vec<f32>) -> Result<()> {
        let vocab = self.model.config.vocab_size;
        dst.resize(n * vocab, 0.0);
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        self.sp().logits.copy_to_host(&mut dst[..n * vocab], &st.stream)?;
        st.stream.synchronize()?;
        Ok(())
    }

    /// Reads `picks[0..n]` back to the host.
    fn read_picks(&mut self, n: usize) -> Result<Vec<u32>> {
        let st = self.states.last().expect("a runtime has at least one device");
        let sp = self.spec.as_mut().expect("speculation was set up by spec_init");
        device::set_device(st.device)?;
        sp.picks.copy_to_host(&mut sp.picks_host.as_mut_slice()[..n], &st.stream)?;
        st.stream.synchronize()?;
        Ok(sp.picks_host.as_slice()[..n].iter().map(|&t| t as u32).collect())
    }

    /// Drafts `count` tokens starting from `first`, the pick of the head's
    /// row at `pos` (whose output hidden is the last of `rows` rows in xb):
    /// each further step pairs the previous step's hidden with its pick.
    fn mtp_chain(&mut self, first: u32, pos: usize, rows: usize, count: usize) -> Result<Vec<u32>> {
        let mut drafts = vec![first];
        let mut last_row = rows - 1;
        while drafts.len() < count {
            {
                let st = self.states.last().expect("a runtime has at least one device");
                let (src, d) = self.hidden_rows(st);
                let row = d * std::mem::size_of::<f32>();
                ops::copy_2d(self.sp().h.as_mut_ptr(), row, src.offset_ptr(last_row * d), row, row, 1,
                    &st.stream)?;
            }
            let prev = *drafts.last().expect("drafts start with one token");
            let pick = self.mtp_run(&[prev], pos + drafts.len())?;
            drafts.push(pick);
            last_row = 0;
        }
        Ok(drafts)
    }

    /// Pushes the first `m` tokens of the last verify into every delta-net
    /// layer's convolution history and recurrent state.
    fn commit(&self, m: usize) -> Result<()> {
        for si in 0..self.states.len() {
            self.commit_device(si, m)?;
        }
        Ok(())
    }

    /// [`Self::commit`] split across GPUs, replayed as one graph per device:
    /// issued launch by launch, its three small kernels per layer took ~2 ms
    /// of host time per step on the 27B over two GPUs (WDDM launches), the
    /// first GPU's before the second's. Queued without a wait: each stream
    /// orders it before its next pass.
    fn commit_graphed(&mut self, m: usize, shards: std::ops::Range<usize>) -> Result<()> {
        {
            let n = self.states.len();
            let sp = self.spec.as_mut().expect("set up by spec_init");
            if sp.cgraphs.len() < n {
                sp.cgraphs.resize_with(n, Vec::new);
            }
        }
        for si in shards {
            device::set_device(self.states[si].device)?;
            let taken = {
                let sp = self.spec.as_mut().expect("set up by spec_init");
                if sp.cgraphs[si].len() < m {
                    sp.cgraphs[si].resize_with(m, || None);
                }
                sp.cgraphs[si][m - 1].take()
            };
            let g = match taken {
                Some(g) => g,
                None => {
                    // SAFETY of the capture: it reads the stash and writes the
                    // active slot's delta-net states, whose addresses hold
                    // until switch_slot drops these graphs.
                    let stream = &self.states[si].stream;
                    airun_cuda::Graph::begin_capture(stream)?;
                    let queued = self.commit_device(si, m);
                    let ended = airun_cuda::Graph::end_capture(stream);
                    queued?;
                    ended?
                }
            };
            let launched = g.launch(&self.states[si].stream);
            self.spec.as_mut().expect("set up by spec_init").cgraphs[si][m - 1] = Some(g);
            launched?;
        }
        Ok(())
    }

    /// [`Self::commit`] on shard `si` alone, on its stream.
    fn commit_device(&self, si: usize, m: usize) -> Result<()> {
        let cfg = &self.model.config;
        let ssm = cfg.ssm.as_ref().expect("speculation runs on hybrids");
        {
            let st = &self.states[si];
            device::set_device(st.device)?;
            // The PLE convolution's history, over the accepted rows only.
            if let (Some(pc), Some(hcfg)) = (&cfg.ple, &cfg.hc) {
                if st.layers.contains(&pc.layer) {
                    let ps = st.hc.as_ref().and_then(|h| h.ple.as_ref())
                        .ok_or_else(|| CoreError::Other("the PLE layer's GPU has no PLE scratch".into()))?;
                    let stash = self.sp().ple_stash.as_ref().ok_or_else(|| CoreError::Other(
                        "a speculative commit without the PLE stash; this is a bug".into()))?;
                    hc::ple_hist_advance(stash.as_ptr(), ps.hist.as_mut_ptr(), ps.hist_scratch.as_mut_ptr(), m,
                        hcfg.count * cfg.n_embd, pc.conv_kernel, pc.ngram, &st.stream)?;
                }
            }
            for (local, sh) in st.stash.iter().enumerate() {
                let Some(sh) = sh else { continue };
                let LayerState::Delta { state, conv } = &st.states[local] else { continue };
                if !matches!(self.model.layers[st.layers[local]].block, Block::Linear(_)) {
                    continue;
                }
                // The verify convolved these rows and its outputs are in the
                // stash: only the history advances, over the accepted rows,
                // straight from the raw inputs. Re-running the convolution
                // in place over a copy of them cost 20-45 us a layer on an
                // RTX 5060 Ti, against ~2 us for the decode's one token.
                hybrid::conv_state_push(sh.raw.as_ptr(), conv.as_mut_ptr(), m, ssm.qkv_dim(), ssm.conv_kernel,
                    &st.stream)?;
                hybrid::delta_rule_ex(state.as_mut_ptr(), sh.q.as_ptr(), sh.k.as_ptr(), sh.v.as_ptr(),
                    sh.decay.as_ptr(), sh.beta.as_ptr(), st.attn.as_mut_ptr(), m, ssm.n_k_heads,
                    ssm.n_v_heads, ssm.head_k_dim(), ssm.head_v_dim(), true, &st.stream)?;
            }
        }
        Ok(())
    }

    /// The main model over `tokens` from the current position, advancing
    /// nothing, and every row's greedy pick. The hidden rows stay in xb of the
    /// output device until the next pass.
    fn verify(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        self.kv_loan_guard(self.n_past + tokens.len())?;
        let n = tokens.len();
        self.kick_cpu_experts(n);
        let full = n == self.draft_now() + 1 && !graphs_disabled() && !self.uploads_experts();
        // Graphed, in pieces (AIRUN_NO_VERIFY_SHARD_GRAPHS=1 issues a verify
        // split across GPUs launch by launch).
        if full && (self.states.len() == 1 || !shard_graphs_disabled()) {
            return self.verify_sharded(tokens);
        }
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let positions: Vec<i32> = (0..n).map(|i| (self.n_past + i) as i32).collect();
        self.queue_verify(&ids, &positions)?;
        self.queue_picks(n)?;
        self.read_picks(n)
    }

    /// [`Self::verify`] as graphs: each shard's part of the pass (and the
    /// picks, on the last) replays in pieces, with the residual handed between
    /// shards as in decode.
    fn verify_sharded(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let n = tokens.len();
        let shards = self.states.len();
        let mut vg = match self.spec.as_mut().expect("set up by spec_init").vsgraph.take() {
            Some(vg) => vg,
            None => ShardedVerifyGraph {
                graphs: (0..shards).map(|_| Vec::new()).collect(),
                tokens: airun_cuda::PinnedBuffer::new(n)?,
                positions: airun_cuda::PinnedBuffer::new(n)?,
            },
        };
        // The previous replays copied these slots when they ran; the last
        // shard's was waited on below, and every earlier shard finished
        // before it could. A commit queued since does not read them.
        for (i, &t) in tokens.iter().enumerate() {
            vg.tokens.as_mut_slice()[i] = t as i32;
            vg.positions.as_mut_slice()[i] = (self.n_past + i) as i32;
        }
        let mut result = Ok(());
        'shards: for si in 0..shards {
            if si > 0 {
                result = self.handoff(si, n);
                if result.is_err() { break; }
            }
            device::set_device(self.states[si].device)?;
            let built = !vg.graphs[si].is_empty();
            let pieces = self.decode_pieces(si);
            for (pi, piece) in pieces.iter().enumerate() {
                if !built {
                    // SAFETY of the capture: everything queued lives in `self`
                    // or `vg`, and `vg` goes back into `self.spec` below.
                    self.defer = true;
                    self.skip_logits = true;
                    airun_cuda::Graph::begin_capture(&self.states[si].stream)?;
                    let mut queued = self.queue_piece(si, piece, vg.tokens.as_slice(), vg.positions.as_slice());
                    if piece.output {
                        queued = queued.and_then(|_| self.queue_picks(n));
                    }
                    let ended = airun_cuda::Graph::end_capture(&self.states[si].stream);
                    self.defer = false;
                    self.skip_logits = false;
                    match queued.and_then(|_| Ok(ended?)) {
                        Ok(g) => vg.graphs[si].push(g),
                        Err(e) => {
                            vg.graphs[si].clear();
                            result = Err(e);
                            break 'shards;
                        }
                    }
                } else if piece.ple {
                    // A replay only uploads the PLE rows from the pinned
                    // staging: they are hashed and read here, while the
                    // pieces before this one run.
                    result = self.ple_fill(vg.tokens.as_slice());
                    if result.is_err() { break 'shards; }
                }
                result = vg.graphs[si][pi].launch(&self.states[si].stream).map_err(Into::into);
                if result.is_err() { break 'shards; }
            }
        }
        self.spec.as_mut().expect("set up by spec_init").vsgraph = Some(vg);
        result?;
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        st.stream.synchronize()?;
        Ok(self.sp().picks_host.as_slice()[..n].iter().map(|&t| t as u32).collect())
    }

    /// The verify's forward pass, with delta-net layers deferring.
    fn queue_verify(&mut self, ids: &[i32], positions: &[i32]) -> Result<()> {
        self.defer = true;
        self.skip_logits = true;
        let queued = self.queue_forward(ids, positions);
        self.defer = false;
        self.skip_logits = false;
        queued
    }

    /// Every row's logits, their argmaxes, and the copy of those to the host.
    fn queue_picks(&mut self, n: usize) -> Result<()> {
        let cfg = &self.model.config;
        let st = self.states.last().expect("a runtime has at least one device");
        let sp = self.spec.as_mut().expect("set up by spec_init");
        device::set_device(st.device)?;
        let out_w = self.model.output_tensor();
        matvec(out_w, &st.xb, &sp.logits, n, &st.q8act, &st.stream)?;
        for i in 0..n {
            ops::argmax(sp.logits.offset_ptr(i * cfg.vocab_size), cfg.vocab_size, sp.picks.offset_ptr(i),
                sp.scratch.as_mut_ptr(), std::ptr::null_mut(), &st.stream)?;
        }
        sp.picks.copy_to_host(&mut sp.picks_host.as_mut_slice()[..n], &st.stream)?;
        Ok(())
    }

    /// [`Runtime::generate`] for greedy decoding with the MTP head drafting.
    pub(super) fn generate_spec(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        sampler: &mut crate::sample::Sampler,
        decoder: &mut crate::tokenizer::StreamDecoder,
        flush: bool,
        on_token: &mut dyn FnMut(u32, &str) -> bool,
    ) -> Result<GenerationStats> {
        // Pure greedy compares the drafts with the GPU's argmaxes; anything
        // else reads the verified rows' logits and samples against the drafts
        // (Sampler::sample_draft), which keeps the sampler's distribution.
        let sampling = !sampler.is_pure_greedy();
        let vocab = self.model.config.vocab_size;
        let mut row_logits: Vec<f32> = Vec::new();
        let mut hist: Vec<u32> = prompt.iter().copied().filter(|&t| !crate::runtime::is_image_token(t)).collect();
        let start = std::time::Instant::now();
        self.spec_init()?;
        // The prompt's words are the ones a reply most likely repeats.
        self.draft_extend(&hist)?;
        let mut k = self.draft_now();

        self.catch_up_heads(&[self.active_slot])?;
        // The head's cache must cover every cached position; one a plain
        // generation left behind is rebuilt along with the rest.
        let mut cached = Self::image_safe_prefix(prompt, self.reusable_prefix(prompt));
        // Back to the turn snapshot: the head's cache is good only if the
        // prefill that took it ran the head too.
        let to_snapshot = cached > 0 && cached < self.history.len();
        if if to_snapshot { !self.snapshot_has_head() } else { cached > 0 && !self.head_synced(self.active_slot) } {
            cached = 0;
        }
        self.rewind_to(cached);
        let cached = self.n_past.min(cached);
        if cached == 0 {
            let st = self.states.last().expect("a runtime has at least one device");
            device::set_device(st.device)?;
            self.sp().pending.fill_zero(&st.stream)?;
        }
        self.spec.as_mut().expect("set up above").synced = false;

        // Prefill: each chunk through the main model, then its rows through
        // the head, pairing each token with the hidden before it.
        let mut prompt_done = cached;
        let mut t = 0u32;
        let snap_at = self.snapshot_point(prompt, cached);
        self.prefill_report(prompt_done, prompt.len(), cached, start);
        let has_images = prompt.iter().any(|&t| crate::runtime::is_image_token(t));
        let (mut layered, read0) = (false, self.ple_read.get());
        while prompt_done < prompt.len() {
            // An image: through the main model and the head at once.
            if crate::runtime::is_image_token(prompt[prompt_done]) {
                let run = prompt[prompt_done..].iter().take_while(|&&t| crate::runtime::is_image_token(t)).count();
                let ids = &prompt[prompt_done..prompt_done + run];
                let img = self.images.iter().find(|im| im.ids.as_slice() == ids).cloned().ok_or_else(||
                    CoreError::Other("the prompt names an image that is not registered (register_image)".into()))?;
                self.prefill_image(&img, true)?;
                prompt_done += run;
                self.prefill_report(prompt_done, prompt.len(), cached, start);
                continue;
            }
            // As in generate_with: whole batches before the last, layer by
            // layer, each batch's rows through the head as it comes out.
            let span = if has_images { 0 } else { self.layered_take(prompt, prompt_done, snap_at) };
            if span > 0 {
                layered = true;
                let tokens = prompt[prompt_done..prompt_done + span].to_vec();
                self.step_layered(&tokens, &mut |rt, chunk, pos0| {
                    rt.stage_h(true, chunk.len() - 1)?;
                    rt.save_pending(chunk.len() - 1)?;
                    let ids: Vec<i32> = chunk.iter().map(|&t| t as i32).collect();
                    let pos: Vec<i32> = (0..chunk.len()).map(|i| (pos0 + i) as i32).collect();
                    rt.mtp_queue(&ids, &pos)
                })?;
                prompt_done += span;
                self.prefill_report(prompt_done, prompt.len(), cached, start);
                if snap_at == Some(prompt_done) {
                    self.take_snapshot(true)?;
                }
                continue;
            }
            // Text stops at the next image.
            let mut take = prompt[prompt_done..prompt_done + (prompt.len() - prompt_done).min(self.max_batch)]
                .iter().take_while(|&&t| !crate::runtime::is_image_token(t)).count();
            // The snapshot point inside this chunk is taken in the same pass
            // when it can be; else the chunk stops there.
            let mid = self.mid_snapshot(snap_at, prompt_done, take);
            if let Some(p) = snap_at.filter(|&p| p > prompt_done && mid.is_none()) {
                take = take.min(p - prompt_done);
            }
            let chunk = prompt[prompt_done..prompt_done + take].to_vec();
            let pos0 = self.n_past;
            // The next chunk as this loop cuts it without a mid-chunk
            // snapshot: a split over GPUs stages its inputs while this one
            // runs (Runtime::prefetch_inputs; a different next chunk misses).
            let after = prompt_done + take;
            self.next_chunk = (after < prompt.len()).then(|| {
                let mut next = prompt[after..after + (prompt.len() - after).min(self.max_batch)]
                    .iter().take_while(|&&t| !crate::runtime::is_image_token(t)).count();
                if let Some(p) = snap_at.filter(|&p| p > after) {
                    next = next.min(p - after);
                }
                prompt[after..after + next].iter().map(|&t| t as i32).collect()
            });
            let stepped = match mid {
                Some(p) => self.step_with_snapshot(&chunk, prompt_done, p, true),
                None => self.step(&chunk),
            };
            self.next_chunk = None;
            stepped?;
            prompt_done += take;
            self.prefill_report(prompt_done, prompt.len(), cached, start);
            if prompt_done == prompt.len() {
                let st = self.states.last().expect("a runtime has at least one device");
                device::set_device(st.device)?;
                let logits = st.logits.as_ref().ok_or_else(|| CoreError::Other(
                    "output shard has no logits buffer".into()))?;
                if sampling {
                    row_logits.resize(vocab, 0.0);
                    logits.copy_to_host(&mut row_logits[..vocab], &st.stream)?;
                    st.stream.synchronize()?;
                    t = sampler.sample(&mut row_logits[..vocab], &hist);
                } else {
                    let sp = self.sp();
                    ops::argmax(logits.as_ptr(), logits.len(), sp.picks.as_mut_ptr(), sp.scratch.as_mut_ptr(),
                        std::ptr::null_mut(), &st.stream)?;
                    t = self.read_picks(1)?[0];
                }
            }
            self.stage_h(true, take - 1)?;
            self.save_pending(take - 1)?;
            // Queued, not waited on: its pick is not needed, and a wait here
            // would stop the first GPU from starting the next chunk while the
            // last one finishes this one (27B on two GPUs, 61k-token prompt:
            // 615 -> 899 tok/s).
            let ids: Vec<i32> = chunk.iter().map(|&t| t as i32).collect();
            let pos: Vec<i32> = (0..chunk.len()).map(|i| (pos0 + i) as i32).collect();
            self.mtp_queue(&ids, &pos)?;
            if snap_at == Some(prompt_done) {
                self.take_snapshot(true)?;
            }
        }
        self.set_head_synced(self.active_slot, true);
        let prefill_ms = start.elapsed().as_secs_f64() * 1000.0;
        if !layered && !has_images {
            self.note_plain_prefill(prompt.len() - cached, start, read0);
        }

        let decode_start = std::time::Instant::now();
        let mut generated = 0usize;
        let mut last_token = t;
        let (mut drafted, mut accepted) = (0usize, 0usize);
        let stop;
        let mut timing = [0f64; 3];
        let mut steps = 0usize;

        // Hands one token out; Some(reason) when generation ends at it.
        let mut emit = |rt: &Runtime, tok: u32, generated: &mut usize,
                        decoder: &mut crate::tokenizer::StreamDecoder| -> Option<StopReason> {
            if *generated >= max_tokens {
                return Some(StopReason::MaxTokens);
            }
            if rt.tokenizer.is_eog(tok) {
                return Some(StopReason::EndOfGeneration);
            }
            let text = decoder.push(&rt.tokenizer, tok);
            *generated += 1;
            if !on_token(tok, &text) {
                return Some(StopReason::Cancelled);
            }
            None
        };

        // t is the newest token: handed out, not yet in the caches.
        hist.push(t);
        if let Some(s) = emit(self, t, &mut generated, decoder) {
            stop = s;
        } else {
            // The head's row at n_past pairs the last prompt hidden with t.
            let mut drafts = Vec::new();
            let room = k.min(self.ctx.saturating_sub(self.n_past + 1));
            if room > 0 {
                self.stage_h(true, 0)?;
                let first = self.mtp_run(&[t], self.n_past)?;
                drafts = self.mtp_chain(first, self.n_past, 1, room)?;
            }
            let mut last_step: Option<(usize, usize, std::time::Instant)> = None;
            loop {
                let t0 = std::time::Instant::now();
                // The last step ran from its verify until these drafts were
                // ready; the tuner sees it before the next drafts are made.
                let seen = last_step.take().map(|(kv, acc, at)| (kv, acc, (t0 - at).as_secs_f64() * 1000.0));
                if self.n_past + 1 + drafts.len() > self.ctx {
                    stop = StopReason::ContextFull;
                    break;
                }
                let p = self.n_past;
                let mut input = vec![t];
                input.extend_from_slice(&drafts);
                let picks = self.verify(&input)?;
                timing[0] += t0.elapsed().as_secs_f64();
                // Verifies route experts too: without this, MoE experts in
                // RAM stay where the prompt left them for the whole reply.
                self.rebalance_experts()?;
                let mut a = 0;
                let mut sampled = None;
                if sampling {
                    // The verify left every row's logits on the output device.
                    // Rows are sampled from their best candidates when that
                    // is exact (Sampler::sample_sparse); the full rows come
                    // over only for a row it refuses.
                    let n = input.len();
                    let cands = if sampler.sparse_rank().is_some() { self.verify_candidates(n)? } else { None };
                    let ck = crate::sample::SPARSE_CANDIDATES;
                    let mut full = false;
                    let mut h = hist.clone();
                    loop {
                        let draft = drafts.get(a).copied();
                        let sparse = cands.as_ref().and_then(|c| {
                            let row = &c[a * ck..(a + 1) * ck];
                            sampler.sample_sparse(row, row[ck - 1].1, vocab, &h, draft)
                        });
                        let (tok, took) = match sparse {
                            Some(r) => r,
                            None => {
                                if !full {
                                    self.verify_logits(n, &mut row_logits)?;
                                    full = true;
                                }
                                let row = &mut row_logits[a * vocab..(a + 1) * vocab];
                                match draft {
                                    Some(d) => sampler.sample_draft(row, &h, d),
                                    None => (sampler.sample(row, &h), false),
                                }
                            }
                        };
                        if draft.is_none() || !took {
                            sampled = Some(tok);
                            break;
                        }
                        h.push(tok);
                        a += 1;
                    }
                } else {
                    while a < drafts.len() && drafts[a] == picks[a] {
                        a += 1;
                    }
                }
                drafted += drafts.len();
                accepted += a;
                last_step = Some((drafts.len(), a, t0));

                // Hand out the accepted drafts, then the main model's own next
                // token, stopping wherever plain decoding would.
                let mut committed = 1; // t
                let mut ended = None;
                for &tok in &drafts[..a] {
                    if let Some(s) = emit(self, tok, &mut generated, decoder) {
                        ended = Some(s);
                        break;
                    }
                    last_token = tok;
                    hist.push(tok);
                    committed += 1;
                }
                let next = match sampled {
                    Some(s) if committed - 1 == a => s,
                    _ => picks[committed - 1],
                };
                if ended.is_none() {
                    ended = emit(self, next, &mut generated, decoder);
                    if ended.is_none() {
                        last_token = next;
                        hist.push(next);
                    }
                }

                let t1 = std::time::Instant::now();
                if ended.is_none() {
                    self.draft_extend(&[next])?;
                }
                if let Some((kv, acc, ms)) = seen {
                    self.tune_draft(kv, acc, ms);
                    k = self.draft_now();
                }
                let room = k.min(self.ctx.saturating_sub(p + committed + 1));
                if ended.is_none() && room == k && k > 0 && !graphs_disabled() && !self.uploads_experts() {
                    let mut toks = input[1..committed].to_vec();
                    toks.push(next);
                    drafts = self.advance_graphed(&toks, p + 1, t)?;
                    self.n_past = p + committed;
                    self.history.extend_from_slice(&input[..committed]);
                    t = next;
                    timing[1] += t1.elapsed().as_secs_f64();
                    steps += 1;
                    continue;
                }
                self.commit(committed)?;
                self.n_past = p + committed;
                self.history.extend_from_slice(&input[..committed]);

                // The head's rows p+1 .. pair the verify hiddens with the
                // tokens after them; `pending` keeps the last committed one for
                // whatever prefill comes next.
                self.stage_h(false, committed)?;
                self.save_pending(committed - 1)?;
                if ended.is_some() {
                    if committed > 1 {
                        self.mtp_run(&input[1..committed], p + 1)?;
                    }
                    stop = ended.expect("checked");
                    break;
                }
                let mut toks = input[1..committed].to_vec();
                toks.push(next);
                let first = self.mtp_run(&toks, p + 1)?;
                timing[1] += t1.elapsed().as_secs_f64();
                let t2 = std::time::Instant::now();
                t = next;
                let room = k.min(self.ctx.saturating_sub(self.n_past + 1));
                drafts = if room == 0 { Vec::new() } else {
                    self.mtp_chain(first, self.n_past, toks.len(), room)?
                };
                timing[2] += t2.elapsed().as_secs_f64();
                steps += 1;
            }
        }

        drop(emit);
        self.draft_save();
        if std::env::var("AIRUN_SPEC_TIMING").is_ok() && steps > 0 {
            let ms = |x: f64| 1000.0 * x / steps as f64;
            eprintln!("spec step: verify {:.2} ms, commit+absorb {:.2} ms, chain {:.2} ms ({steps} steps, {drafted} drafted, now {} drafts)",
                ms(timing[0]), ms(timing[1]), ms(timing[2]), self.draft_now());
        }
        if flush {
            let tail = decoder.flush();
            if !tail.is_empty() {
                on_token(last_token, &tail);
            }
        }
        Ok(GenerationStats {
            prompt_tokens: prompt.len(),
            cached_tokens: cached,
            generated_tokens: generated,
            prefill_ms,
            decode_ms: decode_start.elapsed().as_secs_f64() * 1000.0,
            stop,
            drafted,
            accepted,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::DraftTuner;

    /// Simulated steps: draft i is taken with probability acc[i] given the
    /// ones before it, and a step at k drafts costs ms[k]. The tuner must
    /// settle on the length with the most tokens per millisecond, from above
    /// and from below, and move when the text changes. On a dense model it
    /// may sit on a neighbour within its margin of the best, and tries the
    /// shorter lengths now and then (their estimate is optimistic): what it
    /// must keep is the rate, within 3% of the best length's.
    #[test]
    fn draft_tuner_settles_on_the_fastest_length() {
        fn run(t: &mut DraftTuner, acc: &[f64], ms: &[f64], steps: usize, seed: &mut u64) -> Vec<usize> {
            let mut used = vec![0usize; ms.len()];
            for _ in 0..steps {
                let k = t.now;
                let mut a = 0;
                while a < k {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    if ((*seed >> 33) as f64 / (1u64 << 31) as f64) >= acc[a] { break; }
                    a += 1;
                }
                used[k] += 1;
                t.observe(k, a, ms[k]);
                t.choose();
            }
            used
        }
        let y_of = |acc: &[f64], k: usize| (0..k).fold((1.0, 1.0), |(e, p), i| (e + p * acc[i], p * acc[i])).0;
        let best = |acc: &[f64], ms: &[f64]| (1..ms.len()).max_by(|&x, &y| {
            (y_of(acc, x) / ms[x]).total_cmp(&(y_of(acc, y) / ms[y]))
        }).unwrap();
        // Expected tokens per millisecond of the steps taken, against the best
        // length's.
        let share = |acc: &[f64], ms: &[f64], used: &[usize]| {
            let (tok, t) = (1..ms.len()).fold((0.0, 0.0), |(a, b), k| (a + used[k] as f64 * y_of(acc, k), b + used[k] as f64 * ms[k]));
            let w = best(acc, ms);
            tok / t / (y_of(acc, w) / ms[w])
        };
        let ms = [0.0, 41.0, 43.6, 45.9, 49.7, 52.4, 58.3];
        let chat = [0.62, 0.6, 0.6, 0.55, 0.5, 0.5];
        let code = [0.8, 0.85, 0.85, 0.85, 0.8, 0.8];
        let mut seed = 7;
        for (acc, start) in [(&chat, 6), (&code, 6), (&chat, 2), (&code, 2)] {
            let mut t = DraftTuner::new(6);
            t.now = start;
            t.fixed = false;
            run(&mut t, acc, &ms, 400, &mut seed);
            let used = run(&mut t, acc, &ms, 400, &mut seed);
            let want = best(acc, &ms);
            let got = share(acc, &ms, &used);
            assert!(got > 0.97, "start {start}: best {want}, used {used:?}, {got:.3} of its rate");
        }
        // A mixture of experts' verify, each draft near a token's share of the
        // step: from the default length the tuner finds the shorter best.
        let moe = [0.0, 18.0, 21.0, 24.0, 32.8, 37.0, 42.0];
        for acc in [&chat, &[0.55, 0.45, 0.4, 0.35, 0.3, 0.3]] {
            let mut t = DraftTuner::new(6);
            t.fixed = false;
            run(&mut t, acc, &moe, 400, &mut seed);
            let used = run(&mut t, acc, &moe, 400, &mut seed);
            let want = best(acc, &moe);
            assert!(used[want] > 300 && share(acc, &moe, &used) > 0.97, "best {want}, used {used:?}");
        }
        // The text changes from chat to code: the tuner follows.
        let mut t = DraftTuner::new(6);
        t.fixed = false;
        run(&mut t, &chat, &ms, 400, &mut seed);
        let used = run(&mut t, &code, &ms, 600, &mut seed);
        assert!(used[best(&code, &ms)] > 300 && share(&code, &ms, &used) > 0.97, "{used:?}");
    }

    /// One slow step (a rebalance of the experts in RAM, another request's
    /// prompt) must not move the length's time with it, nor, recurring, keep
    /// the tuner off the best length; neither must a cold start's slow steps.
    #[test]
    fn draft_tuner_holds_slow_steps() {
        let mut t = DraftTuner::new(6);
        t.fixed = false;
        t.now = 2;
        for _ in 0..15 {
            t.observe(2, 1, 20.0);
        }
        t.observe(2, 1, 60.0);
        let m = t.ms[2].unwrap();
        assert!(m < 23.0, "one slow step took the mean to {m}");

        let yield_of = |acc: &[f64], k: usize| (0..k).fold((1.0, 1.0), |(e, p), i| (e + p * acc[i], p * acc[i])).0;
        let real = [0.0, 17.5, 19.5, 22.0, 26.0, 30.0, 34.0];
        let mut seed = 11u64;
        for acc in [[0.62, 0.55, 0.5, 0.45, 0.4, 0.4], [0.75, 0.7, 0.65, 0.6, 0.55, 0.5], [0.55, 0.45, 0.4, 0.35, 0.3, 0.3]] {
            let mut t = DraftTuner::new(6);
            t.fixed = false;
            let (mut tokens, mut ms) = (0.0, 0.0);
            for i in 0..1400 {
                let k = t.now;
                let mut a = 0;
                while a < k {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    if ((seed >> 33) as f64 / (1u64 << 31) as f64) >= acc[a] { break; }
                    a += 1;
                }
                // The first 60 steps on a cold GPU; every 8th rebalances.
                let step = real[k] * if i < 60 { 1.8 } else { 1.0 } + if i % 8 == 7 { 22.0 } else { 0.0 };
                if i >= 400 {
                    tokens += yield_of(&acc, k);
                    ms += real[k];
                }
                t.observe(k, a, step);
                t.choose();
            }
            let best = (1..7).map(|k| yield_of(&acc, k) / real[k]).fold(0.0, f64::max);
            assert!(tokens / ms > 0.96 * best, "{:.4} of the best rate {best:.4}", tokens / ms);
        }
    }
}

/// AIRUN_NO_SPARSE_SAMPLING=1: samplers get whole logit rows.
fn sparse_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_SPARSE_SAMPLING").is_ok_and(|v| v.trim() != "0"))
}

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
use super::draft_pace::DraftPacer;
use super::draft_words::{draft_extra_rows, draft_vocab, DraftWords};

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
    pub(super) logits: DeviceBuffer<f32>,
    picks: DeviceBuffer<i32>,
    picks_host: airun_cuda::PinnedBuffer<i32>,
    scratch: DeviceBuffer<i32>,
    /// A verify's best logits per row for sparse sampling
    /// ([`Runtime::verify_candidates`]): values then indices, its scratch,
    /// and the host copy. None when the vocabulary is too wide for the kernel.
    topk: Option<(DeviceBuffer<f32>, DeviceBuffer<f32>, airun_cuda::PinnedBuffer<f32>)>,
    /// The next verifies are sampled from those candidates, so they come over
    /// with the picks; and how many rows' the last one brought.
    cands_wanted: bool,
    cands_rows: usize,
    /// The next verifies are sampled from all of their logits.
    whole_wanted: bool,
    /// The last verify's, when two GPUs scored it (head_share.rs).
    merged: Option<Vec<(u32, f32)>>,
    /// Drafts drawn as the sampler would draw them; None when the draft
    /// vocabulary is too wide for the kernel, whose drafts are then the best
    /// tokens.
    draw: Option<DraftDraws>,
    /// The head's cache and `pending` describe exactly the first `n_past`
    /// positions, less the last `lag`. Anything that advances the caches
    /// without the head clears it, plain batched steps aside
    /// ([`Runtime::heads_lag`]).
    pub(super) synced: bool,
    /// How many tokens the head has yet to see, and the hiddens their head
    /// rows pair with, [HEAD_LAG][head_width].
    pub(super) lag: usize,
    behind: DeviceBuffer<f32>,
    /// The verify as CUDA graphs, in pieces per shard: 2 * (tokens - 1), one
    /// more if the pool's GPU searches the indexes ([`Runtime::verify_shards`]).
    pub(super) vgraphs: Vec<Option<ShardedVerifyGraph>>,
    /// The one-row head step as a CUDA graph.
    mgraph: Option<VerifyGraph>,
    /// [`Runtime::advance_graphed`]'s graphs: a step's first draft by accepted
    /// count - 1, the later ones by their place - 1.
    pub(super) agraphs: Vec<Option<AdvanceGraph>>,
    pub(super) dgraphs: Vec<Option<airun_cuda::Graph>>,
    /// Whether a graph was captured since the last step was timed.
    captured: bool,
    /// Decides how far each step drafts, by how sure the head was of each
    /// draft in hand.
    pacer: DraftPacer,
    sure: Vec<f32>,
    /// The delta-net commit of a model split across GPUs, one graph per
    /// device, accepted count - 1 and whether the states wait for the updates
    /// ([`Runtime::commit_graphed`]).
    pub(super) cgraphs: Vec<Vec<Option<airun_cuda::Graph>>>,
    /// [`Runtime::commit_rows`]' graphs per device, keyed by what they bake
    /// in: the rows' token count, accepted counts and state addresses.
    pub(super) rows_cgraphs: Vec<Vec<(Vec<u64>, airun_cuda::Graph)>>,
    /// The words the drafts choose among after the head's first rows
    /// (draft_words.rs).
    pub(super) words: Option<DraftWords>,
    /// Batched steps (verify_rows / accept_rows / draft_rows): each row's
    /// head hidden for the next draft, the draft logits and the picks
    /// ([step][row] for drafts, [row][token] for a verify).
    rows_hsel: DeviceBuffer<f32>,
    rows_osel: DeviceBuffer<f32>,
    rows_logits: DeviceBuffer<f32>,
    rows_picks: DeviceBuffer<i32>,
    rows_picks_host: airun_cuda::PinnedBuffer<i32>,
}

/// A step's drafts on their way ([`Runtime::advance_launch`]).
struct NextDrafts {
    drafts: Vec<u32>,
    /// Another one was asked for.
    open: bool,
    /// The most of them.
    room: usize,
    /// That all of those so far are taken.
    chance: f64,
    /// The tokens before the next verify's first, and its first ones so far,
    /// whose PLE rows are read ahead.
    known: Option<(Vec<u32>, Vec<i32>)>,
}

/// What a verify says: how many of its drafts are taken, and the token after
/// them.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Verdict {
    taken: usize,
    next: u32,
}

/// Speculative sampling over a verify's rows. `draw` samples row `i` given the
/// tokens before it and its draft: the token, and whether it is the draft; None
/// if it cannot tell, and so does this then. `given`: what the drafts were drawn
/// from, for those that were.
fn judge(sampler: &mut crate::sample::Sampler, hist: &mut Vec<u32>, drafts: &[u32], given: &[Vec<(u32, f32)>],
    mut draw: impl FnMut(&mut crate::sample::Sampler, &[u32], usize, Option<u32>) -> Result<Option<(u32, bool)>>)
    -> Result<Option<Verdict>> {
    // The drafts taken join the history for the rows after them, and leave
    // again: they count once they are handed out. A copy of a long
    // conversation's was ~0.1 ms of every step.
    let seen = hist.len();
    let mut taken = 0;
    let verdict = loop {
        let draft = drafts.get(taken).copied();
        if let (Some(_), Some(q)) = (draft, given.get(taken)) {
            sampler.propose(q);
        }
        match draw(sampler, hist, taken, draft) {
            Ok(Some((tok, true))) if draft.is_some() => {
                hist.push(tok);
                taken += 1;
            }
            Ok(Some((next, _))) => break Ok(Some(Verdict { taken, next })),
            Ok(None) => break Ok(None),
            Err(e) => break Err(e),
        }
    };
    hist.truncate(seen);
    verdict
}

/// The verdict on row after row of candidates (`best`, as
/// [`Runtime::verify_candidates`] has them), sampled or, without a sampler,
/// each row's best; None if they do not settle it.
fn verdict(best: &[(u32, f32)], sampler: Option<&mut crate::sample::Sampler>, hist: &mut Vec<u32>, drafts: &[u32],
    given: &[Vec<(u32, f32)>], vocab: usize) -> Result<Option<Verdict>> {
    match sampler {
        Some(s) => judge(s, hist, drafts, given, |s, hist, i, draft| Ok(from_candidates(best, i, s, hist, draft, vocab))),
        None => {
            let pick = |i: usize| best.get(i * crate::sample::SPARSE_CANDIDATES).map_or(0, |x| x.0);
            Ok(Some(agreed(drafts, pick)).filter(|v| (v.next as usize) < vocab))
        }
    }
}

/// Row `i` of candidates `best` sampled, if that is sure to be what the whole
/// row gives.
fn from_candidates(best: &[(u32, f32)], i: usize, sampler: &mut crate::sample::Sampler, hist: &[u32], draft: Option<u32>,
    vocab: usize) -> Option<(u32, bool)> {
    const K: usize = crate::sample::SPARSE_CANDIDATES;
    let row = best.get(i * K..(i + 1) * K)?;
    sampler.sample_sparse(row, row[K - 1].1, vocab, hist, draft)
}

/// The verdict without sampling: the drafts are taken for as long as they are
/// the picks.
fn agreed(drafts: &[u32], pick: impl Fn(usize) -> u32) -> Verdict {
    let taken = (0..drafts.len()).take_while(|&i| drafts[i] == pick(i)).count();
    Verdict { taken, next: pick(taken) }
}

/// Hands out the drafts taken, then the main model's own next token, stopping
/// wherever plain decoding would: how many tokens the caches keep, with the one
/// before the drafts, and why it stopped.
#[allow(clippy::too_many_arguments)]
fn hand_out(rt: &Runtime, v: Verdict, drafts: &[u32],
    emit: &mut impl FnMut(&Runtime, u32, &mut usize, &mut crate::tokenizer::StreamDecoder) -> Option<StopReason>,
    generated: &mut usize, decoder: &mut crate::tokenizer::StreamDecoder, hist: &mut Vec<u32>, last: &mut u32)
    -> (usize, Option<StopReason>) {
    for (i, &tok) in drafts[..v.taken].iter().chain([&v.next]).enumerate() {
        if let Some(why) = emit(rt, tok, generated, decoder) {
            return (i + 1, Some(why));
        }
        *last = tok;
        hist.push(tok);
    }
    (v.taken + 1, None)
}

/// What [`ops::draft_draw`] reads and writes for a step's drafts. A certain
/// draft (the head's best token) is taken with the probability p the sampler
/// gives it; one drawn from the head's own distribution q with min(1, p / q),
/// which over the drafts is what p and q share -- more, the flatter they are.
struct DraftDraws {
    /// What ops::draft_draw is told ([`ops::DRAW_WORDS`]), each draft's
    /// uniform, and the text's last [`DRAFT_WINDOW`] tokens (i32).
    params: DeviceBuffer<f32>,
    params_host: airun_cuda::PinnedBuffer<f32>,
    /// The step's uniforms, by draft.
    uniforms: Vec<f32>,
    /// The tokens the penalties of the next draft look at, oldest first.
    recent: Vec<u32>,
    scratch: DeviceBuffer<f32>,
    /// What each draft was drawn from, [draft][3 * DRAFT_CANDIDATES]:
    /// probabilities, ids, and the head's own probabilities (temperature 1,
    /// nothing cut).
    from: DeviceBuffer<f32>,
    from_host: airun_cuda::PinnedBuffer<f32>,
    /// The same for the drafts in hand, by draft.
    proposals: Vec<Vec<(u32, f32)>>,
}

/// How many of the head's best tokens a draft is drawn from. The sampler's cuts
/// rarely leave more; a token past them can still be sampled, not drafted.
const DRAFT_CANDIDATES: usize = 32;

/// How many tokens back a draft's penalties look at most; the sampler's may
/// look further, over words that were then likely enough not to matter.
const DRAFT_WINDOW: usize = 128;

impl DraftDraws {
    /// Where the uniforms and the recent tokens start in `params`.
    const UNIFORMS: usize = ops::DRAW_WORDS;

    fn window_at(&self) -> usize {
        Self::UNIFORMS + self.uniforms.len()
    }

    /// Writes `recent`, for the drafts asked for from here on.
    fn note_recent(&mut self) {
        let (at, n) = (self.window_at(), self.recent.len());
        let from = n.saturating_sub(DRAFT_WINDOW);
        let h = self.params_host.as_mut_slice();
        h[Self::UNIFORMS - 1] = (n - from) as f32;
        for (to, &t) in h[at..].iter_mut().zip(&self.recent[from..]) {
            *to = f32::from_bits(t);
        }
    }
}

/// AIRUN_DRAFT_BEST=1: drafts are always the head's best token, whatever the
/// temperature.
fn draft_best_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_DRAFT_BEST").is_ok_and(|v| v.trim() != "0"))
}

/// AIRUN_NO_DRAFT_PENALTY=1: drafts are drawn without the sampler's repeat,
/// presence and frequency penalties, which then refuse more of them.
fn draft_penalty_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_DRAFT_PENALTY").is_ok_and(|v| v.trim() != "0"))
}

/// AIRUN_NO_EH_STREAMS=1: Qwen4's MTP head multiplies eh_proj by each
/// hyper-connection stream's input in turn instead of all of them at once.
fn eh_streams_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_EH_STREAMS").is_ok_and(|v| v.trim() != "0"))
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

/// The most rows an MTP head computes beyond its caches in one pass: those of
/// a verify, of one conversation or of several. Its GPU's scratch has no more
/// when it runs no layers.
pub(super) const HEAD_ROWS: usize = 256;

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
    /// In the place of the last piece of the shards that look at their part of
    /// the head's rows first, the layers' and the other: every logit
    /// (head_share.rs).
    whole: [Option<airun_cuda::Graph>; 2],
    tokens: airun_cuda::PinnedBuffer<i32>,
    positions: airun_cuda::PinnedBuffer<i32>,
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

/// A step's first draft, captured, and its pinned inputs.
pub(super) struct AdvanceGraph {
    graph: Option<airun_cuda::Graph>,
    tokens: airun_cuda::PinnedBuffer<i32>,
    positions: airun_cuda::PinnedBuffer<i32>,
}

/// Where a pass of the head finds its tokens and the hidden rows they pair with.
#[derive(Clone, Copy)]
struct HeadInput {
    tokens: *const std::ffi::c_void,
    hidden: *const std::ffi::c_void,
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
            st.verify_partial = if st.layers.is_empty() { None } else {
                Some(DeviceBuffer::new(dev, rows * cfg.n_head * ops::attention_splits(self.ctx) * (cfg.head_dim + 2))?)
            };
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

        for si in 0..self.states.len() {
            self.states[si].late = self.late_states(si)?;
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
                qsa: QsaCache::zeroed(&cfg, cfg.n_run_layers(), self.ctx, b, dev, &st.stream)?,
            },
            h: DeviceBuffer::new(dev, b * cfg.head_width())?,
            e: DeviceBuffer::new(dev, b * cfg.n_embd)?,
            cat: DeviceBuffer::new(dev, b * 2 * cfg.n_embd)?,
            pending: DeviceBuffer::zeroed(dev, cfg.head_width(), &st.stream)?,
            logits: DeviceBuffer::new(dev, rows * cfg.vocab_size)?,
            picks: DeviceBuffer::new(dev, rows)?,
            picks_host: airun_cuda::PinnedBuffer::new(rows)?,
            scratch: DeviceBuffer::new(dev, ops::ARGMAX_SCRATCH)?,
            cands_wanted: false,
            whole_wanted: false,
            cands_rows: 0,
            merged: None,
            draw: {
                let base = draft_vocab(cfg.vocab_size, true);
                let n = (base + draft_extra_rows().min(cfg.vocab_size - base)).max(draft_vocab(cfg.vocab_size, false));
                match ops::topk_scratch(1, n, DRAFT_CANDIDATES) {
                    Some(f) => Some(DraftDraws {
                        params: DeviceBuffer::new(dev, ops::DRAW_WORDS + rows + DRAFT_WINDOW)?,
                        params_host: airun_cuda::PinnedBuffer::new(ops::DRAW_WORDS + rows + DRAFT_WINDOW)?,
                        uniforms: vec![0.0; rows],
                        recent: Vec::new(),
                        scratch: DeviceBuffer::new(dev, f)?,
                        from: DeviceBuffer::new(dev, rows * 3 * DRAFT_CANDIDATES)?,
                        from_host: airun_cuda::PinnedBuffer::new(rows * 3 * DRAFT_CANDIDATES)?,
                        proposals: vec![Vec::new(); rows],
                    }),
                    None => None,
                }
            },
            topk: match ops::topk_scratch(rows, cfg.vocab_size, crate::sample::SPARSE_CANDIDATES) {
                Some(f) => Some((DeviceBuffer::new(dev, 2 * rows * crate::sample::SPARSE_CANDIDATES)?,
                    DeviceBuffer::new(dev, f)?,
                    airun_cuda::PinnedBuffer::new(2 * rows * crate::sample::SPARSE_CANDIDATES)?)),
                None => None,
            },
            synced: false,
            lag: 0,
            behind: DeviceBuffer::new(dev, HEAD_LAG * cfg.head_width())?,
            vgraphs: Vec::new(),
            mgraph: None,
            agraphs: Vec::new(),
            dgraphs: Vec::new(),
            captured: false,
            pacer: DraftPacer::new(),
            sure: vec![1.0; rows],
            cgraphs: Vec::new(),
            rows_cgraphs: Vec::new(),
            words: None,
            rows_hsel: DeviceBuffer::new(dev, self.slots.len().max(1) * cfg.head_width())?,
            rows_osel: DeviceBuffer::new(dev, self.slots.len().max(1) * cfg.n_embd)?,
            rows_logits: DeviceBuffer::new(dev, self.slots.len().max(1) * draft_vocab(cfg.vocab_size, false))?,
            rows_picks: DeviceBuffer::new(dev, self.slots.len().max(1) * rows)?,
            rows_picks_host: airun_cuda::PinnedBuffer::new(self.slots.len().max(1) * rows)?,
        });
        for s in 0..self.slots.len() {
            self.slots[s].head = None;
        }
        self.ensure_heads()?;
        self.draft_words_init()?;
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
                    qsa: QsaCache::zeroed(cfg, cfg.n_run_layers(), self.ctx, self.max_batch, st.device, &st.stream)?,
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
            for part in group.chunks((self.max_batch.min(HEAD_ROWS) / t).max(1)) {
                self.spec_init()?;
                self.scratch_guard(part.len() * t)?;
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
        if rows * (k + 1) > self.max_batch.min(HEAD_ROWS) { 0 } else { k }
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
        self.mtp_queue(&ids, &pos, Rows::None)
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
        self.loan_guard(self.n_past + t, n)?;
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
        let graphed = !graphs_disabled() && !mixed_graphs_disabled() && !self.mixed_graph_off && self.pool_captures(n)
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
        self.experts_ok()?;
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
        let row = d * std::mem::size_of::<f32>();
        if cfg.hc.is_some() {
            // Qwen4's head block, its attention against each row's slot head
            // cache (self.mixed_head); the output rows in xb, the streams the
            // next draft reads in x.
            self.mtp_hc_block(si, sp.h.as_ptr(), n, Rows::All)?;
        } else {
            ops::rmsnorm(sp.e.as_mut_ptr(), sp.e.as_ptr(), mtp.enorm.as_ptr(), d, n, cfg.rms_eps, stream)?;
            ops::rmsnorm(st.xb2.as_mut_ptr(), sp.h.as_ptr(), mtp.hnorm.as_ptr(), d, n, cfg.rms_eps, stream)?;
            ops::copy_2d(sp.cat.as_mut_ptr(), 2 * row, sp.e.as_ptr(), row, row, n, stream)?;
            ops::copy_2d(sp.cat.offset_ptr(d), 2 * row, st.xb2.as_ptr(), row, row, n, stream)?;
            matvec(&mtp.eh_proj, &sp.cat, &st.x, n, &st.q8act, stream)?;
            self.run_block(si, &mtp.layer, &sp.kv, None, Rows::All, cfg.n_run_layers(), n, cfg, true, None)?;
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
        let vocab = draft_vocab(cfg.vocab_size, false);
        // Several rows on the integer kernels, which read the head once for
        // all of them (the f32 one reads it once a row). In passes of 8, the
        // most the few-token kernels take. Not matvec(): the draft scores only
        // the head's first rows. Their global scale stays out: it does not
        // move the argmax.
        const AT_ONCE: usize = 8;
        let int8 = r > 1 && takes_q8(out_w, r.min(AT_ONCE));
        if int8 {
            let q8 = &st.q8act;
            q8.forget();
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
    /// rows already in `spec.h`. Leaves the last token's output in row 0 of xb
    /// of the output device (and of x, [`Self::hidden_rows`]) and returns the
    /// token drafted after it, the step's draft `draft` ([`Self::set_draw`]).
    fn mtp_run(&mut self, tokens: &[u32], pos0: usize, draft: usize) -> Result<u32> {
        if let Some(w) = self.spec.as_mut().and_then(|sp| sp.draw.as_mut()) {
            w.params_host.as_mut_slice()[DraftDraws::UNIFORMS] = w.uniforms[draft];
            w.note_recent();
        }
        let pick = if tokens.len() == 1 && !graphs_disabled() && !self.uploads_experts() {
            self.mtp_run_graphed(tokens[0], pos0)?
        } else {
            let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let pos: Vec<i32> = (0..tokens.len()).map(|i| (pos0 + i) as i32).collect();
            self.mtp_queue(&ids, &pos, Rows::Last)?;
            let st = self.states.last().expect("a runtime has at least one device");
            st.stream.synchronize()?;
            self.sp().picks_host.as_slice()[0] as u32
        };
        self.keep_proposal(0, draft);
        if let Some(w) = self.spec.as_mut().and_then(|sp| sp.draw.as_mut()) {
            w.recent.push(pick);
        }
        Ok(pick)
    }

    /// How the next step's drafts are drawn: as `sampler` would after the text
    /// `hist` and `then`, with a random number of its own for each.
    fn set_draw(&mut self, sampler: &mut crate::sample::Sampler, hist: &[u32], then: &[u32]) {
        let k = self.draft;
        let Some(w) = self.spec.as_mut().and_then(|sp| sp.draw.as_mut()) else { return };
        let mut d = sampler.draft_draw();
        if draft_best_only() {
            d = crate::sample::DraftDraw { inv_temperature: 0.0, top_p: 1.0, min_p: 0.0, top_k: 1, ..d };
        }
        d.last_n = if draft_penalty_off() { 0 } else { d.last_n.min(DRAFT_WINDOW) };
        if d.inv_temperature > 0.0 {
            sampler.uniforms(&mut w.uniforms[..k]);
        }
        let h = w.params_host.as_mut_slice();
        h[..8].copy_from_slice(&[d.inv_temperature, d.top_p, d.min_p, d.top_k as f32, d.repeat, d.presence, d.frequency,
            d.last_n as f32]);
        h[DraftDraws::UNIFORMS..][..k].copy_from_slice(&w.uniforms[..k]);
        w.recent.clear();
        let old = d.last_n.saturating_sub(then.len()).min(hist.len());
        w.recent.extend(hist[hist.len() - old..].iter().chain(then));
        w.note_recent();
    }

    /// Draft `draft` was drawn from what the last pass of the head copied out
    /// at `at`.
    fn keep_proposal(&mut self, at: usize, draft: usize) {
        let Some(sp) = self.spec.as_mut() else { return };
        let Some(w) = sp.draw.as_mut() else { return };
        const C: usize = DRAFT_CANDIDATES;
        let from = &w.from_host.as_slice()[at * 3 * C..(at + 1) * 3 * C];
        let (q, ids, own) = (&from[..C], &from[C..2 * C], &from[2 * C..]);
        let p = &mut w.proposals[draft];
        p.clear();
        p.extend(ids.iter().zip(q).filter(|x| *x.1 > 0.0).map(|(t, &q)| (t.to_bits(), q)));
        let pick = sp.picks_host.as_slice()[at] as u32;
        sp.sure[draft] = p.iter().position(|x| x.0 == pick).map_or(0.0, |j| own[j]);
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
            let queued = self.mtp_queue(mg.tokens.as_slice(), mg.positions.as_slice(), Rows::Last);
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
    /// `spec.h`, and the last row's draft on its way to `picks_host[0]`, unless
    /// `rows` asks for no output.
    fn mtp_queue(&mut self, ids: &[i32], pos: &[i32], rows: Rows) -> Result<()> {
        if rows == Rows::None {
            self.scratch_guard(ids.len())?;
        }
        {
            let st = self.states.last().expect("a runtime has at least one device");
            device::set_device(st.device)?;
            st.tokens.copy_from_host_at(0, ids, &st.stream)?;
            st.positions.copy_from_host_at(0, pos, &st.stream)?;
        }
        let input = self.head_input();
        if rows == Rows::None {
            return self.mtp_body(input, ids.len(), 0, rows);
        }
        self.stage_draw()?;
        self.mtp_body(input, ids.len(), 0, rows)?;
        self.post_draft(0, false)
    }

    /// The head's input as [`Self::stage_h`] and the uploads leave it.
    fn head_input(&self) -> HeadInput {
        let st = self.states.last().expect("a runtime has at least one device");
        HeadInput { tokens: st.tokens.as_ptr(), hidden: self.sp().h.as_ptr() }
    }

    /// Queues the copy of what a step's drafts are drawn with to the head's GPU.
    fn stage_draw(&self) -> Result<()> {
        let st = self.states.last().expect("a runtime has at least one device");
        let Some(w) = self.sp().draw.as_ref() else { return Ok(()) };
        let n = w.params.len();
        Ok(ops::copy_words(w.params.as_mut_ptr(), n, w.params_host.device_ptr(st.device)?, n, n, 1, &st.stream)?)
    }

    /// Draft `i` and what it was drawn from to the host ([`Self::wait_pick`]);
    /// `next`: the head's next token sits one position further.
    fn post_draft(&self, i: usize, next: bool) -> Result<()> {
        let st = self.states.last().expect("a runtime has at least one device");
        let sp = self.sp();
        let (to, from, n) = match sp.draw.as_ref() {
            Some(w) => {
                let n = 3 * DRAFT_CANDIDATES;
                // SAFETY: draft i's part of the buffer.
                let to = unsafe { w.from_host.device_ptr(st.device)?.cast::<f32>().add(i * n) };
                (to.cast_mut().cast(), w.from.offset_ptr(i * n).cast_const(), n)
            }
            None => (std::ptr::null_mut(), std::ptr::null(), 0),
        };
        // SAFETY: slot i of the pinned picks.
        let pick = unsafe { sp.picks_host.device_ptr(st.device)?.cast::<i32>().add(i) };
        let position = if next { st.positions.as_mut_ptr() } else { std::ptr::null_mut() };
        Ok(ops::draft_post(to, from, n, pick.cast_mut().cast(), sp.picks.offset_ptr(i), position, &st.stream)?)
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
        let r = self.mtp_queue(&ids, &pos, Rows::None);
        self.head_embeds = false;
        self.image_rows = None;
        r
    }

    /// The head over the `n` tokens and positions already on the output
    /// device, reading `spec.h`: every token's keys and values and, unless
    /// `rows` is None, the last one's output (in row 0 of xb, its hidden in
    /// [`Self::hidden_rows`]) and its draft in `picks[slot]`.
    ///
    /// The other tokens' outputs are nobody's input: computed all the same,
    /// they made a step's first draft ~40% slower than the next ones
    /// (Qwen4 Flash-Next, 3 tokens), and a prompt's head pass attend densely
    /// over the whole context for nothing.
    fn mtp_body(&self, input: HeadInput, n: usize, slot: usize, rows: Rows) -> Result<()> {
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
                input.tokens, n, d, embd.row_bytes, embd.rows, stream)?;
        }
        if !self.head_embeds && embd.global_scale != 1.0 {
            ops::scale(sp.e.as_mut_ptr(), embd.global_scale, n * d, stream)?;
        }
        if cfg.hc.is_some() {
            self.mtp_hc_block(si, input.hidden, n, rows)?;
        } else {
            ops::rmsnorm(sp.e.as_mut_ptr(), sp.e.as_ptr(), mtp.enorm.as_ptr(), d, n, cfg.rms_eps, stream)?;
            ops::rmsnorm(st.xb2.as_mut_ptr(), input.hidden, mtp.hnorm.as_ptr(), d, n, cfg.rms_eps, stream)?;
            let row = d * std::mem::size_of::<f32>();
            ops::copy_2d(sp.cat.as_mut_ptr(), 2 * row, sp.e.as_ptr(), row, row, n, stream)?;
            ops::copy_2d(sp.cat.offset_ptr(d), 2 * row, st.xb2.as_ptr(), row, row, n, stream)?;
            matvec(&mtp.eh_proj, &sp.cat, &st.x, n, &st.q8act, stream)?;

            self.run_block(si, &mtp.layer, &sp.kv, None, rows, cfg.n_run_layers(), n, cfg, true, None)?;
            if rows != Rows::None {
                ops::rmsnorm(st.xb.as_mut_ptr(), st.x.as_ptr(), mtp.head_norm.as_ptr(), d,
                    if rows == Rows::All { n } else { 1 }, cfg.rms_eps, stream)?;
            }
        }
        if rows == Rows::None {
            return Ok(());
        }

        // The draft picks among the first rows of the output head only (see
        // draft_vocab) and the extra rows after them; the verify still scores
        // the whole vocabulary.
        let out_w = self.model.output_tensor();
        let vocab = draft_vocab(cfg.vocab_size, sp.words.is_some());
        let (mut e, mut map) = (0, std::ptr::null());
        let mut parts = vec![(out_w.ptr(), sp.logits.as_mut_ptr(), vocab)];
        if let Some(x) = sp.words.as_ref() {
            (e, map) = (x.tokens().len(), x.map());
            parts.push((x.rows(), sp.logits.offset_ptr(vocab), e));
        }
        let (ptrs, sizes) = (parts.iter().map(|p| p.0).collect::<Vec<_>>(), parts.iter().map(|p| p.2).collect::<Vec<_>>());
        // The last mix left the row's Q8 blocks.
        let blocks = st.q8act.mixed.get().then(|| st.q8act.buf.as_ptr().cast());
        let looked = match (blocks, sp.words.as_ref()) {
            (Some(xq), Some(x)) => x.best(xq, d, 1, &sp.logits, stream)?,
            _ => false,
        };
        let together = blocks.filter(|&xq| out_w.kernel_type() == ops::Q6_K
            && ops::matvec_q6k_group_takes(&ptrs, &sizes, xq, d, 1, out_w.row_bytes));
        match together {
            _ if looked => {}
            Some(xq) => ops::matvec_q6k_group(&ptrs, &parts.iter().map(|p| p.1).collect::<Vec<_>>(), &sizes,
                &vec![0; parts.len()], 0, xq, d, 1, out_w.row_bytes, stream)?,
            None => for &(w, out, n) in &parts {
                ops::matvec(out_w.kernel_type(), w, st.xb.as_ptr(), out, d, n, 1, out_w.row_bytes, stream)?;
            },
        }
        let pick = sp.picks.offset_ptr(slot);
        if let Some(w) = sp.draw.as_ref() {
            ops::draft_draw(sp.logits.as_ptr(), vocab + e, DRAFT_CANDIDATES, w.params.as_ptr(),
                w.params.offset_ptr(DraftDraws::UNIFORMS + slot), w.params.offset_ptr(w.window_at()), slot, map, vocab,
                pick, w.from.offset_ptr(slot * 3 * DRAFT_CANDIDATES), w.scratch.as_mut_ptr(), stream)?;
        } else if e > 0 {
            ops::argmax_map(sp.logits.as_ptr(), vocab + e, pick, sp.scratch.as_mut_ptr(), map, vocab, stream)?;
        } else {
            ops::argmax(sp.logits.as_ptr(), vocab, pick, sp.scratch.as_mut_ptr(), std::ptr::null_mut(), stream)?;
        }
        Ok(())
    }

    /// Qwen4's head block (qwen4exp) over the embeddings in `e`: every stream s
    /// of the head's residual is `eh_proj [enorm(e) | hnorm(h)_s]`, hnorm one
    /// RMS over all the streams of h (vLLM's qwen4_exp MTP;
    /// `AIRUN_MTP_HNORM_STREAM=1` norms each stream alone, as llama.cpp's graph
    /// does); then the block with its mixes, then the head's own final mix into
    /// xb. The block's streams stay in x: the next draft step's hidden.
    fn mtp_hc_block(&self, si: usize, hidden: *const std::ffi::c_void, n: usize, rows: Rows) -> Result<()> {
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
        let together = n * count <= self.max_batch && !eh_streams_disabled();
        let fused = together && !hc_fused_disabled() && !on_cpu(&mtp.eh_proj) && takes_q8(&mtp.eh_proj, n * count)
            && !fp4_prefill(&mtp.eh_proj, n * count, &st.q8act)
            && hc::mix_takes(d, cfg.hc.as_ref().map_or(0, |h| h.low_rank), 1, [mtp.enorm.as_ptr(), mtp.hnorm.as_ptr()]);
        if !fused {
            ops::rmsnorm(sp.e.as_mut_ptr(), sp.e.as_ptr(), mtp.enorm.as_ptr(), d, n, cfg.rms_eps, stream)?;
            if per_stream {
                hc::rmsnorm_grouped(hs.xn.as_mut_ptr(), hidden, mtp.hnorm.as_ptr(), d, n * count, count,
                    cfg.rms_eps, stream)?;
            } else {
                ops::rmsnorm(hs.xn.as_mut_ptr(), hidden, mtp.hnorm.as_ptr(), hw, n, cfg.rms_eps, stream)?;
            }
        }
        let (row, hrow) = (d * std::mem::size_of::<f32>(), hw * std::mem::size_of::<f32>());
        if fused {
            // As below, the norms, the copies and the quantized rows of cat in
            // one launch.
            st.q8act.forget();
            hc::head_input(st.q8act.buf.as_mut_ptr().cast(), sp.e.as_ptr(), mtp.enorm.as_ptr(), hidden,
                mtp.hnorm.as_ptr(), n, d, cfg.rms_eps, !per_stream, stream)?;
            st.q8act.valid.set(true);
            matvec_reuse(&mtp.eh_proj, &sp.cat, &st.x, n * count, &st.q8act, stream)?;
        } else if together {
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
        self.run_block_hc(si, &mtp.layer, &sp.kv, None, rows, cfg.n_run_layers(), n, cfg)?;
        match rows {
            Rows::All => self.hc_mix(si, head, false, n, cfg).map(|_| ()),
            Rows::Last => self.hc_mix(si, head, false, 1, cfg).map(|_| ()),
            Rows::None => Ok(()),
        }
    }

    /// Everything between two verifies: pushes the m tokens into the delta-net
    /// states, feeds the head the verify's rows, and drafts, `room` tokens at
    /// most, for as long as one more pays (draft_pace.rs). `toks` are the m
    /// tokens after the verify's first, `pos0` the position of the first.
    ///
    /// Captured graphs, one per accepted count for the step's first draft and
    /// one for each later one: a draft reads its token and its hidden on the
    /// device, where the one before left them, and lands in host memory
    /// ([`Self::wait_pick`]), where the next is decided.
    fn advance_graphed(&mut self, toks: &[u32], pos0: usize, prev: u32, room: usize) -> Result<Vec<u32>> {
        let mut next = self.advance_launch(toks, pos0, prev, room)?;
        self.commit_graphed(toks.len(), 0..self.states.len() - 1)?;
        self.launch_moves()?;
        while next.open {
            let d = self.wait_pick(next.drafts.len())?;
            self.take_draft(&mut next, d)?;
        }
        self.commit_graphed(toks.len(), self.states.len() - 1..self.states.len())?;
        Ok(next.drafts)
    }

    /// Starts a step's first draft; [`Self::take_draft`] goes on from there.
    fn advance_launch(&mut self, toks: &[u32], pos0: usize, prev: u32, room: usize) -> Result<NextDrafts> {
        let m = toks.len();
        self.spec.as_mut().expect("set up by spec_init").picks_host.as_mut_slice()[..room].fill(-1);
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
                positions: airun_cuda::PinnedBuffer::new(m)?,
            },
        };
        for (i, &t) in toks.iter().enumerate() {
            g.tokens.as_mut_slice()[i] = t as i32;
            g.positions.as_mut_slice()[i] = (pos0 + i) as i32;
        }
        // The drafts run on the output device, where the head lives. The
        // commit touches every device and the drafts do not read it: the
        // other devices run it beside them, the output device behind them (no
        // wait: each stream orders it before its next pass). Queued first it
        // held the drafts back, ~0.15-0.25 ms a step over two GPUs.
        let si = self.states.len() - 1;
        let dev = self.states[si].device;
        device::set_device(dev)?;
        let built = if g.graph.is_none() {
            // SAFETY of the capture: everything queued lives in `self` or `g`,
            // and `g` goes back into `self.spec` below.
            let (toks, positions) = (g.tokens.device_ptr(dev)?, g.positions.device_ptr(dev)?);
            self.capture_draft(|rt| rt.queue_advance(m, toks, positions)).map(|gr| g.graph = Some(gr))
        } else {
            Ok(())
        };
        let launched = built.and_then(|_| {
            Ok(g.graph.as_ref().expect("graph was just built").launch(&self.states[si].stream)?)
        });
        self.spec.as_mut().expect("set up by spec_init").agraphs[m - 1] = Some(g);
        launched?;
        Ok(NextDrafts {
            drafts: Vec::with_capacity(room),
            open: true,
            room,
            chance: 1.0,
            known: self.ple_ahead().then(|| self.ple_ask_known(prev, toks)),
        })
    }

    /// Draft `d` has landed: asks for another if that pays.
    fn take_draft(&mut self, next: &mut NextDrafts, d: u32) -> Result<()> {
        let i = next.drafts.len();
        next.drafts.push(d);
        self.keep_proposal(i, i);
        next.open = self.worth_another(&mut next.chance, i) && next.drafts.len() < next.room;
        if next.open {
            self.launch_draft(i + 1)?;
            // The rows of the last draft, and those the verify still lacks,
            // are read beside its first layer.
            if let Some((before, ids)) = next.known.as_mut() {
                ids.push(d as i32);
                self.ple_ask(before, ids, i + 1);
                self.ple_fill_after(before, &ids[..=i])?;
            }
        }
        Ok(())
    }

    /// Captures what `queue` puts on the output device's stream.
    fn capture_draft(&mut self, queue: impl FnOnce(&mut Self) -> Result<()>) -> Result<airun_cuda::Graph> {
        let si = self.states.len() - 1;
        self.spec.as_mut().expect("set up by spec_init").captured = true;
        airun_cuda::Graph::begin_capture(&self.states[si].stream)?;
        let queued = queue(self);
        let ended = airun_cuda::Graph::end_capture(&self.states[si].stream);
        queued?;
        Ok(ended?)
    }

    /// Launches draft `i` >= 1 of a step, one row of the head behind draft
    /// `i - 1`.
    fn launch_draft(&mut self, i: usize) -> Result<()> {
        let si = self.states.len() - 1;
        device::set_device(self.states[si].device)?;
        let slot = self.sp().dgraphs.get(i - 1).is_some_and(|g| g.is_some());
        if !slot {
            // SAFETY of the capture: everything queued lives in `self`; what
            // moves or changes it drops the graphs.
            let g = self.capture_draft(|rt| rt.queue_draft(i))?;
            let sp = self.spec.as_mut().expect("set up by spec_init");
            if sp.dgraphs.len() < i {
                sp.dgraphs.resize_with(i, || None);
            }
            sp.dgraphs[i - 1] = Some(g);
        }
        let g = self.sp().dgraphs[i - 1].as_ref().expect("captured above");
        Ok(g.launch(&self.states[si].stream)?)
    }

    /// Whether another draft pays after draft `i`; `chance`: that all of them
    /// are taken, up to the one before it when called, up to it after.
    fn worth_another(&self, chance: &mut f64, i: usize) -> bool {
        let sp = self.sp();
        let sure = sp.sure[i];
        *chance *= sp.pacer.chance(sure);
        sp.pacer.more(*chance, sure)
    }

    /// Whether the drafting step reads the next verify's PLE rows ahead
    /// ([`Self::advance_graphed`]); AIRUN_NO_PLE_AHEAD=1 leaves them all to the verify.
    fn ple_ahead(&self) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var("AIRUN_NO_PLE_AHEAD").is_ok_and(|v| v.trim() != "0"));
        !off && self.model.ple_table.is_some() && self.mixed.is_none()
    }

    /// Has the next verify's PLE rows read while the head drafts: the main
    /// model's token's at once, each draft's as it lands
    /// ([`Self::advance_graphed`]). The table's rows are asked for and staged
    /// later, so neither the host nor the drafts wait for the drive (~0.7 ms
    /// for a token's 16 rows on a SATA SSD, about a draft's time); the verify
    /// stages what is left, the last draft's, beside its first layer. `prev`
    /// and `toks` are the step's committed tokens. Returns the tokens before
    /// the verify's first, and that one.
    fn ple_ask_known(&self, prev: u32, toks: &[u32]) -> (Vec<u32>, Vec<i32>) {
        let m = toks.len();
        let mut before = Vec::with_capacity(m);
        before.push(prev);
        before.extend_from_slice(&toks[..m - 1]);
        let ids = vec![toks[m - 1] as i32];
        self.ple_ask(&before, &ids, 0);
        (before, ids)
    }

    /// Draft `i`, once its graph has put it into `picks_host`.
    fn wait_pick(&self, i: usize) -> Result<u32> {
        let st = self.states.last().expect("a runtime has at least one device");
        let mut spins = 0u32;
        loop {
            if let Some(pick) = self.pick_landed(i) {
                return Ok(pick);
            }
            spins += 1;
            // A graph that failed never writes it; the query says why.
            if spins % 4096 == 0 && st.stream.query()? && self.pick_landed(i).is_none() {
                return Err(CoreError::Other("a draft of the MTP head never arrived; AIRUN_NO_GRAPH=1 runs \
                    without captured graphs, --draft 0 without drafts".into()));
            }
            std::hint::spin_loop();
        }
    }

    /// Draft `i` of the step, once it is in RAM.
    fn pick_landed(&self, i: usize) -> Option<u32> {
        // SAFETY: a slot of the live pinned picks, written by the graph.
        let pick = unsafe { std::ptr::read_volatile(&self.sp().picks_host.as_slice()[i]) };
        // What it was drawn from was written before it.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        (pick >= 0).then_some(pick as u32)
    }

    /// A step's first draft on the output device's stream. `toks` and
    /// `positions`: the m rows' in mapped memory.
    fn queue_advance(&mut self, m: usize, toks: *const std::ffi::c_void, positions: *const std::ffi::c_void) -> Result<()> {
        let st = self.states.last().expect("a runtime has at least one device");
        self.save_pending(m - 1)?;
        for (to, from) in [(&st.tokens, toks), (&st.positions, positions)] {
            ops::copy_words(to.as_mut_ptr(), m, from, m, m, 1, &st.stream)?;
        }
        self.stage_draw()?;
        self.queue_draft_rows(HeadInput { tokens: st.tokens.as_ptr(), hidden: self.hidden_rows(st).0.as_ptr() }, m, 0)
    }

    /// Draft `i` >= 1 of a step: the token before it is its own input, the
    /// hidden the head left there too.
    fn queue_draft(&mut self, i: usize) -> Result<()> {
        let st = self.states.last().expect("a runtime has at least one device");
        self.queue_draft_rows(HeadInput { tokens: self.sp().picks.offset_ptr(i - 1), hidden: self.hidden_rows(st).0.as_ptr() }, 1, i)
    }

    /// The head over `n` rows and its draft `slot` on its way to the host. The
    /// hidden rows are read where they were left: the head's norm takes them
    /// before anything else writes there.
    fn queue_draft_rows(&self, input: HeadInput, n: usize, slot: usize) -> Result<()> {
        self.mtp_body(input, n, slot, Rows::Last)?;
        // The head's last position, by now in front, goes on to the next.
        self.post_draft(slot, true)
    }

    /// Queues the selection of the last verify's candidates and their copy to
    /// the host ([`Self::verify_candidates`]); whether it can.
    fn queue_candidates(&mut self, n: usize) -> Result<bool> {
        let vocab = self.model.config.vocab_size;
        let k = crate::sample::SPARSE_CANDIDATES;
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        let sp = self.spec.as_mut().expect("set up by spec_init");
        let Some((out, scratch, host)) = sp.topk.as_mut() else { return Ok(false) };
        ops::topk_rows(sp.logits.as_ptr(), n, vocab, k, out.as_mut_ptr(), scratch.as_mut_ptr(), &st.stream)?;
        out.copy_to_host(&mut host.as_mut_slice()[..2 * n * k], &st.stream)?;
        Ok(true)
    }

    /// The best [`crate::sample::SPARSE_CANDIDATES`] logits of each of the
    /// last verify's `n` rows, best first: (token, logit) per row, padded
    /// with (vocab, -inf). None when the kernel cannot take this vocabulary
    /// or AIRUN_NO_SPARSE_SAMPLING=1.
    fn verify_candidates(&mut self, n: usize) -> Result<Option<Vec<(u32, f32)>>> {
        if sparse_off() {
            return Ok(None);
        }
        if let Some(c) = &self.sp().merged {
            return Ok(Some(c.clone()));
        }
        let k = crate::sample::SPARSE_CANDIDATES;
        // Usually here already, with the verify's picks.
        if std::mem::take(&mut self.spec.as_mut().expect("set up by spec_init").cands_rows) != n {
            if !self.queue_candidates(n)? {
                return Ok(None);
            }
            self.states.last().expect("a runtime has at least one device").stream.synchronize()?;
        }
        let h = self.sp().topk.as_ref().expect("queue_candidates used it").2.as_slice();
        Ok(Some((0..n * k).map(|i| (h[n * k + i].to_bits(), h[i])).collect()))
    }

    /// Every row of the last verify's logits, to the host.
    fn verify_logits(&self, n: usize, dst: &mut Vec<f32>) -> Result<()> {
        let vocab = self.model.config.vocab_size;
        dst.resize(n * vocab, 0.0);
        let st = self.states.last().expect("a runtime has at least one device");
        if let Some(h) = self.head_share.as_ref().filter(|_| self.sp().merged.is_some()) {
            self.head_share_restore(n)?;
            self.head_share_whole(n)?;
            let home = &self.states[h.shard()];
            for (r, row) in dst.chunks_exact_mut(vocab).enumerate().take(n) {
                let (low, high) = row.split_at_mut(h.split);
                h.logits_to_host(r, high, &home.stream)?;
                device::set_device(st.device)?;
                h.rest_to_host(&self.sp().logits, r, low, &st.stream)?;
            }
            home.stream.synchronize()?;
            st.stream.synchronize()?;
            return Ok(());
        }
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
        let picks = sp.picks_host.as_slice()[..n].iter().map(|&t| t as u32).collect();
        self.experts_ok()?;
        Ok(picks)
    }

    /// Drafts up to `room` tokens starting from `first`, the pick of the
    /// head's row at `pos`, while one more pays: each further step pairs the
    /// previous step's hidden with its pick.
    fn mtp_chain(&mut self, first: u32, pos: usize, room: usize) -> Result<Vec<u32>> {
        let mut drafts = vec![first];
        let mut chance = 1.0;
        while self.worth_another(&mut chance, drafts.len() - 1) && drafts.len() < room {
            {
                let st = self.states.last().expect("a runtime has at least one device");
                let (src, d) = self.hidden_rows(st);
                let row = d * std::mem::size_of::<f32>();
                ops::copy_2d(self.sp().h.as_mut_ptr(), row, src.as_ptr(), row, row, 1, &st.stream)?;
            }
            let prev = *drafts.last().expect("drafts start with one token");
            let pick = self.mtp_run(&[prev], pos + drafts.len(), drafts.len())?;
            drafts.push(pick);
        }
        Ok(drafts)
    }

    /// Pushes the first `m` tokens of the last verify into every delta-net
    /// layer's convolution history and recurrent state, or, where the states
    /// take their updates late (delta_late.rs), counts them as accepted.
    fn commit(&self, m: usize) -> Result<()> {
        for si in 0..self.states.len() {
            self.commit_device(si, m)?;
            self.late_accepted(si, m)?;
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
        for si in shards.filter(|&si| !self.states[si].layers.is_empty()).collect::<Vec<_>>() {
            device::set_device(self.states[si].device)?;
            let which = 2 * (m - 1) + usize::from(self.late_on(si));
            let taken = {
                let sp = self.spec.as_mut().expect("set up by spec_init");
                if sp.cgraphs[si].len() <= which {
                    sp.cgraphs[si].resize_with(which + 1, || None);
                }
                sp.cgraphs[si][which].take()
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
            self.spec.as_mut().expect("set up by spec_init").cgraphs[si][which] = Some(g);
            launched?;
            self.late_accepted(si, m)?;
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
            if self.late_on(si) {
                return self.late_accept(si, m);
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

    /// Starts a verify: the main model over `tokens` from the current position,
    /// advancing nothing, and every row's greedy pick, which
    /// [`Self::verify_landed`] waits for. The hidden rows stay in xb of the
    /// output device until the next pass. False if it cannot run as graphs:
    /// nothing was started then, and [`Self::verify_queued`] does all of it.
    fn verify_launch(&mut self, tokens: &[u32]) -> Result<bool> {
        self.loan_guard(self.n_past + tokens.len(), tokens.len())?;
        let n = tokens.len();
        self.kick_cpu_experts(n);
        self.spec.as_mut().expect("set up by spec_init").merged = None;
        self.late_expect(n)?;
        let full = n > 1 && n <= self.draft + 1 && !graphs_disabled() && !self.uploads_experts();
        // Graphed, in pieces (AIRUN_NO_VERIFY_SHARD_GRAPHS=1 issues a verify
        // split across GPUs launch by launch).
        let graphed = full && self.pool_captures(n) && (self.states.len() == 1 || !shard_graphs_disabled());
        if graphed {
            let asks = self.index_ready(n)?;
            let launched = self.verify_shards(tokens, asks);
            self.index_queued();
            self.ple_queued();
            launched?;
        }
        Ok(graphed)
    }

    /// A verify launch by launch, once [`Self::verify_launch`] declined it.
    fn verify_queued(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let n = tokens.len();
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let positions: Vec<i32> = (0..n).map(|i| (self.n_past + i) as i32).collect();
        self.queue_verify(&ids, &positions)?;
        self.queue_picks(n)?;
        self.read_picks(n)
    }

    /// A verify as graphs: each shard's part of the pass (and the
    /// picks, on the last) replays in pieces, with the residual handed between
    /// shards as in decode. `asks`: as [`Self::index_ready`] said, which takes
    /// graphs of its own.
    fn verify_shards(&mut self, tokens: &[u32], asks: bool) -> Result<()> {
        let n = tokens.len();
        let which = 2 * (n - 1) + usize::from(asks);
        let shards = self.states.len();
        // The shard that scores part of the vocabulary, behind its layers.
        let share = self.shared_head(n).map(|h| h.shard());
        let whole = self.sp().whole_wanted && share.is_some();
        // A graph of its own only where the usual one leaves tokens out.
        let looks = self.shared_head(n).is_some_and(|h| h.looks(whole))
            || self.sp().words.as_ref().is_some_and(|x| x.looks());
        let whole = looks && whole;
        if share.is_some() {
            self.head_share_expect(whole)?;
        }
        let taken = {
            let sp = self.spec.as_mut().expect("set up by spec_init");
            if sp.vgraphs.len() <= which {
                sp.vgraphs.resize_with(which + 1, || None);
            }
            sp.vgraphs[which].take()
        };
        let mut vg = match taken {
            Some(vg) => vg,
            None => ShardedVerifyGraph {
                graphs: (0..shards).map(|_| Vec::new()).collect(),
                whole: [None, None],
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
        let mut result = self.pool_ready(n, true);
        // The first piece needs nothing of the pool's GPU, which has until the
        // n-gram layer to multiply its rows: where all is captured the layers'
        // GPU starts first.
        let all = vg.graphs.iter().enumerate()
            .all(|(si, g)| !g.is_empty() || whole && si > 0 && share == Some(si - 1) && vg.whole[1].is_some());
        let first = all && self.decode_pieces(0).first().is_some_and(|p| !p.ple);
        let mut ple_shared = !first && result.is_ok() && self.ple_expect(n)?;
        let mut unstaged = ple_shared;
        // Nothing on a GPU may wait for the host while it captures (pool_ready).
        if unstaged && !all {
            result = self.ple_fill(vg.tokens.as_slice());
            self.ple_staged();
            unstaged = false;
        }
        'shards: for si in 0..shards {
            if result.is_err() { break; }
            if si > 0 && share != Some(si - 1) {
                result = self.handoff(si, n);
                if result.is_err() { break; }
            }
            device::set_device(self.states[si].device)?;
            let pieces = self.decode_pieces(si);
            for pi in 0..pieces.len() + usize::from(share == Some(si)) {
                let piece = pieces.get(pi);
                let rest = piece.is_some_and(|p| p.output);
                let every = whole && (piece.is_none() || rest);
                let built = if every { vg.whole[usize::from(rest)].is_some() } else { vg.graphs[si].len() > pi };
                self.spec.as_mut().expect("set up by spec_init").captured |= !built;
                if share == Some(si) && pi + 1 == pieces.len() {
                    result = self.head_share_near();
                    if result.is_err() { break 'shards; }
                }
                let ple = piece.is_some_and(|p| p.ple);
                if !built {
                    // SAFETY of the capture: everything queued lives in `self`
                    // or `vg`, and `vg` goes back into `self.spec` below.
                    self.defer = true;
                    self.skip_logits = true;
                    airun_cuda::Graph::begin_capture(&self.states[si].stream)?;
                    let queued = match piece {
                        Some(piece) => self.queue_verify_piece(si, piece, share, vg.tokens.as_slice(), vg.positions.as_slice(),
                            pi + 1 == pieces.len(), every),
                        None => self.head_share_score(n, whole),
                    };
                    let ended = airun_cuda::Graph::end_capture(&self.states[si].stream);
                    self.defer = false;
                    self.skip_logits = false;
                    match queued.and_then(|_| Ok(ended?)) {
                        Ok(g) if every => vg.whole[usize::from(rest)] = Some(g),
                        Ok(g) => vg.graphs[si].push(g),
                        Err(e) => {
                            vg.graphs[si].clear();
                            result = Err(e);
                            break 'shards;
                        }
                    }
                } else if ple && !ple_shared {
                    // A replay only uploads the PLE rows from the pinned
                    // staging: they are hashed and read here, while the
                    // pieces before this one run.
                    result = self.ple_fill(vg.tokens.as_slice());
                    if result.is_err() { break 'shards; }
                }
                if si == 0 && piece.is_some_and(|p| self.pool_rest_at(p)) {
                    result = self.pool_start(n, true, true);
                    if result.is_err() { break 'shards; }
                }
                let graph = if every { vg.whole[usize::from(rest)].as_ref() } else { vg.graphs[si].get(pi) };
                let graph = graph.ok_or_else(|| CoreError::Other("a verify without its graph; this is a bug".into()));
                result = graph.and_then(|g| Ok(g.launch(&self.states[si].stream)?));
                if result.is_err() { break 'shards; }
                // The pool has until the first layer routes.
                if si == 0 && pi == 0 {
                    if first {
                        match self.ple_expect(n) {
                            Ok(shared) => (ple_shared, unstaged) = (shared, shared),
                            Err(e) => {
                                result = Err(e);
                                break 'shards;
                            }
                        }
                    }
                    result = self.pool_launch(n, false, true);
                    if result.is_err() { break 'shards; }
                }
                // The rows of the last draft are read now that both GPUs are
                // at work: they are multiplied while the layers before the
                // PLE layer run.
                if ple && unstaged {
                    result = self.ple_fill(vg.tokens.as_slice());
                    self.ple_staged();
                    unstaged = false;
                    if result.is_err() { break 'shards; }
                }
            }
        }
        if unstaged {
            self.ple_staged();
        }
        self.spec.as_mut().expect("set up by spec_init").vgraphs[which] = Some(vg);
        result?;
        // The host only waits from here on.
        self.choose_moves()
    }

    /// Waits until the head's candidates of the verify started last are in RAM:
    /// the layers' GPU's (`here`), or those of the other.
    fn head_landed(&self, here: bool) -> Result<()> {
        let Some(h) = self.head_share.as_ref() else { return Ok(()) };
        let mut spins = 0u32;
        while !h.has_landed(here) {
            spins += 1;
            if spins % 4096 == 0 && self.states[h.shard() + usize::from(!here)].stream.query()? && !h.has_landed(here) {
                return Err(CoreError::Other("the scores of a verify never arrived; AIRUN_NO_HEAD_SHARE=1 leaves the \
                    output matrix to one GPU, AIRUN_NO_GRAPH=1 runs without captured graphs".into()));
            }
            std::hint::spin_loop();
        }
        if h.gave_up() {
            let (home, out) = (self.states[h.shard()].device, self.states[h.shard() + 1].device);
            return Err(CoreError::Other(format!("GPU {home} did not hand GPU {out} the last rows of a verify in time; \
                repeat the request, and if it happens again AIRUN_NO_HEAD_SHARE=1 leaves the output matrix to GPU {out}")));
        }
        Ok(())
    }

    /// Whether a verify of `n` tokens, started by [`Self::verify_launch`],
    /// tells its most likely picks ahead of the certain ones
    /// ([`Self::head_preview`]).
    fn previews(&self, n: usize) -> bool {
        self.shared_head(n).is_some_and(|h| h.previews())
    }

    /// The best candidates of the verify started last among the tokens that
    /// drafts choose from, in the form of [`Self::verify_candidates`]. All of
    /// a reply but a few in a hundred tokens is among those.
    fn head_preview(&self, n: usize) -> Result<Vec<(u32, f32)>> {
        self.head_landed(false)?;
        self.experts_ok()?;
        Ok(self.shared_head(n).map_or(Vec::new(), |h| h.seen_first(n, self.model.config.vocab_size)))
    }

    /// Fails if what a step waits for will not come: the layers' GPU's scores,
    /// unless they are there (`sure`), or draft `draft`.
    fn still_coming(&self, sure: bool, draft: Option<usize>) -> Result<()> {
        let Some(h) = self.head_share.as_ref() else { return Ok(()) };
        let idle = |here: bool| Ok::<bool, CoreError>(self.states[h.shard() + usize::from(!here)].stream.query()?);
        if (!sure && idle(true)? && !h.has_landed(true))
            || (draft.is_some() && idle(false)? && draft.and_then(|i| self.pick_landed(i)).is_none()) {
            return Err(CoreError::Other("a step of speculative decoding got stuck; AIRUN_NO_HEAD_PREVIEW=1 waits for \
                each part in turn, --draft 0 runs without drafts".into()));
        }
        Ok(())
    }

    /// Tells the pacer how many of the step's drafts were taken, and how long
    /// it took: from `asked`, when they were asked for, until `now`.
    fn pace(&mut self, asked: Option<std::time::Instant>, now: std::time::Instant, drafts: usize, taken: usize) {
        let ms = asked.map(|at| (now - at).as_secs_f64() * 1000.0);
        let sp = self.spec.as_mut().expect("set up by spec_init");
        let ms = ms.filter(|_| !std::mem::take(&mut sp.captured));
        sp.pacer.observe(&sp.sure[..drafts], taken, ms);
    }

    /// The picks of the verify started last, once they are here.
    fn verify_landed(&mut self, n: usize) -> Result<Vec<u32>> {
        if self.shared_head(n).is_some() {
            self.head_landed(false)?;
            self.head_landed(true)?;
            self.experts_ok()?;
            if let Some(h) = self.shared_head(n) {
                h.is_over();
            }
            let vocab = self.model.config.vocab_size;
            let best = self.shared_head(n).map_or(Vec::new(), |h| h.merged(n, vocab));
            // As the argmax kernel: token 0 for a row without a finite logit.
            let picks = best.iter().step_by(crate::sample::SPARSE_CANDIDATES)
                .map(|&(t, _)| if (t as usize) < vocab { t } else { 0 }).collect();
            self.spec.as_mut().expect("set up by spec_init").merged = Some(best);
            return Ok(picks);
        }
        // Asked for after the picks were read, the candidates left the GPU
        // idle ~0.4 ms of every sampled step.
        let cands = if self.sp().cands_wanted && self.queue_candidates(n)? { n } else { 0 };
        self.spec.as_mut().expect("set up by spec_init").cands_rows = cands;
        let st = self.states.last().expect("a runtime has at least one device");
        device::set_device(st.device)?;
        st.stream.synchronize()?;
        self.experts_ok()?;
        Ok(self.sp().picks_host.as_slice()[..n].iter().map(|&t| t as u32).collect())
    }

    /// One graph's worth of [`Self::verify_shards`]: a piece of shard `si`'s
    /// layers (`last` of them); `whole`: as [`Self::head_share_rest`].
    fn queue_verify_piece(&mut self, si: usize, piece: &DecodePiece, share: Option<usize>, tokens: &[i32],
        positions: &[i32], last: bool, whole: bool) -> Result<()> {
        let n = tokens.len();
        if piece.output && share.is_some() {
            return self.head_share_rest(n, whole);
        }
        self.queue_piece(si, piece, tokens, positions)?;
        if piece.output {
            self.queue_picks(n)?;
        }
        if last && share == Some(si) {
            self.head_share_send(n)?;
        }
        Ok(())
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

    /// [`Runtime::generate`] with the MTP head drafting.
    pub(super) fn generate_spec(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        sampler: &mut crate::sample::Sampler,
        decoder: &mut crate::tokenizer::StreamDecoder,
        flush: bool,
        on_token: &mut dyn FnMut(u32, &str) -> bool,
    ) -> Result<GenerationStats> {
        let done = self.generate_drafting(prompt, max_tokens, sampler, decoder, flush, on_token);
        // Whatever comes next takes the states as they are.
        let settled = self.late_settle();
        done.and_then(|stats| settled.map(|()| stats))
    }

    fn generate_drafting(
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
        self.late_open()?;
        self.draft_meet_prompt(&hist)?;
        let k = self.draft;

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
                    rt.mtp_queue(&ids, &pos, Rows::None)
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
                self.experts_ok()?;
            }
            self.stage_h(true, take - 1)?;
            self.save_pending(take - 1)?;
            // Queued, not waited on: its pick is not needed, and a wait here
            // would stop the first GPU from starting the next chunk while the
            // last one finishes this one (27B on two GPUs, 61k-token prompt:
            // 615 -> 899 tok/s).
            let ids: Vec<i32> = chunk.iter().map(|&t| t as i32).collect();
            let pos: Vec<i32> = (0..chunk.len()).map(|i| (pos0 + i) as i32).collect();
            self.mtp_queue(&ids, &pos, Rows::None)?;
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
                self.set_draw(sampler, &hist, &[]);
                let first = self.mtp_run(&[t], self.n_past, 0)?;
                drafts = self.mtp_chain(first, self.n_past, room)?;
            }
            // When the drafts in hand were asked for: a step runs from there
            // to the end of their verify.
            let mut asked: Option<std::time::Instant> = None;
            // The candidates of the last verify's rows that count, whose words
            // the drafts are still to learn: once the next verify is under way.
            let mut likely: Option<(Vec<(u32, f32)>, usize)> = None;
            loop {
                let t0 = std::time::Instant::now();
                if self.n_past + 1 + drafts.len() > self.ctx {
                    stop = StopReason::ContextFull;
                    break;
                }
                let p = self.n_past;
                let mut input = vec![t];
                input.extend_from_slice(&drafts);
                let n = input.len();
                {
                    let sp = self.spec.as_mut().expect("set up by spec_init");
                    sp.cands_wanted = sampling && !sparse_off() && sampler.sparse_rank().is_some();
                    sp.whole_wanted = sampling && !sp.cands_wanted;
                    sp.cands_rows = 0;
                }
                // What the drafts were drawn from: the next ones' may take its
                // place before the last verdict on these.
                let given = self.sp().draw.as_ref().map_or(Vec::new(), |w| w.proposals[..drafts.len()].to_vec());
                let mark = sampler.mark();
                let launched = self.verify_launch(&input)?;
                if let Some((best, rows)) = likely.take() {
                    self.draft_meet_likely(&best, rows)?;
                }

                // A first verdict on what the drafts' own vocabulary says, and
                // the next drafts on the strength of it, while the rest of the
                // head is scored. Nothing of either leaves this step before the
                // whole vocabulary has said the same, as it nearly always does.
                let mut begun = None;
                if launched && self.previews(n) && (!sampling || sampler.resamples()) {
                    let best = self.head_preview(n)?;
                    let first = verdict(&best, sampling.then_some(&mut *sampler), &mut hist, &drafts, &given, vocab)?;
                    let fits = |v: &Verdict| generated + v.taken < max_tokens && p + v.taken + 2 < self.ctx
                        && !drafts[..v.taken].iter().chain([&v.next]).any(|&t| self.tokenizer.is_eog(t));
                    match first.filter(fits) {
                        Some(v) => {
                            timing[0] += t0.elapsed().as_secs_f64();
                            let t1 = std::time::Instant::now();
                            self.draft_meet([v.next], 1)?;
                            let mut toks = input[1..=v.taken].to_vec();
                            toks.push(v.next);
                            self.set_draw(sampler, &hist, &toks);
                            self.pace(asked.replace(t1), t1, drafts.len(), v.taken);
                            let room = k.min(self.ctx - (p + v.taken + 2));
                            begun = Some((v, self.advance_launch(&toks, p + 1, t, room)?, t1));
                            self.note_routing()?;
                            self.launch_moves()?;
                        }
                        None => sampler.back_to(mark),
                    }
                }

                // The tokens of a verdict that was handed out, and why it ended.
                let mut handed = None;
                let early = begun.is_some();
                if let Some((v, mut next, t1)) = begun {
                    let (mut sure, mut spins) = (false, 0u32);
                    while next.open || !sure {
                        if !sure && self.head_share.as_ref().is_some_and(|h| h.has_landed(true)) {
                            self.verify_landed(n)?;
                            let after = sampler.mark();
                            sampler.back_to(mark);
                            let best = self.spec.as_mut().and_then(|sp| sp.merged.take()).unwrap_or_default();
                            let last = verdict(&best, sampling.then_some(&mut *sampler), &mut hist, &drafts, &given, vocab)?;
                            self.spec.as_mut().expect("set up by spec_init").merged = Some(best);
                            if last != Some(v) {
                                sampler.back_to(mark);
                                break;
                            }
                            sampler.back_to(after);
                            let (committed, ended) =
                                hand_out(self, v, &drafts, &mut emit, &mut generated, decoder, &mut hist, &mut last_token);
                            handed = Some((v, committed, ended));
                            if ended.is_some() {
                                break;
                            }
                            self.commit_graphed(committed, 0..self.states.len() - 1)?;
                            sure = true;
                        }
                        // A third draft is on its way: about its time is the
                        // layers' GPU free.
                        if sure && next.open && next.drafts.len() >= 2 {
                            self.late_meanwhile()?;
                        }
                        match self.pick_landed(next.drafts.len()).filter(|_| next.open) {
                            Some(d) => self.take_draft(&mut next, d)?,
                            None => {
                                spins += 1;
                                if spins % 4096 == 0 {
                                    self.still_coming(sure, next.open.then_some(next.drafts.len()))?;
                                }
                                std::hint::spin_loop();
                            }
                        }
                    }
                    if sure {
                        let committed = v.taken + 1;
                        self.commit_graphed(committed, self.states.len() - 1..self.states.len())?;
                        likely = self.spec.as_mut().and_then(|sp| sp.merged.take()).map(|best| (best, committed));
                        drafted += drafts.len();
                        accepted += v.taken;
                        drafts = next.drafts;
                        self.n_past = p + committed;
                        self.history.extend_from_slice(&input[..committed]);
                        t = v.next;
                        timing[1] += t1.elapsed().as_secs_f64();
                        steps += 1;
                        continue;
                    }
                    self.head_share_again(n)?;
                }

                let picks = if handed.is_some() {
                    Vec::new()
                } else if launched {
                    self.verify_landed(n)?
                } else {
                    self.verify_queued(&input)?
                };
                if !early {
                    timing[0] += t0.elapsed().as_secs_f64();
                    // Verifies route experts too: without this, MoE experts in
                    // RAM stay where the prompt left them for the whole reply.
                    // The moves are chosen during the next verify (choose_moves).
                    self.note_routing()?;
                }
                let mut cands = None;
                if handed.is_none() {
                    let v = if sampling {
                        // The verify left every row's logits on the output
                        // device. Rows are sampled from their best candidates
                        // when that is exact (Sampler::sample_sparse); the full
                        // rows come over only for a row it refuses.
                        cands = if sampler.sparse_rank().is_some() { self.verify_candidates(n)? } else { None };
                        let mut full = false;
                        judge(sampler, &mut hist, &drafts, &given, |sampler, hist, i, draft| {
                            if let Some(took) = cands.as_ref().and_then(|c| from_candidates(c, i, sampler, hist, draft, vocab)) {
                                return Ok(Some(took));
                            }
                            if !full {
                                self.verify_logits(n, &mut row_logits)?;
                                full = true;
                            }
                            let row = &mut row_logits[i * vocab..(i + 1) * vocab];
                            Ok(Some(match draft {
                                Some(d) => sampler.sample_draft(row, hist, d),
                                None => (sampler.sample(row, hist), false),
                            }))
                        })?.expect("a whole row always tells")
                    } else {
                        agreed(&drafts, |i| picks[i])
                    };
                    let (committed, ended) =
                        hand_out(self, v, &drafts, &mut emit, &mut generated, decoder, &mut hist, &mut last_token);
                    handed = Some((v, committed, ended));
                }
                let (Verdict { taken: a, next }, committed, ended) = handed.expect("handed out above");
                drafted += drafts.len();
                accepted += a;

                let t1 = std::time::Instant::now();
                if ended.is_none() {
                    self.draft_meet([next], 1)?;
                    self.set_draw(sampler, &hist, &[]);
                }
                if !early {
                    self.pace(asked.replace(t1), t1, drafts.len(), a);
                }
                let room = k.min(self.ctx.saturating_sub(p + committed + 1));
                if ended.is_none() && room > 0 && !graphs_disabled() && !self.uploads_experts() {
                    let mut toks = input[1..committed].to_vec();
                    toks.push(next);
                    drafts = self.advance_graphed(&toks, p + 1, t, room)?;
                    likely = cands.or_else(|| self.spec.as_mut().and_then(|sp| sp.merged.take())).map(|best| (best, committed));
                    self.n_past = p + committed;
                    self.history.extend_from_slice(&input[..committed]);
                    t = next;
                    timing[1] += t1.elapsed().as_secs_f64();
                    steps += 1;
                    continue;
                }
                self.place_experts()?;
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
                        self.mtp_run(&input[1..committed], p + 1, 0)?;
                    }
                    stop = ended.expect("checked");
                    break;
                }
                let mut toks = input[1..committed].to_vec();
                toks.push(next);
                let first = self.mtp_run(&toks, p + 1, 0)?;
                timing[1] += t1.elapsed().as_secs_f64();
                let t2 = std::time::Instant::now();
                t = next;
                let room = k.min(self.ctx.saturating_sub(self.n_past + 1));
                drafts = if room == 0 { Vec::new() } else {
                    self.mtp_chain(first, self.n_past, room)?
                };
                timing[2] += t2.elapsed().as_secs_f64();
                steps += 1;
            }
        }

        drop(emit);
        self.draft_save();
        if std::env::var("AIRUN_SPEC_TIMING").is_ok() && steps > 0 {
            let ms = |x: f64| 1000.0 * x / steps as f64;
            eprintln!("spec step: verify {:.2} ms, commit+absorb {:.2} ms, chain {:.2} ms ({steps} steps, {drafted} drafted); {}",
                ms(timing[0]), ms(timing[1]), ms(timing[2]), self.sp().pacer.report());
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

/// AIRUN_NO_SPARSE_SAMPLING=1: samplers get whole logit rows.
pub(super) fn sparse_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_SPARSE_SAMPLING").is_ok_and(|v| v.trim() != "0"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::{Sampler, SamplingParams, SPARSE_CANDIDATES};

    const VOCAB: usize = 1000;

    fn best_of(row: &[f32]) -> Vec<(u32, f32)> {
        let mut all: Vec<(u32, f32)> = row.iter().enumerate().map(|(i, &l)| (i as u32, l)).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.truncate(SPARSE_CANDIDATES);
        all
    }

    /// The verdict on a verify's candidates is the one on its whole rows, with
    /// the same random numbers, also after one on part of the vocabulary.
    #[test]
    fn a_verdict_twice() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        for (temperature, repeat_penalty) in [(0.8, 1.0), (1.0, 1.1), (0.0, 1.0)] {
            let mut sampler = Sampler::new(SamplingParams { temperature, repeat_penalty, top_k: 20, top_p: 0.95,
                seed: 5, ..SamplingParams::default() });
            let greedy = sampler.is_pure_greedy();
            assert!(greedy || sampler.resamples());
            let (mut hist, mut same, mut took) = (vec![3u32, 4, 5], 0, 0);
            for _ in 0..400 {
                // A few likely tokens a row, and a draft that is often one of them.
                let rows: Vec<Vec<f32>> = (0..4).map(|_| {
                    let mut r: Vec<f32> = (0..VOCAB).map(|_| next() * 4.0).collect();
                    (0..6).for_each(|_| r[(next() * VOCAB as f32) as usize] = 6.0 + 4.0 * next());
                    r
                }).collect();
                let best: Vec<(u32, f32)> = rows.iter().flat_map(|r| best_of(r)).collect();
                let drafts: Vec<u32> = (0..3).map(|i| best[i * SPARSE_CANDIDATES + (next() * 3.0) as usize].0).collect();
                let given: Vec<Vec<(u32, f32)>> = drafts.iter().map(|&d| vec![(d, 0.3 + 0.6 * next())]).collect();
                let before = hist.clone();
                let mark = sampler.mark();
                let mut whole = rows.clone();
                let want = judge(&mut sampler, &mut hist, &drafts, &given, |s, hist, i, draft| Ok(Some(match draft {
                    Some(d) => s.sample_draft(&mut whole[i], hist, d),
                    None => (s.sample(&mut whole[i], hist), false),
                }))).unwrap().unwrap();
                let after = sampler.mark();

                // As if the tokens from 700 on were not known yet.
                sampler.back_to(mark);
                let part: Vec<(u32, f32)> = rows.iter().flat_map(|r| best_of(&r[..700])).collect();
                let first = verdict(&part, (!greedy).then_some(&mut sampler), &mut hist, &drafts, &given, VOCAB).unwrap();
                same += usize::from(first == Some(want));
                sampler.back_to(mark);
                let last = verdict(&best, (!greedy).then_some(&mut sampler), &mut hist, &drafts, &given, VOCAB).unwrap();
                assert_eq!(last, Some(want));
                assert_eq!(sampler.mark(), after);
                assert_eq!(hist, before);
                took += want.taken;
                hist.push(want.next);
            }
            assert!(same > 60 && same < 400, "{same} of 400 first verdicts held");
            assert!(took > 200, "{took} drafts taken");
        }
    }

    #[test]
    fn no_verdict_without_the_candidates() {
        let mut hist = Vec::new();
        // The best token is not known: `vocab` stands for it.
        let best = vec![(VOCAB as u32, 1.0); 2 * SPARSE_CANDIDATES];
        assert_eq!(verdict(&best, None, &mut hist, &[7], &[], VOCAB).unwrap(), None);
        let best: Vec<(u32, f32)> = [7, 9].iter().flat_map(|&t| {
            (0..SPARSE_CANDIDATES).map(move |i| (t + i as u32, -(i as f32)))
        }).collect();
        assert_eq!(verdict(&best, None, &mut hist, &[7], &[], VOCAB).unwrap(), Some(Verdict { taken: 1, next: 9 }));
        assert_eq!(verdict(&best, None, &mut hist, &[8], &[], VOCAB).unwrap(), Some(Verdict { taken: 0, next: 7 }));
    }
}

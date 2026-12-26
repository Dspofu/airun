//! The words an MTP draft chooses among.
//!
//! A draft that scored the whole output head would read more for that than for
//! all the rest of it (497 MiB of Qwen4 Flash-Next's, 248k rows). It reads the
//! first rows, in a byte-level BPE the earliest merges and so roughly the most
//! frequent tokens (FR-Spec, arXiv 2502.14856, ranks by corpus counts), and
//! after them a copy of the rows of words this server has met: those of
//! prompts, those of replies, and those a verify gave any chance worth the name
//! ([`LIKELY`]) without taking them.
//!
//! The last are what makes it work for a text the server has not seen the like
//! of. Of the tokens of replies in Portuguese a third lie past the first 24k
//! rows, and with only the words taken so far a fifth of them could not be
//! drafted; with the likely ones it is 4%, in English and code too, in fewer
//! rows. Every draft is still checked by a verify that scores the whole
//! vocabulary: this trades acceptance for a cheaper head, never the output.
//!
//! A word's row goes to another once the hand of a clock comes by and it was
//! not met since the last time. The words are saved with the model's profiles,
//! for the next start.

use super::*;
use crate::sample::SPARSE_CANDIDATES;
use airun_cuda::head_look;

/// The first rows a draft scores, with learned words after them and (batched
/// steps, or no VRAM for those) without.
const DEFAULT_DRAFT_VOCAB: usize = 16384;
const WIDE_DRAFT_VOCAB: usize = 65536;

/// How many words are kept.
const DEFAULT_DRAFT_EXTRA: usize = 8192;

/// How far below its row's best a logit may be for its token to be learned: a
/// two-thousandth of the best's probability. At a tenth of that chance they
/// covered no more.
const LIKELY: f32 = 7.6;

/// How many of the head's first rows a draft scores: AIRUN_DRAFT_VOCAB, else
/// the above; 0 or anything at least the vocabulary is all of it.
pub(super) fn draft_vocab(vocab: usize, learned: bool) -> usize {
    static K: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let set = *K.get_or_init(|| std::env::var("AIRUN_DRAFT_VOCAB").ok().and_then(|v| v.trim().parse().ok()));
    match set.unwrap_or(if learned && draft_extra_rows() > 0 { DEFAULT_DRAFT_VOCAB } else { WIDE_DRAFT_VOCAB }) {
        0 => vocab,
        k => k.min(vocab),
    }
}

/// How many learned words a draft scores after them (AIRUN_DRAFT_EXTRA; 0: none).
pub(super) fn draft_extra_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("AIRUN_DRAFT_EXTRA").ok()
        .and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_DRAFT_EXTRA))
}

/// VRAM that [`DraftParts`] take for drafts of up to `draft` tokens, for a plan
/// made before the model is loaded.
pub fn draft_parts_bytes(gguf: &airun_gguf::GgufFile, config: &Config, draft: usize) -> u64 {
    let Some(t) = gguf.tensor("output.weight").filter(|_| draft > 0 && config.hc.is_some()) else { return 0 };
    let base = draft_vocab(config.vocab_size, true);
    let rows = base + draft_extra_rows().min(config.vocab_size - base);
    let floats = (draft + 1) * rows * std::mem::size_of::<f32>();
    head_share::look_bytes(config.n_embd, ops::KernelType(t.ty.id() as i32), rows, draft + 1).filter(|_| rows > base)
        .map_or(0, |(hi, lo)| [rows * hi, rows * lo, floats].iter().map(|&b| crate::config::vram_alloc_bytes(b as u64)).sum())
}

/// The learned words' rows, on the GPU of the head.
pub(super) struct DraftWords {
    rows: DeviceBuffer<u8>,
    /// The token of each, as [`Words::tokens`].
    map: DeviceBuffer<i32>,
    words: Words,
    /// Changed since the last save.
    dirty: bool,
    /// The first rows of the head with these after them, for the kernels that
    /// do not read all of a row.
    parts: Option<DraftParts>,
}

/// The rows the drafts score in two parts (kernels/head_look.cu), for them and
/// for a verify's rows ([`super::head_share`]). Both get the exact logits of
/// their best: drafts drawn from the estimates alone were taken less often.
struct DraftParts {
    hi: DeviceBuffer<u8>,
    lo: DeviceBuffer<u8>,
    /// For as many rows as a verify can have, as [`super::head_share`]'s.
    upper: DeviceBuffer<f32>,
    ranked: DeviceBuffer<f32>,
    scratch: DeviceBuffer<f32>,
    floor: DeviceBuffer<f32>,
}

impl DraftParts {
    /// Bytes a row, both parts, where the head `w` can be looked at for `rows`
    /// scored rows and `tokens` rows of a verify.
    fn takes(w: &GpuTensor, rows: usize, tokens: usize) -> Option<(usize, usize)> {
        head_share::look_bytes(w.k, w.kernel_type(), rows, tokens).filter(|_| w.global_scale == 1.0)
    }

    fn at(&self) -> [*mut std::ffi::c_void; 2] {
        [self.hi.as_mut_ptr().cast(), self.lo.as_mut_ptr().cast()]
    }
}

impl DraftWords {
    pub(super) fn rows(&self) -> *const std::ffi::c_void {
        self.rows.as_ptr()
    }

    pub(super) fn map(&self) -> *const std::ffi::c_void {
        self.map.as_ptr()
    }

    pub(super) fn tokens(&self) -> &[i32] {
        &self.words.tokens
    }

    /// Whether [`Self::best`] can score these rows.
    pub(super) fn looks(&self) -> bool {
        self.parts.is_some()
    }

    /// The first rows of the head and the learned ones against `tokens` rows
    /// `xq` as [`ops::quantize_act`] has them.
    fn product(&self, parts: &DraftParts, xq: *const std::ffi::c_void, k: usize, tokens: usize) -> head_look::Product {
        head_look::Product { hi: parts.hi.as_ptr().cast(), lo: parts.lo.as_ptr().cast(), xq, k,
            rows: self.words.base + self.words.tokens.len(), tokens }
    }

    /// The logits of `n` rows that may be among a row's best
    /// ([`head_look::TOP`]) into `out`, -inf for the rest; false: nothing here
    /// can tell.
    pub(super) fn best(&self, xq: *const std::ffi::c_void, k: usize, n: usize, out: &DeviceBuffer<f32>, stream: &Stream)
        -> Result<bool> {
        let Some(p) = self.parts.as_ref() else { return Ok(false) };
        let of = self.product(p, xq, k, n);
        head_look::look(&of, out.as_mut_ptr().cast(), p.upper.as_mut_ptr().cast(), stream)?;
        ops::topk_rows(out.as_ptr(), n * head_look::PARTS, of.rows / head_look::PARTS, head_look::TOP, p.ranked.as_mut_ptr(),
            p.scratch.as_mut_ptr(), stream)?;
        let among = (p.upper.as_ptr().cast(), p.ranked.as_ptr().cast(), p.floor.as_mut_ptr().cast());
        head_look::exact(&of, Some(among), out.as_mut_ptr().cast(), stream)?;
        Ok(true)
    }
}

/// Which token has which row; every row has one, and no token two.
struct Words {
    /// Tokens below it need none.
    base: usize,
    tokens: Vec<i32>,
    /// By token, one more than its row; 0: it has none.
    row: Vec<u32>,
    /// By row: its token was met since the hand was last here.
    met: Vec<bool>,
    /// The row the next new word is to have.
    hand: usize,
}

impl Words {
    /// `n` rows for the tokens of a vocabulary from `base` on, at first the
    /// next ones; the rarest of them go first, so the hand runs down.
    fn new(vocab: usize, base: usize, n: usize) -> Self {
        let mut row = vec![0; vocab];
        (0..n).for_each(|i| row[base + i] = i as u32 + 1);
        Words { base, tokens: (base..base + n).map(|t| t as i32).collect(), row, met: vec![false; n], hand: n - 1 }
    }

    fn step(&self, row: usize) -> usize {
        row.checked_sub(1).unwrap_or(self.tokens.len() - 1)
    }

    /// Token `t` was met: the row it gets, if it had none and needs one.
    fn meet(&mut self, t: u32) -> Option<usize> {
        let t = t as usize;
        if t < self.base {
            return None;
        }
        match self.row.get(t)? {
            0 => {}
            &r => {
                self.met[r as usize - 1] = true;
                return None;
            }
        }
        while std::mem::take(&mut self.met[self.hand]) {
            self.hand = self.step(self.hand);
        }
        let r = self.hand;
        self.hand = self.step(r);
        self.row[self.tokens[r] as usize] = 0;
        self.tokens[r] = t as i32;
        self.row[t] = r as u32 + 1;
        Some(r)
    }

    /// The tokens in the order their rows are to go: met again in this order,
    /// they are kept in it.
    fn in_order(&self) -> Vec<u32> {
        let rows = || std::iter::successors(Some(self.hand), |&r| Some(self.step(r))).take(self.tokens.len());
        rows().filter(|&r| !self.met[r]).chain(rows().filter(|&r| self.met[r])).map(|r| self.tokens[r] as u32).collect()
    }
}

const MAGIC: &[u8; 8] = b"AIRUNDRF";

/// The tokens a saved file holds, when it was written for a vocabulary of
/// `vocab`.
fn load(path: &std::path::Path, vocab: usize) -> Vec<u32> {
    let Ok(b) = std::fs::read(path) else { return Vec::new() };
    if b.len() < 16 || &b[..8] != MAGIC || u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize != vocab {
        return Vec::new();
    }
    b[16..].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Through a temporary file, so an interrupted save leaves the old one.
fn save(path: &std::path::Path, vocab: usize, tokens: &[u32]) -> std::io::Result<()> {
    let mut out = MAGIC.to_vec();
    out.extend([vocab as u32, 1].iter().chain(tokens).flat_map(|t| t.to_le_bytes()));
    let tmp = path.with_extension("draft.tmp");
    path.parent().map_or(Ok(()), std::fs::create_dir_all)?;
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, path)
}

impl Runtime {
    /// Allocates the learned words' rows where the drafts leave out part of a
    /// head in VRAM. VRAM short of them leaves the draft on the first rows.
    pub(super) fn draft_words_init(&mut self) -> Result<()> {
        let vocab = self.model.config.vocab_size;
        let base = draft_vocab(vocab, true);
        let out_w = self.model.output_tensor();
        let st = self.states.last().expect("a runtime has at least one device");
        let n = draft_extra_rows().min(vocab - base);
        if n == 0 || out_w.ram.is_some() || out_w.data.is_empty() || out_w.device != st.device {
            return Ok(());
        }
        device::set_device(st.device)?;
        let rb = out_w.row_bytes;
        let words = Words::new(vocab, base, n);
        let (Ok(rows), Ok(map)) = (DeviceBuffer::<u8>::new(st.device, n * rb),
                                   DeviceBuffer::from_slice(st.device, &words.tokens, &st.stream)) else {
            return Ok(());
        };
        // SAFETY of the offset: n rows of the matrix start at `base`.
        let first = unsafe { out_w.ptr().cast::<u8>().add(base * rb) };
        airun_cuda::copy_d2d(rows.as_mut_ptr(), first.cast(), n * rb, &st.stream)?;
        // VRAM short of the parts leaves the drafts to the whole rows.
        let (scored, tokens) = (base + n, self.draft + 1);
        let parts = DraftParts::takes(out_w, scored, tokens).filter(|_| self.model.config.hc.is_some())
            .zip(ops::topk_scratch(tokens * head_look::PARTS, scored / head_look::PARTS, head_look::TOP))
            .and_then(|((hi, lo), scratch)| Some(DraftParts {
                hi: DeviceBuffer::new(st.device, scored * hi).ok()?,
                lo: DeviceBuffer::new(st.device, scored * lo).ok()?,
                upper: DeviceBuffer::new(st.device, tokens * scored).ok()?,
                ranked: DeviceBuffer::new(st.device, tokens * head_look::RANKED).ok()?,
                scratch: DeviceBuffer::new(st.device, scratch).ok()?,
                floor: DeviceBuffer::new(st.device, tokens * head_look::FLOOR).ok()?,
            }));
        if let Some(p) = &parts {
            // The learned rows start as the ones that follow the first.
            head_look::split_first(out_w.ptr(), out_w.k, scored, p.at(), &st.stream)?;
        }
        self.spec.as_mut().expect("set up by spec_init").words = Some(DraftWords { rows, map, words, dirty: false, parts });
        if let Some(path) = self.model.draft_profile.clone() {
            self.draft_meet(load(&path, vocab), n)?;
            if let Some(x) = self.spec.as_mut().and_then(|sp| sp.words.as_mut()) {
                x.dirty = false;
            }
        }
        Ok(())
    }

    /// Saves the learned words if there are new ones. A failure only costs the
    /// next start what it would have known.
    pub(super) fn draft_save(&mut self) {
        let Some(path) = self.model.draft_profile.clone() else { return };
        let Some(x) = self.spec.as_mut().and_then(|sp| sp.words.as_mut()).filter(|x| x.dirty) else { return };
        x.dirty = save(&path, x.words.row.len(), &x.words.in_order()).is_err();
    }

    /// The drafts from here on know a prompt's words: the ones a reply most
    /// likely repeats. Of those that are new the last ones, up to half the
    /// rows, so that a long document leaves some of the others.
    pub(super) fn draft_meet_prompt(&mut self, toks: &[u32]) -> Result<()> {
        self.draft_meet(toks.iter().rev().copied(), draft_extra_rows() / 2)
    }

    /// ... and the words the first `rows` rows of `best`, a verify's candidates
    /// ([`Self::verify_candidates`]), made likely.
    pub(super) fn draft_meet_likely(&mut self, best: &[(u32, f32)], rows: usize) -> Result<()> {
        let likely = best.chunks_exact(SPARSE_CANDIDATES).take(rows)
            .flat_map(|row| row.iter().take_while(|x| x.1 > row[0].1 - LIKELY).map(|x| x.0));
        self.draft_meet(likely, usize::MAX)
    }

    /// Gives every token of `toks` that needs a row one, `most` of them at
    /// most. Queued on the stream of the drafts, ahead of the next.
    pub(super) fn draft_meet(&mut self, toks: impl IntoIterator<Item = u32>, most: usize) -> Result<()> {
        let st = self.states.last().expect("a runtime has at least one device");
        let Some(x) = self.spec.as_mut().and_then(|sp| sp.words.as_mut()) else { return Ok(()) };
        let out_w = self.model.output_tensor();
        // No launch gives a row to two tokens: the hand is back after all rows.
        let batch = ops::ROW_COPIES.min(x.words.tokens.len());
        let base = x.words.base as u32;
        let mut todo: Vec<(u32, u32)> = Vec::new();
        let mut given = 0;
        let copy = |todo: &mut Vec<(u32, u32)>| -> Result<()> {
            if !todo.is_empty() {
                device::set_device(st.device)?;
                ops::copy_rows(x.rows.as_mut_ptr(), out_w.ptr(), out_w.row_bytes, x.map.as_mut_ptr(), todo, &st.stream)?;
                if let Some(p) = &x.parts {
                    let there: Vec<_> = todo.iter().map(|&(r, t)| (base + r, t)).collect();
                    head_look::split_listed(out_w.ptr(), out_w.k, &there, p.at(), &st.stream)?;
                }
                todo.clear();
            }
            Ok(())
        };
        for t in toks {
            // Those past `most` are met only if they have a row.
            if given >= most && x.words.row.get(t as usize).is_none_or(|&r| r == 0) {
                continue;
            }
            if let Some(r) = x.words.meet(t) {
                x.dirty = true;
                given += 1;
                todo.push((r as u32, t));
                if todo.len() == batch {
                    copy(&mut todo)?;
                }
            }
        }
        copy(&mut todo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_keep_the_ones_met() {
        let mut w = Words::new(100, 10, 4);
        assert_eq!(w.tokens, [10, 11, 12, 13]);
        assert_eq!(w.meet(3), None);     // needs none
        assert_eq!(w.meet(100), None);   // no token
        assert_eq!(w.meet(12), None);    // has one
        // The rarest goes first; 12 was met, and stays for a round.
        assert_eq!([w.meet(50), w.meet(51), w.meet(52)], [Some(3), Some(1), Some(0)]);
        assert_eq!(w.tokens, [52, 51, 12, 50]);
        assert_eq!(w.meet(53), Some(3));
        assert_eq!(w.meet(54), Some(2));
        assert_eq!(w.meet(50), Some(1));   // its row had gone
        for (r, &t) in w.tokens.iter().enumerate() {
            assert_eq!(w.row[t as usize] as usize, r + 1);
        }
        assert_eq!(w.row.iter().filter(|&&r| r > 0).count(), 4);
    }

    #[test]
    fn saved_words_come_back_in_order() {
        let mut w = Words::new(100, 10, 4);
        [40, 41, 42, 43, 44, 42].into_iter().for_each(|t| _ = w.meet(t));
        // 41 is the next to go, 42 was met again.
        assert_eq!(w.in_order(), [41, 43, 44, 42]);
        let mut again = Words::new(100, 10, 4);
        w.in_order().into_iter().for_each(|t| _ = again.meet(t));
        assert_eq!(again.in_order(), [41, 43, 44, 42]);

        let path = std::env::temp_dir().join(format!("airun-words-{}.draft", std::process::id()));
        save(&path, 100, &w.in_order()).unwrap();
        assert_eq!(load(&path, 100), [41, 43, 44, 42]);
        assert!(load(&path, 101).is_empty());   // another model's
        std::fs::remove_file(&path).unwrap();
    }
}

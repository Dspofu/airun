//! How many tokens a speculative step drafts, decided draft by draft
//! (spec.rs).
//!
//! One more draft lengthens the step by the head's pass and a row more in the
//! verify, and pays when the tokens it is expected to add are more than the
//! run hands out in that time. What it is expected to add depends on the
//! drafts before it: it counts only if they are all taken. The head's own
//! probability of each draft says how likely that is, and how to read it
//! (heads are too sure of themselves, and by how much differs between models,
//! texts and temperatures) is learned from the verifies, as is what a draft
//! costs here: a few percent of a step on a dense model, whose layers are
//! read once for all the rows, up to a sixth on a mixture of experts partly
//! in RAM. The sampler's distribution is kept: whether a draft is made depends
//! on nothing but the ones before it.

/// Upper ends of the confidence classes: the head's probability of the draft
/// at temperature 1. The last class is everything above.
const CLASSES: [f32; 9] = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.96, 0.99];

/// How often a class's drafts were taken: decayed counts, and what the first
/// PRIOR observations are weighed against.
#[derive(Clone, Copy)]
struct Rate {
    seen: f64,
    taken: f64,
    prior: f64,
}

impl Rate {
    const PRIOR: f64 = 4.0;

    fn new(prior: f64) -> Self {
        Self { seen: 0.0, taken: 0.0, prior }
    }

    fn get(&self) -> f64 {
        (self.taken + Self::PRIOR * self.prior) / (self.seen + Self::PRIOR)
    }

    fn add(&mut self, taken: bool) {
        self.seen += 1.0;
        self.taken += f64::from(taken);
    }

    /// A class left alone goes back to its prior, which has it tried again.
    fn fade(&mut self) {
        self.seen *= DraftPacer::FADE;
        self.taken *= DraftPacer::FADE;
    }
}

/// See the module's notes. AIRUN_DRAFT_FIXED=1 always drafts `--draft`.
pub(super) struct DraftPacer {
    fixed: bool,
    /// By class: a draft is taken, given that the ones before it were; and
    /// the one after it is taken too, given that it was.
    taken: [Rate; CLASSES.len() + 1],
    next: [Rate; CLASSES.len() + 1],
    /// Decayed sums over the steps: weight, drafts, milliseconds.
    steps: [f64; 3],
    /// The same over how a step differs from the one before it: drafts
    /// squared, drafts times milliseconds. Steps get faster through a reply as
    /// the experts it needs move into VRAM, while the head's certainty has its
    /// own ups and downs; between neighbours neither passes for a draft's cost.
    turns: [f64; 2],
    last: Option<(f64, f64)>,
    /// Tokens and milliseconds of the same steps.
    tokens: f64,
    ms: f64,
}

impl DraftPacer {
    /// Per step: the classes' counts, and the times (about the last 100).
    const FADE: f64 = 0.997;
    const STEP_FADE: f64 = 0.99;
    /// What a draft adds to a step before the steps tell, and how much spread
    /// in their lengths (squared) it is weighed against.
    const DRAFT_COST: f64 = 0.1;
    const COST_PRIOR: f64 = 0.05;
    /// A step counts at most this many times the time its length is expected
    /// to take: one that met another request's prompt says nothing about it.
    const SPIKE: f64 = 1.5;

    pub(super) fn new() -> Self {
        let fixed = std::env::var("AIRUN_DRAFT_FIXED").is_ok_and(|v| v.trim() != "0");
        let class = |i: usize| Rate::new(0.3 + 0.55 * i as f64 / CLASSES.len() as f64);
        Self { fixed, taken: std::array::from_fn(class), next: [Rate::new(0.6); CLASSES.len() + 1], steps: [0.0; 3],
            turns: [0.0; 2], last: None, tokens: 0.0, ms: 0.0 }
    }

    fn class(sure: f32) -> usize {
        CLASSES.iter().position(|&c| sure < c).unwrap_or(CLASSES.len())
    }

    /// How likely a draft the head gave the probability `sure` is taken when
    /// the ones before it are.
    pub(super) fn chance(&self, sure: f32) -> f64 {
        self.taken[Self::class(sure)].get()
    }

    /// Mean milliseconds of a step, and what each draft adds.
    fn cost(&self) -> Option<(f64, f64)> {
        let [w, _, ms] = self.steps;
        if w < 1.0 {
            return None;
        }
        let (mean, [var, cov]) = (ms / w, self.turns.map(|s| 0.5 * s / w));
        Some((mean, ((cov + Self::COST_PRIOR * Self::DRAFT_COST * mean) / (var + Self::COST_PRIOR)).max(0.0)))
    }

    /// Whether to draft one more after a draft of probability `sure`, when
    /// all the drafts so far are taken with probability `chance`.
    pub(super) fn more(&self, chance: f64, sure: f32) -> bool {
        if self.fixed {
            return true;
        }
        let Some((_, draft)) = self.cost() else { return true };
        chance * self.next[Self::class(sure)].get() * self.ms > self.tokens * draft
    }

    /// A step's drafts by the head's probability of each, how many of them
    /// were taken, and the step's milliseconds from asking for the drafts to
    /// the end of their verify; None when they say nothing (it captured
    /// graphs, or was the first).
    pub(super) fn observe(&mut self, sure: &[f32], accepted: usize, ms: Option<f64>) {
        self.taken.iter_mut().chain(&mut self.next).for_each(Rate::fade);
        for (i, &s) in sure.iter().enumerate().take(accepted + 1) {
            let c = Self::class(s);
            self.taken[c].add(i < accepted);
            if i < accepted && i + 1 < sure.len() {
                self.next[c].add(i + 1 < accepted);
            }
        }
        let Some(mut ms) = ms else { return };
        let k = sure.len() as f64;
        if self.steps[0] > 4.0 {
            let (mean, draft) = self.cost().expect("steps were seen");
            ms = ms.min(Self::SPIKE * (mean + draft * (k - self.steps[1] / self.steps[0])).max(0.5 * mean));
        }
        for (s, v) in self.steps.iter_mut().zip([1.0, k, ms]) {
            *s = *s * Self::STEP_FADE + v;
        }
        let (dk, dms) = self.last.replace((k, ms)).map_or((0.0, 0.0), |(k0, ms0)| (k - k0, ms - ms0));
        for (s, v) in self.turns.iter_mut().zip([dk * dk, dk * dms]) {
            *s = *s * Self::STEP_FADE + v;
        }
        self.tokens = self.tokens * Self::STEP_FADE + (1 + accepted) as f64;
        self.ms = self.ms * Self::STEP_FADE + ms;
    }

    /// What it has learned, for AIRUN_SPEC_TIMING=1.
    pub(super) fn report(&self) -> String {
        let list = |r: &[Rate]| r.iter().map(|r| format!("{:.2}", r.get())).collect::<Vec<_>>().join(" ");
        let (mean, draft) = self.cost().unwrap_or_default();
        format!("a step takes {mean:.1} ms, {draft:.2} of them a draft; {:.1} tok/s; taken by class {}; the next one {}",
            1000.0 * self.tokens / self.ms.max(1e-9), list(&self.taken), list(&self.next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Dice(u64);
    impl Dice {
        fn roll(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as f64 / (1u64 << 31) as f64
        }
    }

    /// Text in easy and hard stretches: the head is sure of the easy tokens and
    /// right 9 times in 10, else right in one of three. Returns the tokens per
    /// millisecond over the last `steps`, and the mean drafts.
    fn run(p: &mut DraftPacer, base: f64, draft: f64, max: usize, steps: usize, d: &mut Dice) -> (f64, f64) {
        let mut easy = true;
        let text: Vec<bool> = (0..2 * steps * (max + 1) + max).map(|_| {
            if d.roll() < 0.25 { easy = !easy; }
            easy
        }).collect();
        let (mut tokens, mut time, mut drafts, mut at) = (0.0, 0.0, 0.0, 0);
        for i in 0..2 * steps {
            let (mut sure, mut chance, mut accepted, mut alive) = (Vec::new(), 1.0, 0, true);
            loop {
                let easy = text[at + sure.len()];
                let s = if easy { 0.97 } else { 0.3 };
                sure.push(s);
                alive &= d.roll() < if easy { 0.9 } else { 0.33 };
                accepted += usize::from(alive);
                chance *= p.chance(s);
                if sure.len() == max || !p.more(chance, s) { break; }
            }
            // The verify's own token follows the ones taken.
            at += accepted + 1;
            let mut ms = (base + draft * sure.len() as f64) * (0.92 + 0.16 * d.roll());
            if i >= steps {
                tokens += 1.0 + accepted as f64;
                time += ms;
                drafts += sure.len() as f64;
            }
            // Now and then a step meets another request's prompt.
            if i % 40 == 7 { ms += 200.0; }
            p.observe(&sure, accepted, Some(ms));
        }
        (tokens / time, drafts / steps as f64)
    }

    fn paced() -> DraftPacer {
        DraftPacer { fixed: false, ..DraftPacer::new() }
    }

    /// It must beat every fixed number of drafts, whatever a draft costs, and
    /// draft more where they are cheap.
    #[test]
    fn beats_every_fixed_length() {
        let mut lengths = Vec::new();
        for (base, draft) in [(15.0, 2.4), (40.0, 2.0), (8.0, 3.0)] {
            let mut d = Dice(7);
            let (rate, drafts) = run(&mut paced(), base, draft, 6, 6000, &mut d);
            for k in 1..=6 {
                let mut p = DraftPacer { fixed: true, ..DraftPacer::new() };
                let (fixed, _) = run(&mut p, base, draft, k, 6000, &mut Dice(11));
                assert!(rate > 1.01 * fixed, "a step of {base} + {draft} ms a draft: {rate:.4} tok/ms at {drafts:.1} \
                    drafts, {fixed:.4} at {k}");
            }
            lengths.push(drafts);
        }
        assert!(lengths[1] > lengths[0] && lengths[0] > lengths[2], "{lengths:?}");
    }

    /// Steps that all took one length say nothing of a draft's cost, and a
    /// spell of bad luck must not leave it at one draft for good.
    #[test]
    fn recovers_from_a_bad_spell() {
        let mut p = paced();
        for _ in 0..300 {
            p.observe(&[0.97], 0, Some(60.0));
        }
        let mut d = Dice(3);
        let (rate, drafts) = run(&mut p, 15.0, 2.4, 6, 4000, &mut d);
        let (fresh, _) = run(&mut paced(), 15.0, 2.4, 6, 4000, &mut Dice(3));
        assert!(rate > 0.98 * fresh && drafts > 1.5, "{rate:.4} against {fresh:.4}, {drafts:.1} drafts");
    }

    /// Before anything is known every draft is made: the caller's limit holds.
    #[test]
    fn drafts_all_at_first() {
        assert!(paced().more(0.1, 0.05));
        let mut p = paced();
        p.observe(&[0.9, 0.9], 1, None);
        assert!(p.more(0.1, 0.05), "a step without a time taught it a cost");
    }
}

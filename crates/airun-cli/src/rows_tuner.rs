//! How many drafts a batched step verifies per conversation, by what it
//! measures here: tokens handed out per millisecond of step.
//!
//! Runtime::rows_draft gives the most worth trying for a number of
//! conversations, from measurements on a few machines. Whether they beat no
//! drafts at all moves with the text (acceptance), the context (a verify
//! reads the KV cache once a token) and where the experts sit, so the length
//! in use is now and then compared with its neighbour over a few dozen steps.
//! What is learned is kept per number of conversations, across requests.

use std::collections::HashMap;

/// Steps left out after a length changes: they capture graphs, or draft for
/// rows that have none.
const SKIP: usize = 3;
/// Steps a neighbour is measured for.
const PROBE: usize = 32;
/// Steps at a new number of conversations before the first comparison, then
/// between comparisons: twice as many each time the neighbour loses, since
/// a losing one costs its difference while it is measured.
const FIRST: usize = 48;
const GAP: usize = 256;
const MAX_GAP: usize = 1024;
/// What the neighbour must gain to take over.
const MARGIN: f64 = 1.04;
/// The length in use averages over about its last 50 steps.
const DECAY: f64 = 0.98;
/// A step counts at most this many times the mean: one that met an expert
/// rebalance says nothing about the length.
const SPIKE: f64 = 1.5;

/// Decayed sums of steps, tokens and milliseconds.
#[derive(Clone, Copy, Default)]
struct Window {
    steps: f64,
    tokens: f64,
    ms: f64,
}

impl Window {
    fn add(&mut self, tokens: usize, ms: f64, decay: f64) {
        let ms = if self.steps >= 4.0 { ms.min(SPIKE * self.ms / self.steps) } else { ms };
        self.steps = self.steps * decay + 1.0;
        self.tokens = self.tokens * decay + tokens as f64;
        self.ms = self.ms * decay + ms;
    }

    fn rate(&self) -> f64 {
        self.tokens / self.ms.max(1e-9)
    }
}

struct Lengths {
    now: usize,
    here: Window,
    /// The neighbour being measured.
    probe: Option<(usize, Window)>,
    /// Steps since the length in use last changed (a probe's start and end
    /// included).
    since: usize,
    /// Steps until the next comparison, and the gap after it if it loses.
    wait: usize,
    gap: usize,
    /// Which neighbour comes next, when both exist.
    up: bool,
}

#[derive(Default)]
pub struct RowsTuner {
    by_rows: HashMap<usize, Lengths>,
}

impl RowsTuner {
    /// Drafts per conversation for the next step of `rows` of them, at most
    /// `cap`.
    pub fn choose(&mut self, rows: usize, cap: usize) -> usize {
        let l = self.by_rows.entry(rows).or_insert_with(|| Lengths {
            now: cap, here: Window::default(), probe: None, since: 0, wait: FIRST, gap: GAP, up: false,
        });
        if l.probe.is_none() && l.wait == 0 && cap > 0 {
            let up = (l.up || l.now == 0) && l.now < cap;
            let k = if up { l.now + 1 } else { l.now.min(cap + 1).saturating_sub(1) };
            l.up = !up;
            l.probe = Some((k, Window::default()));
            l.since = 0;
        }
        l.probe.map_or(l.now, |p| p.0).min(cap)
    }

    /// A step [`Self::choose`] picked `k` for: the tokens it handed out over
    /// all its conversations, and its time.
    pub fn observe(&mut self, rows: usize, k: usize, tokens: usize, ms: f64) {
        let Some(l) = self.by_rows.get_mut(&rows) else { return };
        // Near the end of the context the step ran shorter than chosen.
        if k != l.probe.map_or(l.now, |p| p.0) {
            return;
        }
        l.since += 1;
        if l.since <= SKIP {
            return;
        }
        let Some((k, mut w)) = l.probe.take() else {
            l.here.add(tokens, ms, DECAY);
            l.wait = l.wait.saturating_sub(1);
            return;
        };
        w.add(tokens, ms, 1.0);
        if l.since < SKIP + PROBE {
            l.probe = Some((k, w));
            return;
        }
        l.since = 0;
        if w.rate() > MARGIN * l.here.rate() {
            l.now = k;
            l.here = w;
            l.gap = GAP;
        } else {
            l.gap = (2 * l.gap).min(MAX_GAP);
        }
        l.wait = l.gap;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `steps` steps of `rows` conversations where k drafts hand out
    /// `tokens[k]` in `ms[k]`; how many ran at each length.
    fn drive(t: &mut RowsTuner, rows: usize, steps: usize, tokens: &[usize], ms: &[f64]) -> Vec<usize> {
        let mut ran = vec![0; ms.len()];
        for i in 0..steps {
            let k = t.choose(rows, ms.len() - 1);
            ran[k] += 1;
            // Every 40th step is held up, whichever length it ran.
            t.observe(rows, k, tokens[k], if i % 40 == 7 { 10.0 * ms[k] } else { ms[k] });
        }
        ran
    }

    #[test]
    fn drafts_that_do_not_pay_are_dropped_and_come_back_when_they_do() {
        let mut t = RowsTuner::default();
        let ran = drive(&mut t, 2, 2000, &[2, 3], &[10.0, 17.0]);
        assert!(ran[0] > 1700, "stayed on drafts that lose: {ran:?}");
        // The text changed: the same drafts now pay.
        let ran = drive(&mut t, 2, 6000, &[2, 4], &[10.0, 17.0]);
        assert!(ran[1] > 3500, "never went back to drafts that win: {ran:?}");
    }

    #[test]
    fn looking_at_a_losing_length_stays_cheap() {
        let ran = drive(&mut RowsTuner::default(), 4, 10_000, &[4, 7], &[17.0, 23.0]);
        assert!(ran[0] < 400, "{ran:?}");
    }

    #[test]
    fn the_middle_length_is_found_from_the_longest() {
        let ran = drive(&mut RowsTuner::default(), 2, 6000, &[2, 3, 4], &[13.0, 16.0, 24.0]);
        assert!(ran[1] > 5000, "{ran:?}");
    }

    #[test]
    fn each_number_of_conversations_learns_its_own() {
        let mut t = RowsTuner::default();
        drive(&mut t, 2, 1000, &[2, 3], &[10.0, 17.0]);
        assert_eq!(t.choose(2, 1), 0);
        assert_eq!(t.choose(4, 1), 1);
        // No room for drafts.
        assert_eq!(t.choose(4, 0), 0);
    }
}

//! How a prompt that runs layer by layer (`Runtime::step_layered`) splits a
//! layer's host-side experts between the ones copied to VRAM once for the
//! whole span and the ones each batch still computes on the CPU or reads
//! across PCIe (moe_cpu_plan_kernel in moe.cu decides those).
//!
//! One area holds the most experts, but its copies and the layer's kernels
//! take turns. Two smaller areas hold only the most routed experts, and the
//! next layer's copies run while this one computes. Qwen4 Flash-Next IQ3_S on
//! two RTX 5060 Ti, ~640 MiB free where a layer has 711 MB of host-side
//! experts, batches of 1024: 3.5k-4k-token prompts ~575 -> ~805 tok/s.
//!
//! Neither pays on a link too slow for the span's batches to win the copies
//! back: Qwen4-35B-A3B on a 5060 Ti behind PCIe 3.0 x1, prompts of 1.8k-3k
//! tokens, ~740 tok/s with the CPU on the experts, ~300 copying them.

/// What the experts left out of an area cost a batch.
pub struct SpanCosts {
    /// Shares of the layer's routings of its host-side experts, largest first.
    pub shares: Vec<f32>,
    /// (token, expert) pairs of a batch.
    pub pairs: f64,
    /// The CPU's measured time per expert and per pair, in ns; None when it
    /// takes no prompt batches.
    pub cpu: Option<(f64, f64)>,
    /// One expert's copy across the link, in ns.
    pub link: f64,
    /// A batch's measured time per layer with host-side experts, in ns, when
    /// prompts run batch by batch; None before one has.
    pub plain: Option<f64>,
}

impl SpanCosts {
    /// A batch's time, in ns, on the experts past the `held` most routed
    /// ones: the CPU and the link side by side, the CPU taking the least
    /// routed first while that ends sooner, as the kernel does.
    pub fn rest(&self, held: usize) -> f64 {
        let left: Vec<f64> = self.shares.iter().skip(held).map(|&s| f64::from(s) * self.pairs).collect();
        // An expert expecting p pairs is routed at all with probability 1 - e^-p.
        let routed = |p: f64| 1.0 - (-p).exp();
        let (mut cpu, mut link) = (0.0f64, left.iter().map(|&p| routed(p) * self.link).sum::<f64>());
        if let Some((expert, pair)) = self.cpu {
            for &p in left.iter().rev() {
                let (c, l) = (cpu + routed(p) * expert + p * pair, link - routed(p) * self.link);
                if c.max(l) >= cpu.max(link) {
                    break;
                }
                (cpu, link) = (c, l);
            }
        }
        cpu.max(link)
    }
}

/// Whether `one` area, or `two` of that many experts each, is worth a span
/// for a layer with `most` host-side experts.
pub fn fits(most: usize, one: usize, two: usize) -> (bool, bool) {
    (most > 0 && one * 2 >= most, most > 0 && two * 4 >= most)
}

/// The areas for a span of `batches`: how many experts each holds and how
/// many there are, or None when neither fits or pays. `one` and `two` are the
/// experts an area could hold alone and as one of a pair.
pub fn choose(most: usize, one: usize, two: usize, batches: usize, costs: &SpanCosts) -> Option<(usize, usize)> {
    let (fits_one, fits_two) = fits(most, one, two);
    let (n, none) = (batches as f64, costs.rest(0));
    // A pair's layer takes at least its copies: they must end within what the
    // batches take without a span (at least their experts, until measured).
    let pays_two = fits_two && two as f64 * costs.link <= n * costs.plain.map_or(none, |p| p.max(none));
    // A single area adds its copies to the path and saves the experts it holds.
    let pays_one = fits_one && one as f64 * costs.link <= n * (none - costs.rest(one));
    match (pays_one, pays_two) {
        (false, false) => None,
        (true, false) => Some((one, 1)),
        (false, true) => Some((two, 2)),
        // A pair hides its copies behind the kernels; a single area pays
        // them on the path, but leaves less to every batch.
        (true, true) => {
            let extra = batches as f64 * (costs.rest(two) - costs.rest(one));
            Some(if two >= one || extra < one as f64 * costs.link { (two, 2) } else { (one, 1) })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 360 host-side experts, a few of them taking most of the routings.
    fn costs(cpu: Option<(f64, f64)>) -> SpanCosts {
        let raw: Vec<f32> = (0..360).map(|i| (-(i as f32) / 60.0).exp()).collect();
        let sum: f32 = raw.iter().sum();
        SpanCosts { shares: raw.iter().map(|x| 0.5 * x / sum).collect(), pairs: 10240.0, cpu, link: 160_000.0,
            plain: None }
    }

    #[test]
    fn rest_falls_with_the_experts_held_and_with_the_cpu() {
        let (with, without) = (costs(Some((25_000.0, 15_000.0))), costs(None));
        let mut last = f64::MAX;
        for held in [0, 60, 120, 240, 360] {
            let r = with.rest(held);
            assert!(r <= last && r <= without.rest(held), "held {held}: {r}");
            last = r;
        }
        assert_eq!(with.rest(360), 0.0);
    }

    #[test]
    fn a_pair_wins_short_spans_and_one_whole_area_long_ones() {
        let c = costs(Some((25_000.0, 15_000.0)));
        assert_eq!(choose(360, 360, 120, 3, &c), Some((120, 2)));
        assert_eq!(choose(360, 360, 120, 1000, &c), Some((360, 1)));
        // Room for two whole areas needs no choice.
        assert_eq!(choose(360, 360, 360, 1000, &c), Some((360, 2)));
    }

    #[test]
    fn too_little_vram_gives_no_area() {
        let c = costs(None);
        assert_eq!(choose(360, 170, 85, 4, &c), None);
        assert_eq!(choose(360, 170, 90, 4, &c), Some((90, 2)));
        assert_eq!(choose(360, 180, 80, 4, &c), Some((180, 1)));
        assert_eq!(choose(0, 0, 0, 4, &c), None);
    }

    #[test]
    fn a_slow_link_takes_a_span_only_once_its_batches_repay_the_copies() {
        // PCIe 3.0 x1: 2 ms an expert.
        let mut c = SpanCosts { link: 2_000_000.0, ..costs(Some((25_000.0, 15_000.0))) };
        assert_eq!(choose(360, 120, 100, 2, &c), None);
        assert_eq!(choose(360, 360, 360, 3, &c), None);
        assert!(choose(360, 360, 360, 100, &c).is_some());
        // The measured time of a batch counts the kernels too.
        c.plain = Some(100_000_000.0);
        assert_eq!(choose(360, 120, 100, 2, &c), Some((100, 2)));
        c.plain = Some(90_000_000.0);
        assert_eq!(choose(360, 120, 100, 2, &c), None);
    }
}

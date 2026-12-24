//! The delta-net states take the updates of accepted tokens late.
//!
//! A speculative verify leaves a layer's recurrent state as it was, and the
//! tokens it accepts have to go into it afterwards. A token's update is of rank
//! one but changes the whole matrix: written at every step, the states of
//! Qwen4 Flash-Next's 36 delta-net layers were 226 MB of memory traffic between
//! a verify's last word and the next one's first layer. A verify can as well
//! count the updates in as if their tokens were its own first ones
//! (`delta_verify_kernel`): so they wait in a ring a layer, where the verify
//! left them, accepting tokens only counts them, and the states are written
//! when many have come together, if possible while their GPU has nothing to do
//! but wait for drafts ([`Runtime::late_meanwhile`]).
//!
//! Updates wait between the verifies of one reply only. Whatever else reads or
//! writes a state comes after [`Runtime::late_settle`], with which every reply
//! ends. AIRUN_NO_LATE_STATES=1 writes the states at every step.

use super::*;
use airun_cuda::hybrid::{self, DeltaLate, DeltaLayer};

/// The rings of a GPU's layers.
pub(super) struct LateStates {
    k: DeviceBuffer<f32>,
    delta: DeviceBuffer<f32>,
    decay: DeviceBuffer<f32>,
    /// Tokens accepted into them, the same in every layer.
    held: DeviceBuffer<u32>,
    /// What the kernels over all the layers read, one entry a delta-net layer;
    /// by the model's layers, which entry is whose.
    table: DeviceBuffer<DeltaLayer>,
    places: Vec<Option<usize>>,
    /// Updates waiting once everything queued has run.
    waiting: std::cell::Cell<usize>,
    /// Whether the verify queued last leaves its own there.
    on: std::cell::Cell<bool>,
}

/// Whether delta-net layers of these shapes can wait with their updates.
fn fits(ssm: &crate::config::SsmConfig) -> bool {
    !std::env::var("AIRUN_NO_LATE_STATES").is_ok_and(|v| v.trim() != "0")
        && hybrid::delta_verify_takes(2, ssm.n_k_heads, ssm.n_v_heads, ssm.head_k_dim(), ssm.head_v_dim(), ssm.conv_kernel)
}

/// Floats of a delta-net layer's keys, deltas and decays in its ring.
fn ring_floats(ssm: &crate::config::SsmConfig) -> [usize; 3] {
    [ssm.k_dim(), ssm.v_dim(), ssm.n_v_heads].map(|n| hybrid::delta_late().1 * n)
}

/// VRAM a delta-net layer's ring takes on its GPU.
pub fn late_state_bytes(ssm: &crate::config::SsmConfig) -> u64 {
    if fits(ssm) { 4 * ring_floats(ssm).iter().sum::<usize>() as u64 } else { 0 }
}

impl LateStates {
    fn of(&self, ssm: &crate::config::SsmConfig, place: usize) -> DeltaLate {
        let [k, delta, decay] = ring_floats(ssm).map(|n| n * place);
        DeltaLate { held: self.held.as_ptr(), k: self.k.offset_ptr(k), delta: self.delta.offset_ptr(delta),
            decay: self.decay.offset_ptr(decay) }
    }
}

impl Runtime {
    /// Rings for shard `si`'s delta-net layers, if they can use them.
    pub(super) fn late_states(&self, si: usize) -> Result<Option<LateStates>> {
        let (cfg, st) = (&self.model.config, &self.states[si]);
        let mut places = vec![None; self.model.layers.len()];
        let mut layers = 0;
        for &l in st.layers.iter().filter(|&&l| matches!(self.model.layers[l].block, Block::Linear(_))) {
            places[l] = Some(layers);
            layers += 1;
        }
        let Some(ssm) = cfg.ssm.as_ref().filter(|ssm| layers > 0 && fits(ssm)) else { return Ok(None) };
        device::set_device(st.device)?;
        let [k, delta, decay] = ring_floats(ssm).map(|n| DeviceBuffer::<f32>::new(st.device, n * layers));
        Ok(Some(LateStates {
            k: k?,
            delta: delta?,
            decay: decay?,
            held: DeviceBuffer::zeroed(st.device, 1, &st.stream)?,
            table: DeviceBuffer::new(st.device, layers)?,
            places,
            waiting: std::cell::Cell::new(0),
            on: std::cell::Cell::new(false),
        }))
    }

    /// Before a reply's first verify: the active conversation's states are not
    /// where they were if another one ran in between.
    pub(super) fn late_open(&self) -> Result<()> {
        self.late_settle()?;
        let Some(ssm) = &self.model.config.ssm else { return Ok(()) };
        for st in &self.states {
            let Some(late) = &st.late else { continue };
            device::set_device(st.device)?;
            let mut table = Vec::with_capacity(late.table.len());
            for (local, &l) in st.layers.iter().enumerate() {
                let (Some(place), LayerState::Delta { state, conv }) = (late.places[l], &st.states[local]) else { continue };
                let raw = st.stash.get(local).and_then(|s| s.as_ref()).ok_or_else(|| CoreError::Other(
                    format!("layer {l} has no stash for a speculative verify; this is a bug")))?.raw.as_ptr();
                table.push(DeltaLayer { state: state.as_mut_ptr(), hist: conv.as_mut_ptr(), raw, late: late.of(ssm, place) });
            }
            late.table.copy_from_host_at(0, &table, &st.stream)?;
            late.held.fill_zero(&st.stream)?;
            st.stream.synchronize()?;
        }
        Ok(())
    }

    /// Before a verify of `n` tokens: whether its updates will wait. If not,
    /// it reads the states as they are, and those that wait go in first.
    pub(super) fn late_expect(&self, n: usize) -> Result<()> {
        let (most, room) = hybrid::delta_late();
        let takes = n <= room - most && self.mixed.is_none()
            && self.states.iter().all(|st| st.late.is_some()
                || !st.layers.iter().any(|&l| matches!(self.model.layers[l].block, Block::Linear(_))))
            && self.model.layers.iter().enumerate().all(|(l, w)| !matches!(w.block, Block::Linear(_)) || self.linear_verify(l, n));
        if !takes {
            self.late_settle()?;
        }
        for late in self.states.iter().filter_map(|st| st.late.as_ref()) {
            late.on.set(takes);
        }
        Ok(())
    }

    /// Where the verify being queued finds and leaves the updates of `layer`
    /// on shard `si`.
    pub(super) fn late(&self, si: usize, layer: usize) -> Option<DeltaLate> {
        let late = self.states[si].late.as_ref().filter(|late| late.on.get())?;
        Some(late.of(self.model.config.ssm.as_ref()?, late.places[layer]?))
    }

    /// Whether the updates of the verify queued last wait on shard `si`.
    pub(super) fn late_on(&self, si: usize) -> bool {
        self.states[si].late.as_ref().is_some_and(|late| late.on.get())
    }

    /// Queues the acceptance of that verify's first `m` tokens on shard `si`,
    /// which [`Self::late_accepted`] has to be told of.
    pub(super) fn late_accept(&self, si: usize, m: usize) -> Result<()> {
        let (st, Some(ssm)) = (&self.states[si], &self.model.config.ssm) else { return Ok(()) };
        let Some(late) = &st.late else { return Ok(()) };
        Ok(hybrid::delta_accept(&late.table, late.held.as_mut_ptr(), m, ssm.qkv_dim(), &st.stream)?)
    }

    /// `m` more tokens' updates wait on shard `si`, or go into the states if
    /// the next verify would find too many.
    pub(super) fn late_accepted(&self, si: usize, m: usize) -> Result<()> {
        let Some(late) = self.states[si].late.as_ref().filter(|late| late.on.get()) else { return Ok(()) };
        late.waiting.set(late.waiting.get() + m);
        if late.waiting.get() > hybrid::delta_late().0 { self.late_settle_on(si) } else { Ok(()) }
    }

    /// For when the drafts take the last GPU a while yet, and the others have
    /// nothing to do: their updates go into the states now.
    pub(super) fn late_meanwhile(&self) -> Result<()> {
        (0..self.states.len() - 1).try_for_each(|si| self.late_settle_on(si))
    }

    /// The states are, once the streams get there, as if no update had waited.
    pub(super) fn late_settle(&self) -> Result<()> {
        (0..self.states.len()).try_for_each(|si| self.late_settle_on(si))
    }

    fn late_settle_on(&self, si: usize) -> Result<()> {
        let (st, Some(ssm)) = (&self.states[si], &self.model.config.ssm) else { return Ok(()) };
        let Some(late) = st.late.as_ref().filter(|late| late.waiting.get() > 0) else { return Ok(()) };
        device::set_device(st.device)?;
        hybrid::delta_settle(&late.table, late.held.as_mut_ptr(), ssm.n_k_heads, ssm.n_v_heads, &st.stream)?;
        late.waiting.set(0);
        Ok(())
    }

    /// The states are cleared: what waited for them is not to come.
    pub(super) fn late_forget(&self) {
        for st in &self.states {
            if let Some(late) = &st.late {
                late.waiting.set(0);
                let _ = late.held.fill_zero(&st.stream);
            }
        }
    }
}

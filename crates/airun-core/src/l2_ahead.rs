//! The next layer's weights, read into the L2 cache while a GPU waits.
//!
//! A pass of a few tokens costs what its matrices take to read from VRAM, and
//! while a layer's GPU waits for the experts other processors compute
//! (moe_few.rs) its memory has nothing to do. What it multiplies next is known
//! by then, and a product whose matrix is in the cache takes little more than
//! half of the time. The last blocks of the layer's down products read it
//! (kernels/moe_few.cu); a kernel of its own beside a layer's other work took
//! more from that than it gave. AIRUN_NO_L2_AHEAD=1: every product reads its
//! matrix itself.

use super::*;
use airun_cuda::hybrid::MoeNext;

/// A matrix in VRAM and its bytes.
type Span = (*const std::ffi::c_void, usize);

fn span(w: &GpuTensor) -> Span {
    (w.ptr(), w.rows * w.row_bytes)
}

/// Bytes `device` may read ahead: what stays in its cache until it is used.
pub(super) fn room(device: i32) -> Result<usize> {
    let off = std::env::var("AIRUN_NO_L2_AHEAD").is_ok_and(|v| v.trim() != "0");
    let cache = device::devices()?.iter().find(|d| d.ordinal == device).map_or(0, |d| d.l2_cache_bytes.max(0) as usize);
    // A cache that holds no whole matrix has other uses for its lines.
    Ok(if off || cache < 16 << 20 { 0 } else { cache / 4 * 3 })
}

/// `spans` as moe_down_few reads them while the others' `answers` are out: as
/// much of them as fits in `room`.
pub(super) fn meanwhile(mut room: usize, spans: &[Span], answers: i32) -> Option<MoeNext> {
    let mut next = MoeNext { at: [std::ptr::null(); 3], bytes: [0; 3], answers, pad: 0 };
    for (i, &(at, bytes)) in spans.iter().take(next.at.len()).enumerate() {
        next.at[i] = at;
        next.bytes[i] = bytes.min(room) as u64;
        room -= bytes.min(room);
    }
    (next.bytes[0] > 0).then_some(next)
}

impl Runtime {
    /// What a pass of `n` tokens multiplies after layer `layer` on shard `si`,
    /// the matrix that takes longest first: that of the next layer's mixer,
    /// then its hyper-connections'; behind the last layer the output matrix.
    pub(super) fn spans_after(&self, si: usize, layer: usize, n: usize) -> Vec<Span> {
        let vram = |w: &&GpuTensor| w.ram.is_none();
        let next = self.model.layers.get(layer + 1).filter(|_| self.states[si].layers.contains(&(layer + 1)));
        let Some(w) = next else {
            if layer + 1 != self.model.layers.len() {
                return Vec::new();
            }
            let head = self.shared_head(n).filter(|h| h.shard() == si).map(|h| h.weight());
            let own = (si + 1 == self.states.len()).then(|| self.model.output_tensor());
            return head.or(own).filter(vram).map(span).into_iter().collect();
        };
        // As much as the cache holds passes through it before the rest.
        if let Some(p) = w.ple.as_ref().filter(|_| !self.ple_shared()) {
            return [&p.key, &p.value].into_iter().filter(vram).map(span).collect();
        }
        let mixer = match &w.block {
            Block::Linear(l) => Some(&l.qkv),
            Block::Attention(a) => Some(&a.q),
        };
        let mix = w.hc.as_ref().map(|(mix, _)| [&mix.down, &mix.up]);
        mixer.into_iter().chain(mix.into_iter().flatten()).filter(vram).map(span).collect()
    }
}

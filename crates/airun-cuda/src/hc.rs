//! Hyper-connection and per-layer n-gram embedding kernels (qwen4exp); see
//! `kernels/hc.cu`. Every buffer is f32 and laid out [token][stream][width].

use std::ffi::c_void;

#[cfg(not(airun_cuda))]
use crate::error::CudaError;
use crate::error::Result;
use crate::ffi::{self, Status};
use crate::stream::Stream;

#[cfg(airun_cuda)]
unsafe extern "C" {
    fn airun_rmsnorm_grouped(out: *mut c_void, x: *const c_void, w: *const c_void, d: i32, n_rows: i32,
        group: i32, eps: f32, stream: ffi::Stream) -> Status;
    fn airun_hc_pre(out: *mut c_void, xn: *const c_void, gate: *const c_void, n_tokens: i32, hc: i32, d: i32,
        stream: ffi::Stream) -> Status;
    fn airun_hc_expand(x: *mut c_void, e: *const c_void, n_tokens: i32, hc: i32, d: i32,
        stream: ffi::Stream) -> Status;
    fn airun_silu_scale(x: *mut c_void, n: i32, scale: f32, stream: ffi::Stream) -> Status;
    fn airun_hc_post_half(x: *mut c_void, b: *const c_void, scales: *const c_void, inject: *const c_void, n_tokens: i32,
        hc: i32, d: i32, stream: ffi::Stream) -> ffi::Status;
    fn airun_hc_post(x: *mut c_void, b: *const c_void, inject: *const c_void, n_tokens: i32, hc: i32, d: i32,
        stream: ffi::Stream) -> Status;
    #[allow(clippy::too_many_arguments)]
    fn airun_rmsnorm_grouped_fused(out: *mut c_void, q8: *mut c_void, parts: *mut c_void, x: *const c_void,
        w: *const c_void, inject: *const c_void, d: i32, n_rows: i32, group: i32, eps: f32,
        stream: ffi::Stream) -> Status;
    fn airun_silu_scale_q8(x: *mut c_void, q8: *mut c_void, n: i32, scale: f32, stream: ffi::Stream) -> Status;
    fn airun_hc_post_parts(x: *mut c_void, b: *const c_void, parts: *const c_void, n_tokens: i32, hc: i32, d: i32,
        more: *const *const c_void, stream: ffi::Stream) -> Status;
    fn airun_hc_mix_takes(d: i32, rank: i32, n_tokens: i32) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn airun_hc_mix(x: *mut c_void, b: *const c_void, more: *const *const c_void, was: *const c_void,
        parts: *mut c_void, xn: *mut c_void, q8: *mut c_void, lo: *mut c_void, out: *mut c_void, gamma: *const c_void,
        inject: *const c_void, down: *const c_void, up: *const c_void, d: i32, rank: i32, n_tokens: i32, eps: f32,
        stream: ffi::Stream) -> Status;
    fn airun_head_input(q8: *mut c_void, e: *const c_void, enorm: *const c_void, h: *const c_void, hnorm: *const c_void,
        n_tokens: i32, d: i32, eps: f32, whole: i32, stream: ffi::Stream) -> Status;
    fn airun_ple_gate(gated: *mut c_void, key: *const c_void, query: *const c_void, value: *const c_void,
        n_tokens: i32, hc: i32, d: i32, stream: ffi::Stream) -> Status;
    fn airun_ple_conv(x: *mut c_void, gated: *const c_void, xn: *const c_void, hist: *mut c_void,
        scratch: *mut c_void, w: *const c_void, n_tokens: i32, ch: i32, kernel: i32, dil: i32, advance: i32,
        stream: ffi::Stream) -> Status;
    fn airun_ple_hist_advance(xn: *const c_void, hist: *mut c_void, scratch: *mut c_void, n_tokens: i32, ch: i32,
        kernel: i32, dil: i32, stream: ffi::Stream) -> Status;
}

macro_rules! call {
    ($e:expr, $($unused:expr),*) => {{
        #[cfg(airun_cuda)]
        // SAFETY: the callers' doc comments state the buffer sizes each kernel
        // reads and writes; every pointer comes from a live DeviceBuffer.
        unsafe { ffi::check($e) }
        #[cfg(not(airun_cuda))]
        {
            $( let _ = &$unused; )*
            Err(CudaError::NotBuiltWithCuda)
        }
    }};
}

/// RMSNorm of `n_rows` rows of `d`; row r scales by gamma `r % group` of `w`
/// ([group * d]).
pub fn rmsnorm_grouped(out: *mut c_void, x: *const c_void, w: *const c_void, d: usize, n_rows: usize,
    group: usize, eps: f32, stream: &Stream) -> Result<()> {
    call!(airun_rmsnorm_grouped(out, x, w, d as i32, n_rows as i32, group as i32, eps, stream.raw()),
        out, x, w, d, n_rows, group, eps, stream)
}

/// `out[t] = mean_c(xn[t][c] * sigmoid(gate[t][c]))`: out is [n][d], xn and
/// gate [n][hc][d].
pub fn hc_pre(out: *mut c_void, xn: *const c_void, gate: *const c_void, n_tokens: usize, hc: usize, d: usize,
    stream: &Stream) -> Result<()> {
    call!(airun_hc_pre(out, xn, gate, n_tokens as i32, hc as i32, d as i32, stream.raw()),
        out, xn, gate, n_tokens, hc, d, stream)
}

/// `x[t][c] = e[t]` for every stream c: x [n][hc][d], e [n][d].
pub fn hc_expand(x: *mut c_void, e: *const c_void, n_tokens: usize, hc: usize, d: usize, stream: &Stream)
    -> Result<()> {
    call!(airun_hc_expand(x, e, n_tokens as i32, hc as i32, d as i32, stream.raw()), x, e, n_tokens, hc, d, stream)
}

/// Whether [`rmsnorm_grouped_fused`] takes rows of `d` in groups of `group`
/// at these addresses (null for the outputs it is not asked for).
pub fn rmsnorm_grouped_fused_takes(d: usize, group: usize, out: *const c_void, x: *const c_void,
    w: *const c_void, inject: *const c_void) -> bool {
    // FOR_EACH_NORM_SHAPE in hc.cu.
    (matches!(d / 1024, 1..=6 | 8) && d % 1024 == 0 || matches!(d, 1280 | 2560 | 3840)) && (1..=4).contains(&group)
        && (out as usize | x as usize | w as usize | inject as usize) % 16 == 0
}

/// [`rmsnorm_grouped`] that also writes, into `q8` unless null, the rows as
/// Q8 activation blocks (what `ops::quantize_act` would write: `n_rows * d / 32`
/// blocks), and, into `parts` unless null, each row's share of the inject
/// matvec: `parts[row][j]` = row `j` of `inject` (BF16, `[group][group * d]`)
/// over the row's stream's `d` columns, `[n_rows][group]` floats in all, which
/// [`hc_post_parts`] sums over the streams. See [`rmsnorm_grouped_fused_takes`].
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_grouped_fused(out: *mut c_void, q8: *mut c_void, parts: *mut c_void, x: *const c_void,
    w: *const c_void, inject: *const c_void, d: usize, n_rows: usize, group: usize, eps: f32,
    stream: &Stream) -> Result<()> {
    call!(airun_rmsnorm_grouped_fused(out, q8, parts, x, w, inject, d as i32, n_rows as i32, group as i32, eps,
        stream.raw()), out, q8, parts, x, w, inject, d, n_rows, group, eps, stream)
}

/// [`silu_scale`] that also writes the result's Q8 activation blocks into
/// `q8` (`n / 32` blocks; `n` a multiple of 32), unless `q8` is null.
pub fn silu_scale_q8(x: *mut c_void, q8: *mut c_void, n: usize, scale: f32, stream: &Stream) -> Result<()> {
    call!(airun_silu_scale_q8(x, q8, n as i32, scale, stream.raw()), x, q8, n, scale, stream)
}

/// [`hc_post`] with the inject logits given as [`rmsnorm_grouped_fused`]'s
/// per-stream parts, `[n_tokens][hc][hc]`. `more`: further rows shaped as `b`
/// to add to it, or null.
#[allow(clippy::too_many_arguments)]
pub fn hc_post_parts(x: *mut c_void, b: *const c_void, parts: *const c_void, n_tokens: usize, hc: usize, d: usize,
    more: [*const c_void; 3], stream: &Stream) -> Result<()> {
    call!(airun_hc_post_parts(x, b, parts, n_tokens as i32, hc as i32, d as i32, more.as_ptr(), stream.raw()),
        x, b, parts, n_tokens, hc, d, more, stream)
}

/// Whether [`mix`] takes `n_tokens` rows of four streams of `d` through
/// projections of rank `rank`, given a mix's norm and inject weights.
pub fn mix_takes(d: usize, rank: usize, n_tokens: usize, [gamma, inject]: [*const c_void; 2]) -> bool {
    if (gamma as usize | inject as usize) % 16 != 0 {
        return false;
    }
    #[cfg(airun_cuda)]
    // SAFETY: only looks at the numbers.
    return unsafe { airun_hc_mix_takes(d as i32, rank as i32, n_tokens as i32) != 0 };
    #[cfg(not(airun_cuda))]
    {
        let _ = (d, rank, n_tokens);
        false
    }
}

/// What [`mix`] reads and writes; n tokens, four streams of d.
pub struct Mix {
    /// `[n][4][d]`: the streams, to which the block's output is added first.
    pub x: *mut c_void,
    /// That output `[n][d]`, or null, and further rows to add to it, or null.
    pub b: *const c_void,
    pub more: [*const c_void; 3],
    /// `[n][4][4]`: the stream weights the mix before this one left for them...
    pub was: *const c_void,
    /// ... and this one leaves, unless null. Not the same buffer.
    pub parts: *mut c_void,
    /// Scratch: `[n][4][d]` and `[n][rank]` floats.
    pub xn: *mut c_void,
    pub lo: *mut c_void,
    /// `[n * 4 * d]` values' Q8 activation blocks; those of `out` at the end.
    pub q8: *mut c_void,
    /// `[n][d]`: the mix.
    pub out: *mut c_void,
    /// `[4 * d]` floats, `[4][4 * d]` BF16 (or null, with `parts`), then the
    /// projections, `[rank][4 * d]` and `[4 * d][rank]` Q8_0.
    pub gamma: *const c_void,
    pub inject: *const c_void,
    pub down: *const c_void,
    pub up: *const c_void,
}

/// The MTP head's input as Q8 activation blocks, `[n][4][2 * d]`: beside each
/// of a token's four streams (`h`, `[n][4][d]`, normed under `hnorm`, `[4 * d]`)
/// its embedding (`e`, `[n][d]`, under `enorm`). `whole`: one RMS over all of
/// a token's streams instead of one each. Shapes as [`mix_takes`].
#[allow(clippy::too_many_arguments)]
pub fn head_input(q8: *mut c_void, e: *const c_void, enorm: *const c_void, h: *const c_void, hnorm: *const c_void,
    n_tokens: usize, d: usize, eps: f32, whole: bool, stream: &Stream) -> Result<()> {
    call!(airun_head_input(q8, e, enorm, h, hnorm, n_tokens as i32, d as i32, eps, whole as i32, stream.raw()),
        q8, e, enorm, h, hnorm, n_tokens, d, eps, whole, stream)
}

/// The combine of a block's output, then a whole mix, see `kernels/hc_mix.cu`.
pub fn mix(m: &Mix, d: usize, rank: usize, n_tokens: usize, eps: f32, stream: &Stream) -> Result<()> {
    call!(airun_hc_mix(m.x, m.b, m.more.as_ptr(), m.was, m.parts, m.xn, m.q8, m.lo, m.out, m.gamma, m.inject, m.down,
        m.up, d as i32, rank as i32, n_tokens as i32, eps, stream.raw()), m, d, rank, n_tokens, eps, stream)
}

/// `x = silu(x * scale)` over `n` floats.
pub fn silu_scale(x: *mut c_void, n: usize, scale: f32, stream: &Stream) -> Result<()> {
    call!(airun_silu_scale(x, n as i32, scale, stream.raw()), x, n, scale, stream)
}

/// `x[t][c] += b[t] * 2 sigmoid(inject[t][c] / hc)`: x [n][hc][d], b [n][d],
/// inject [n][hc].
pub fn hc_post(x: *mut c_void, b: *const c_void, inject: *const c_void, n_tokens: usize, hc: usize, d: usize,
    stream: &Stream) -> Result<()> {
    call!(airun_hc_post(x, b, inject, n_tokens as i32, hc as i32, d as i32, stream.raw()),
        x, b, inject, n_tokens, hc, d, stream)
}

/// [`hc_post`] with b in halves, row t of them over `scales[t]` (pool::pack).
#[allow(clippy::too_many_arguments)]
pub fn hc_post_half(x: *mut c_void, b: *const c_void, scales: *const c_void, inject: *const c_void, n_tokens: usize,
    hc: usize, d: usize, stream: &Stream) -> Result<()> {
    call!(airun_hc_post_half(x, b, scales, inject, n_tokens as i32, hc as i32, d as i32, stream.raw()),
        x, b, scales, inject, n_tokens, hc, d, stream)
}

/// The PLE gate: gated [n][hc][d] from key and query [n][hc][d] and value [n][d].
pub fn ple_gate(gated: *mut c_void, key: *const c_void, query: *const c_void, value: *const c_void,
    n_tokens: usize, hc: usize, d: usize, stream: &Stream) -> Result<()> {
    call!(airun_ple_gate(gated, key, query, value, n_tokens as i32, hc as i32, d as i32, stream.raw()),
        gated, key, query, value, n_tokens, hc, d, stream)
}

/// `x += gated + silu(dilated causal conv of xn)`, all [n][ch]; `hist` holds
/// the previous (kernel-1)*dil rows of xn and, with `advance`, is advanced
/// through `scratch` of the same size.
#[allow(clippy::too_many_arguments)]
pub fn ple_conv(x: *mut c_void, gated: *const c_void, xn: *const c_void, hist: *mut c_void, scratch: *mut c_void,
    w: *const c_void, n_tokens: usize, ch: usize, kernel: usize, dil: usize, advance: bool, stream: &Stream)
    -> Result<()> {
    call!(airun_ple_conv(x, gated, xn, hist, scratch, w, n_tokens as i32, ch as i32, kernel as i32, dil as i32,
        advance as i32, stream.raw()), x, gated, xn, hist, scratch, w, n_tokens, ch, kernel, dil, advance, stream)
}

/// `hist` (the previous (kernel-1)*dil rows of the conv input) advanced over
/// `n_tokens` rows of xn [n][ch], through `scratch` of its size: what
/// [`ple_conv`] with `advance` does to it, for a commit after a verify.
#[allow(clippy::too_many_arguments)]
pub fn ple_hist_advance(xn: *const c_void, hist: *mut c_void, scratch: *mut c_void, n_tokens: usize, ch: usize,
    kernel: usize, dil: usize, stream: &Stream) -> Result<()> {
    call!(airun_ple_hist_advance(xn, hist, scratch, n_tokens as i32, ch as i32, kernel as i32, dil as i32,
        stream.raw()), xn, hist, scratch, n_tokens, ch, kernel, dil, stream)
}

//! Kernels for hybrid SSM/attention models and mixture-of-experts layers.
//!
//! These back the Qwen3-Next family: linear-attention layers whose state is a
//! fixed-size matrix per head, gated softmax-attention layers, and MoE feed
//! forwards that run only the experts a token routes to.

use std::ffi::c_void;

use crate::error::{CudaError, Result};
use crate::ffi::{self, Status};
use crate::ops::KernelType;
use crate::stream::Stream;

#[cfg(airun_cuda)]
unsafe extern "C" {
    fn airun_causal_conv1d(
        x: *mut c_void,
        weight: *const c_void,
        state: *mut c_void,
        n_tokens: i32,
        channels: i32,
        kernel: i32,
        apply_silu: i32,
        reverse: i32,
        keep_state: i32,
        stream: ffi::Stream,
    ) -> Status;

    fn airun_l2norm(x: *mut c_void, rows: i32, head_dim: i32, eps: f32, stream: ffi::Stream) -> Status;

    fn airun_causal_conv1d_rows(x: *mut c_void, weight: *const c_void, states: *const *mut c_void,
        rows: i32, channels: i32, kernel: i32, apply_silu: i32, reverse: i32, stream: ffi::Stream) -> Status;

    fn airun_delta_rule_rows(states: *const *mut c_void, q: *const c_void, k: *const c_void,
        v: *const c_void, decay: *const c_void, beta: *const c_void, out: *mut c_void, rows: i32,
        n_k_heads: i32, n_v_heads: i32, head_k_dim: i32, head_v_dim: i32, stream: ffi::Stream) -> Status;

    fn airun_moe_work_bytes() -> u64;
    fn airun_moe_few_takes(gate_type: i32, down_type: i32, n_tokens: i32, top_k: i32, k: i32, ff: i32) -> i32;
    fn airun_moe_ahead(p: *const MoePost, x: *const c_void, q8: *const c_void, n_embd: i32, stream: ffi::Stream)
        -> Status;
    fn airun_moe_route_few(p: *const MoePost, logits: *const c_void, n_experts: i32, normalize: i32,
        stream: ffi::Stream) -> Status;
    fn airun_moe_answers(a: *const MoeAsk, stream: ffi::Stream) -> Status;
    fn airun_moe_sum(y: *mut c_void, a: *const c_void, b: *const c_void, c: *const c_void, n: i32, stream: ffi::Stream)
        -> Status;
    fn airun_moe_shared_takes(gate: i32, up: i32, down: i32, router: i32) -> i32;
    fn airun_moe_gate_up_few(type_id: i32, work: *mut c_void, xq: *const c_void, h: *mut c_void, k: i32, ff: i32,
        n_tokens: i32, top_k: i32, row_bytes: u64, sg: f32, su: f32, gse: *const c_void, shared: *const MoeShared,
        x: *const c_void, stream: ffi::Stream) -> Status;
    fn airun_moe_down_send(type_id: i32, work: *mut c_void, h: *const c_void, hq: *mut c_void, mbox: *mut c_void,
        ff: i32, n_embd: i32, n_tokens: i32, top_k: i32, row_bytes: u64, stream: ffi::Stream) -> Status;
    fn airun_moe_down_few(type_id: i32, work: *const c_void, h: *const c_void, hq: *mut c_void, y: *mut c_void,
        ff: i32, n_embd: i32, n_tokens: i32, top_k: i32, row_bytes: u64, first: i32, shared: *const MoeShared,
        next: *const MoeNext, stream: ffi::Stream) -> Status;

    fn airun_delta_verify_takes(n_tokens: i32, n_k_heads: i32, n_v_heads: i32, head_k: i32, head_v: i32, taps: i32)
        -> i32;
    #[allow(clippy::too_many_arguments)]
    fn airun_delta_verify(state: *const c_void, x: *const c_void, weight: *const c_void, hist: *const c_void,
        decay: *const c_void, beta: *const c_void, q: *mut c_void, k: *mut c_void, v: *mut c_void, out: *mut c_void,
        late: *const DeltaLate, q_at: i32, k_at: i32, v_at: i32, n_tokens: i32, n_k_heads: i32, n_v_heads: i32, eps: f32,
        q_scale: f32, stream: ffi::Stream) -> Status;
    fn airun_delta_late(room: *mut i32) -> i32;
    fn airun_delta_accept(layers: *const c_void, n_layers: i32, held: *mut c_void, n: i32, channels: i32,
        stream: ffi::Stream) -> Status;
    fn airun_delta_settle(layers: *const c_void, n_layers: i32, held: *mut c_void, n_k_heads: i32, n_v_heads: i32,
        stream: ffi::Stream) -> Status;
    #[allow(clippy::too_many_arguments)]
    fn airun_rmsnorm_gated_q8(x: *mut c_void, q8: *mut c_void, weight: *const c_void, gate: *const c_void, n: i32,
        rows: i32, eps: f32, sigmoid_gate: i32, stream: ffi::Stream) -> Status;
    fn airun_delta_inputs(x: *const c_void, weight: *const c_void, state: *const c_void, q: *mut c_void,
        k: *mut c_void, v: *mut c_void, q_at: i32, k_at: i32, v_at: i32, n_tokens: i32, n_k_heads: i32,
        n_v_heads: i32, head: i32, channels: i32, kernel: i32, eps: f32, q_scale: f32, stream: ffi::Stream)
        -> Status;
    fn airun_causal_conv1d_oop(x: *const c_void, out: *mut c_void, weight: *const c_void,
        state: *mut c_void, n_tokens: i32, channels: i32, kernel: i32, apply_silu: i32,
        reverse: i32, keep_state: i32, stream: ffi::Stream) -> Status;

    fn airun_conv_state_push(x: *const c_void, state: *mut c_void, n_tokens: i32, channels: i32, kernel: i32,
        stream: ffi::Stream) -> Status;

    fn airun_delta_gates(
        a: *const c_void,
        b: *const c_void,
        a_log: *const c_void,
        dt_bias: *const c_void,
        decay_out: *mut c_void,
        beta_out: *mut c_void,
        n_tokens: i32,
        n_v_heads: i32,
        stream: ffi::Stream,
    ) -> Status;

    fn airun_delta_rule(
        state: *mut c_void,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        decay: *const c_void,
        beta: *const c_void,
        out: *mut c_void,
        n_tokens: i32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_k_dim: i32,
        head_v_dim: i32,
        keep_state: i32,
        stream: ffi::Stream,
    ) -> Status;

    fn airun_rmsnorm_gated(
        x: *mut c_void,
        weight: *const c_void,
        gate: *const c_void,
        n: i32,
        rows: i32,
        eps: f32,
        gate_first: i32,
        sigmoid_gate: i32,
        stream: ffi::Stream,
    ) -> Status;

    fn airun_sigmoid_gate_q8(x: *const c_void, gate: *const c_void, q8: *mut c_void, n: i32, step: i32, rows: i32,
        stream: ffi::Stream) -> ffi::Status;
    fn airun_split_head_gate(
        src: *const c_void,
        value: *mut c_void,
        gate: *mut c_void,
        n_tokens: i32,
        n_heads: i32,
        head_dim: i32,
        interleaved: i32,
        stream: ffi::Stream,
    ) -> Status;

    fn airun_sigmoid_gate(out: *mut c_void, gate: *const c_void, n: i64, stream: ffi::Stream) -> Status;

    fn airun_split_qkv_grouped(
        src: *const c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        n_tokens: i32,
        n_k_heads: i32,
        head_k: i32,
        head_v: i32,
        v_per_k: i32,
        stream: ffi::Stream,
    ) -> Status;

    fn airun_slice_columns(
        src: *const c_void,
        dst: *mut c_void,
        n_tokens: i32,
        src_width: i32,
        offset: i32,
        width: i32,
        stream: ffi::Stream,
    ) -> Status;

    fn airun_moe_router(
        logits: *const c_void,
        out_ids: *mut c_void,
        out_weights: *mut c_void,
        n_tokens: i32,
        n_experts: i32,
        top_k: i32,
        normalize: i32,
        stream: ffi::Stream,
    ) -> Status;

    fn airun_moe_gate_up(
        type_id: i32,
        gate_w: *const c_void,
        up_w: *const c_void,
        x: *const c_void,
        ids: *const c_void,
        h: *mut c_void,
        k: i32,
        ff: i32,
        n_tokens: i32,
        top_k: i32,
        row_bytes: u64,
        expert_stride: u64,
        q8: *mut c_void,
        sg: f32,
        su: f32,
        gse: *const c_void,
        stream: ffi::Stream,
    ) -> Status;

    fn airun_moe_down(
        type_id: i32,
        down_w: *const c_void,
        h: *const c_void,
        ids: *const c_void,
        weights: *const c_void,
        y: *mut c_void,
        ff: i32,
        n_embd: i32,
        n_tokens: i32,
        top_k: i32,
        row_bytes: u64,
        expert_stride: u64,
        q8: *mut c_void,
        stream: ffi::Stream,
    ) -> Status;

    fn airun_moe_gate_up_tab(type_id: i32, gate_w: *const c_void, up_w: *const c_void, x: *const c_void,
        ids: *const c_void, h: *mut c_void, k: i32, ff: i32, n_tokens: i32, top_k: i32, row_bytes: u64,
        expert_stride: u64, gate_tab: *const c_void, up_tab: *const c_void, sidx: *const c_void,
        gate_stage: *const c_void, up_stage: *const c_void, only: i32, q8: *mut c_void, sg: f32, su: f32,
        gse: *const c_void, stream: ffi::Stream) -> Status;
    fn airun_moe_expert_scale(weights: *mut c_void, ids: *const c_void, a: *const c_void, b: *const c_void,
        n: i32, stream: ffi::Stream) -> Status;
    fn airun_moe_down_tab(type_id: i32, down_w: *const c_void, h: *const c_void, ids: *const c_void,
        weights: *const c_void, y: *mut c_void, ff: i32, n_embd: i32, n_tokens: i32, top_k: i32, row_bytes: u64,
        expert_stride: u64, down_tab: *const c_void, sidx: *const c_void, down_stage: *const c_void,
        only: i32, first: i32, q8: *mut c_void, stream: ffi::Stream) -> Status;
    fn airun_moe_q8_scratch_bytes(k: i32, top_k: i32, ff: i32) -> u64;
    fn airun_moe_q8_takes(type_id: i32, n_tokens: i32) -> i32;
    fn airun_moe_stage_plan(ids: *const c_void, n_ids: i32, resident: *const c_void, n_experts: i32,
        sidx: *mut c_void, list: *mut c_void, n_list: *mut c_void, moves: *mut c_void, counts: *mut c_void,
        stream: ffi::Stream) -> Status;
    fn airun_moe_move(jobs: *const c_void, n_jobs: i32, blocks: i32, stream: ffi::Stream) -> Status;
    fn airun_moe_quantize_rows(x: *const c_void, q8: *mut c_void, n_tokens: i32, k: i32, stream: ffi::Stream) -> Status;
    fn airun_moe_stage_copy(tab: *const c_void, list: *const c_void, n_list: *const c_void, first: *const c_void,
        stage: *mut c_void, stride: u64, cap: i32, stream: ffi::Stream) -> Status;
    fn airun_moe_stage_plan_pre(ids: *const c_void, n_ids: i32, resident: *const c_void, n_experts: i32,
        pre_list: *const c_void, n_pre: *const c_void, sidx: *mut c_void, list: *mut c_void, n_list: *mut c_void,
        first: *mut c_void, stats: *mut c_void, stream: ffi::Stream) -> Status;
    fn airun_moe_count(ids: *const c_void, counts: *mut c_void, n: i32, stream: ffi::Stream) -> Status;
    fn airun_moe_cpu_post(ids: *const c_void, weights: *const c_void, sidx: *mut c_void, n_list: *const c_void,
        n_copy: *mut c_void, keep: i32, top_k: i32, n_tokens: i32, gate_tab: *const c_void, up_tab: *const c_void,
        down_tab: *const c_void, x: *const c_void, n_embd: i32, seq: *mut c_void, layer: i32, mbox: *mut c_void,
        gse: *const c_void, stream: ffi::Stream) -> Status;
    fn airun_moe_cpu_wait(seq: *const c_void, mbox: *mut c_void, y: *mut c_void, plus: *const c_void, n_embd: i32,
        sidx: *mut c_void, top_k: i32, n_tokens: i32, stream: ffi::Stream) -> Status;
    fn airun_moe_grouped_mma(n_tokens: i32, k: i32, ff: i32, gate_row_bytes: u64, down_row_bytes: u64) -> i32;
    fn airun_moe_cpu_pf_post(offsets: *const c_void, perm: *const c_void, weights: *const c_void,
        ids: *const c_void, resident: *const c_void, gate_tab: *const c_void, up_tab: *const c_void,
        down_tab: *const c_void, gse: *const c_void, x: *const c_void, n_tokens: i32, top_k: i32, n_experts: i32,
        n_embd: i32, layer: i32, pf: *const MoeCpuPf, stream: ffi::Stream) -> Status;
    fn airun_moe_cpu_pf_wait(ids: *const c_void, weights: *mut c_void, n_tokens: i32, top_k: i32, n_experts: i32,
        pf: *const MoeCpuPf, stream: ffi::Stream) -> Status;
    fn airun_moe_cpu_pf_add(y: *mut c_void, n_tokens: i32, n_embd: i32, pf: *const MoeCpuPf,
        stream: ffi::Stream) -> Status;
    fn airun_moe_copy_jobs(src: *const c_void, dst: *const c_void, start: *const c_void, n_jobs: i32, blocks: i32,
        stream: ffi::Stream) -> Status;
    fn airun_moe_swap_jobs(a: *const c_void, b: *const c_void, start: *const c_void, n_jobs: i32, blocks: i32,
        stream: ffi::Stream) -> Status;
    fn airun_moe_sort(ids: *const c_void, n: i32, n_experts: i32, scratch: *mut c_void, offsets: *mut c_void,
        perm: *mut c_void, stream: ffi::Stream) -> Status;
    fn airun_moe_grouped(gate_type: i32, down_type: i32, gate_tab: *const c_void, up_tab: *const c_void,
        down_tab: *const c_void, gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
        gate_stride: u64, down_stride: u64, x: *const c_void, perm: *const c_void, offsets: *const c_void,
        weights: *const c_void, h: *mut c_void, ypair: *mut c_void, y: *mut c_void, k: i32, ff: i32,
        n_tokens: i32, top_k: i32, n_experts: i32, gate_row_bytes: u64, down_row_bytes: u64,
        gate_res: *const c_void, down_res: *const c_void, xh: *mut c_void, side: ffi::Stream, ev_fork: *mut c_void,
        ev_join: *mut c_void, sg: f32, su: f32, gse: *const c_void, phase: i32, stream: ffi::Stream) -> Status;
    fn airun_moe_mmq_supported(gate_type: i32, down_type: i32, gate_w: *const c_void, up_w: *const c_void,
        down_w: *const c_void, gate_stride: u64, down_stride: u64, gate_row_bytes: u64, down_row_bytes: u64,
        k: i32, ff: i32) -> i32;
    fn airun_moe_mmq(gate_type: i32, down_type: i32, gate_w: *const c_void, up_w: *const c_void,
        down_w: *const c_void, gate_stride: u64, down_stride: u64, gate_row_bytes: u64, down_row_bytes: u64,
        x: *const c_void, xq: *mut c_void, perm: *const c_void, offsets: *const c_void, h: *mut c_void,
        hq: *mut c_void, ypair: *mut c_void, k: i32, ff: i32, n_tokens: i32, top_k: i32, n_experts: i32,
        gate_escale: *const c_void, gate_scale: f32, up_scale: f32, stream: ffi::Stream) -> Status;

    fn airun_sigmoid_scale_rows(
        x: *mut c_void,
        logit: *const c_void,
        n_tokens: i32,
        width: i32,
        stream: ffi::Stream,
    ) -> Status;
}

/// Every entry point degrades to the same error without compiled kernels.
/// Only expanded in builds without them.
#[cfg_attr(airun_cuda, allow(unused_macros))]
macro_rules! needs_cuda {
    ($($unused:expr),* $(,)?) => {{
        $( let _ = $unused; )*
        return Err(CudaError::NotBuiltWithCuda);
    }};
}

fn bad_arg(what: impl Into<String>) -> CudaError {
    CudaError::Runtime {
        code: -1,
        name: "AIRUN_BAD_ARG".into(),
        message: what.into(),
    }
}

/// Causal depthwise convolution over `channels`, updating `state` in place.
///
/// `state` holds the previous `kernel - 1` values per channel, which is what
/// makes single-token decoding produce the same result as a full-sequence pass.
///
/// `reverse` flips which end of the tap window the current token multiplies --
/// the difference between a convolution and a correlation, which no shape check
/// can tell apart.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d(
    x: *mut c_void,
    weight: *const c_void,
    state: *mut c_void,
    n_tokens: usize,
    channels: usize,
    kernel: usize,
    apply_silu: bool,
    reverse: bool,
    stream: &Stream,
) -> Result<()> {
    causal_conv1d_ex(x, weight, state, n_tokens, channels, kernel, apply_silu, reverse, true, stream)
}

/// [`causal_conv1d`]; with `keep_state` false the history is read but not
/// advanced, for a speculative verify whose tokens may be rejected.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_ex(
    x: *mut c_void,
    weight: *const c_void,
    state: *mut c_void,
    n_tokens: usize,
    channels: usize,
    kernel: usize,
    apply_silu: bool,
    reverse: bool,
    keep_state: bool,
    stream: &Stream,
) -> Result<()> {
    if !(1..=8).contains(&kernel) {
        return Err(bad_arg(format!(
            "convolution kernel width {kernel} is outside the supported 1..=8"
        )));
    }
    #[cfg(airun_cuda)]
    // SAFETY: `x` holds n_tokens * channels floats, `weight` channels * kernel,
    // and `state` channels * (kernel - 1).
    unsafe {
        ffi::check(airun_causal_conv1d(
            x,
            weight,
            state,
            n_tokens as i32,
            channels as i32,
            kernel as i32,
            apply_silu as i32,
            reverse as i32,
            keep_state as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(x, weight, state, n_tokens, channels, apply_silu, reverse, keep_state, stream)
}

/// [`causal_conv1d_ex`] out of place: `x` is read, `out` written, and the
/// work is parallel over tokens too. Same arithmetic, same results.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_oop(x: *const c_void, out: *mut c_void, weight: *const c_void, state: *mut c_void,
    n_tokens: usize, channels: usize, kernel: usize, apply_silu: bool, reverse: bool, keep_state: bool,
    stream: &Stream) -> Result<()> {
    if !(1..=8).contains(&kernel) {
        return Err(bad_arg(format!("convolution kernel width {kernel} is outside the supported 1..=8")));
    }
    #[cfg(airun_cuda)]
    // SAFETY: x and out hold n_tokens * channels floats each and do not overlap;
    // weight channels * kernel; state channels * (kernel - 1).
    unsafe {
        ffi::check(airun_causal_conv1d_oop(x, out, weight, state, n_tokens as i32, channels as i32,
            kernel as i32, apply_silu as i32, reverse as i32, keep_state as i32, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(x, out, weight, state, n_tokens, channels, apply_silu, reverse, keep_state, stream)
}

/// A few tokens' queries, keys and values from their projections `x` in one
/// launch: [`causal_conv1d_oop`] with SiLU, the split at the channels `at`,
/// [`l2norm`] of queries and keys and the queries' scale, bit for bit. Heads
/// of one width; the history `state` is only read.
#[allow(clippy::too_many_arguments)]
pub fn delta_inputs(x: *const c_void, weight: *const c_void, state: *const c_void, q: *mut c_void, k: *mut c_void,
    v: *mut c_void, at: [usize; 3], n_tokens: usize, n_k_heads: usize, n_v_heads: usize, head: usize, kernel: usize,
    eps: f32, q_scale: f32, stream: &Stream) -> Result<()> {
    if !(1..=8).contains(&kernel) || head == 0 || head % 32 != 0 || head > 1024 {
        return Err(bad_arg(format!("a delta-net head of {head} values under a convolution of {kernel} is outside \
            what the fused inputs take")));
    }
    let channels = (2 * n_k_heads + n_v_heads) * head;
    #[cfg(airun_cuda)]
    // SAFETY: x holds n_tokens * channels floats, weight channels * kernel, state channels * (kernel - 1); q, k and v
    // n_tokens times their heads.
    unsafe {
        ffi::check(airun_delta_inputs(x, weight, state, q, k, v, at[0] as i32, at[1] as i32, at[2] as i32,
            n_tokens as i32, n_k_heads as i32, n_v_heads as i32, head as i32, channels as i32, kernel as i32, eps,
            q_scale, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(x, weight, state, q, k, v, at, n_tokens, channels, eps, q_scale, stream)
}

/// Advances a convolution's history by `n_tokens` inputs of `x` (the last
/// `kernel - 1` of them, reaching into the old history when fewer arrived)
/// without convolving: what [`causal_conv1d_ex`] with `keep_state` leaves in
/// `state`, bit for bit.
pub fn conv_state_push(x: *const c_void, state: *mut c_void, n_tokens: usize, channels: usize, kernel: usize,
    stream: &Stream) -> Result<()> {
    if !(1..=8).contains(&kernel) {
        return Err(bad_arg(format!("convolution kernel width {kernel} is outside the supported 1..=8")));
    }
    #[cfg(airun_cuda)]
    // SAFETY: x holds n_tokens * channels floats; state channels * (kernel - 1).
    unsafe {
        ffi::check(airun_conv_state_push(x, state, n_tokens as i32, channels as i32, kernel as i32, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(x, state, n_tokens, channels, stream)
}

/// Normalizes each of `rows` vectors of `head_dim` to unit length.
pub fn l2norm(x: *mut c_void, rows: usize, head_dim: usize, eps: f32, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: `x` holds rows * head_dim floats.
    unsafe {
        ffi::check(airun_l2norm(x, rows as i32, head_dim as i32, eps, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(x, rows, head_dim, eps, stream)
}

/// Whether [`delta_verify`] takes these shapes: 1 to 8 tokens, heads of 128 by
/// 128 and a convolution of 4 taps.
pub fn delta_verify_takes(n_tokens: usize, n_k_heads: usize, n_v_heads: usize, head_k: usize, head_v: usize,
    taps: usize) -> bool {
    #[cfg(airun_cuda)]
    // SAFETY: only looks at the numbers.
    return unsafe {
        airun_delta_verify_takes(n_tokens as i32, n_k_heads as i32, n_v_heads as i32, head_k as i32, head_v as i32,
            taps as i32) != 0
    };
    #[cfg(not(airun_cuda))]
    {
        let _ = (n_tokens, n_k_heads, n_v_heads, head_k, head_v, taps);
        false
    }
}

/// Updates of accepted tokens that a layer's delta-net state does not have yet,
/// on its GPU: the first `held` (one u32) rows of each buffer, in the tokens'
/// order, with room for [`delta_late`].1 of them. DeltaLate in ssm.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DeltaLate {
    pub held: *const c_void,
    /// f32 rows of n_k_heads * 128 keys, n_v_heads * 128 deltas, n_v_heads decays.
    pub k: *mut c_void,
    pub delta: *mut c_void,
    pub decay: *mut c_void,
}

/// A layer for [`delta_accept`] and [`delta_settle`]: its state, its
/// convolution's history, and the projected rows its verifies leave.
/// DeltaLayer in ssm.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DeltaLayer {
    pub state: *mut c_void,
    pub hist: *mut c_void,
    pub raw: *const c_void,
    pub late: DeltaLate,
}

// SAFETY: addresses on a GPU, which only kernels follow.
unsafe impl Send for DeltaLayer {}

/// Tokens a [`DeltaLate`] holds at most when a verify starts, and has room for:
/// a verify leaves its own behind them.
pub fn delta_late() -> (usize, usize) {
    #[cfg(airun_cuda)]
    {
        let mut room = 0i32;
        // SAFETY: writes the one number.
        let held = unsafe { airun_delta_late(&mut room) };
        (held as usize, room as usize)
    }
    #[cfg(not(airun_cuda))]
    (0, 0)
}

/// [`delta_inputs`] and [`delta_rule_ex`] with `keep_state` false in one
/// launch: from a verify's projected rows `x` to the rule's output rows, with
/// the queries, keys and values the commit takes. Its results are those of the
/// two to rounding (the tokens' updates are summed in another order).
///
/// With `late`, the state lacks the updates held there, and the verify's own go
/// behind them, for [`delta_accept`] to count, instead of into `q`, `k`, `v`.
#[allow(clippy::too_many_arguments)]
pub fn delta_verify(state: *const c_void, x: *const c_void, weight: *const c_void, hist: *const c_void,
    [decay, beta]: [*const c_void; 2], [q, k, v]: [*mut c_void; 3], out: *mut c_void, late: Option<&DeltaLate>, at: [usize; 3],
    n_tokens: usize, n_k_heads: usize, n_v_heads: usize, eps: f32, q_scale: f32, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: the buffers are those of delta_inputs and delta_rule_ex, whose sizes the callers' shapes give.
    unsafe {
        ffi::check(airun_delta_verify(state, x, weight, hist, decay, beta, q, k, v, out,
            late.map_or(std::ptr::null(), |l| l as *const DeltaLate), at[0] as i32, at[1] as i32, at[2] as i32,
            n_tokens as i32, n_k_heads as i32, n_v_heads as i32, eps, q_scale, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    {
        let _ = (state, x, weight, hist, decay, beta, q, k, v, out, late, at, n_tokens, n_k_heads, n_v_heads, eps, q_scale,
            stream);
        Err(CudaError::NotBuiltWithCuda)
    }
}

/// The first `n` tokens of the last [`delta_verify`] with [`DeltaLate`] of each
/// of `layers` are accepted: `held`, which they share, counts them, and the
/// histories of the convolutions, of `channels` channels, go on over them.
pub fn delta_accept(layers: &crate::DeviceBuffer<DeltaLayer>, held: *mut c_void, n: usize, channels: usize,
    stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: `layers` names buffers of the shapes the verifies were given.
    unsafe {
        ffi::check(airun_delta_accept(layers.as_ptr(), layers.len() as i32, held, n as i32, channels as i32, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(layers, held, n, channels, stream)
}

/// Brings the updates `held` counts into the states of `layers`; none are held
/// afterwards.
pub fn delta_settle(layers: &crate::DeviceBuffer<DeltaLayer>, held: *mut c_void, n_k_heads: usize, n_v_heads: usize,
    stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: `layers` names buffers of the shapes the verifies were given.
    unsafe {
        ffi::check(airun_delta_settle(layers.as_ptr(), layers.len() as i32, held, n_k_heads as i32, n_v_heads as i32,
            stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(layers, held, n_k_heads, n_v_heads, stream)
}

/// [`rmsnorm_gated`] with the norm first, for rows of `n` (a multiple of 32,
/// up to 1024), that also writes them as Q8 activation blocks into `q8`: the
/// output projection's input.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_gated_q8(x: *mut c_void, q8: *mut c_void, weight: *const c_void, gate: *const c_void, n: usize,
    rows: usize, eps: f32, sigmoid_gate: bool, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: x and gate hold rows * n floats, weight n, q8 rows * n / 32 blocks of 36 bytes.
    unsafe {
        ffi::check(airun_rmsnorm_gated_q8(x, q8, weight, gate, n as i32, rows as i32, eps, sigmoid_gate as i32,
            stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    {
        let _ = (x, q8, weight, gate, n, rows, eps, sigmoid_gate, stream);
        Err(CudaError::NotBuiltWithCuda)
    }
}

/// Computes the per-token decay and beta coefficients of the delta rule.
#[allow(clippy::too_many_arguments)]
pub fn delta_gates(
    a: *const c_void,
    b: *const c_void,
    a_log: *const c_void,
    dt_bias: *const c_void,
    decay_out: *mut c_void,
    beta_out: *mut c_void,
    n_tokens: usize,
    n_v_heads: usize,
    stream: &Stream,
) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: `a` and `b` hold n_tokens * n_v_heads floats; `a_log` and
    // `dt_bias` hold n_v_heads; the outputs match `a`.
    unsafe {
        ffi::check(airun_delta_gates(
            a,
            b,
            a_log,
            dt_bias,
            decay_out,
            beta_out,
            n_tokens as i32,
            n_v_heads as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(a, b, a_log, dt_bias, decay_out, beta_out, n_tokens, n_v_heads, stream)
}

/// The gated delta rule over `n_tokens`, carrying `state` forward.
///
/// The token loop lives inside the kernel because the recurrence is sequential;
/// parallelism comes from the heads and the state dimensions.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule(
    state: *mut c_void,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    decay: *const c_void,
    beta: *const c_void,
    out: *mut c_void,
    n_tokens: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    stream: &Stream,
) -> Result<()> {
    delta_rule_ex(state, q, k, v, decay, beta, out, n_tokens, n_k_heads, n_v_heads,
        head_k_dim, head_v_dim, true, stream)
}

/// [`delta_rule`]; with `keep_state` false the state is read but left as it
/// was (head_k_dim 128 only), for a speculative verify.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_ex(
    state: *mut c_void,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    decay: *const c_void,
    beta: *const c_void,
    out: *mut c_void,
    n_tokens: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    keep_state: bool,
    stream: &Stream,
) -> Result<()> {
    if n_k_heads == 0 || n_v_heads % n_k_heads != 0 {
        return Err(bad_arg(format!(
            "value head count {n_v_heads} must be a multiple of key head count {n_k_heads}"
        )));
    }
    if head_v_dim > 1024 || head_k_dim > 1024 {
        return Err(bad_arg(format!(
            "delta rule supports head dimensions up to 1024, got k={head_k_dim} v={head_v_dim}"
        )));
    }
    #[cfg(airun_cuda)]
    // SAFETY: `state` holds n_v_heads * head_k_dim * head_v_dim floats; q/k are
    // n_tokens * n_k_heads * head_k_dim; v and out are n_tokens * n_v_heads * head_v_dim.
    unsafe {
        ffi::check(airun_delta_rule(
            state,
            q,
            k,
            v,
            decay,
            beta,
            out,
            n_tokens as i32,
            n_k_heads as i32,
            n_v_heads as i32,
            head_k_dim as i32,
            head_v_dim as i32,
            keep_state as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(state, q, k, v, decay, beta, out, n_tokens, keep_state, stream)
}

/// Whether [`delta_rule_rows`] takes these head shapes.
pub fn delta_rule_rows_ok(n_k_heads: usize, n_v_heads: usize, head_k_dim: usize, head_v_dim: usize) -> bool {
    n_k_heads > 0 && n_v_heads % n_k_heads == 0 && head_k_dim == 128 && head_v_dim % 32 == 0
}

/// [`delta_rule_ex`] for one token of each of `rows` conversations: row r's
/// q/k/v/decay/beta/out are row r of the batch and its state is `states[r]`
/// (a device array of `rows` pointers). One launch for a --parallel step.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_rows(states: *const c_void, q: *const c_void, k: *const c_void, v: *const c_void,
    decay: *const c_void, beta: *const c_void, out: *mut c_void, rows: usize, n_k_heads: usize,
    n_v_heads: usize, head_k_dim: usize, head_v_dim: usize, stream: &Stream) -> Result<()> {
    if !delta_rule_rows_ok(n_k_heads, n_v_heads, head_k_dim, head_v_dim) {
        return Err(bad_arg(format!("batched delta rule needs 128-wide keys, got k={head_k_dim} v={head_v_dim}")));
    }
    #[cfg(airun_cuda)]
    // SAFETY: `states` holds `rows` device pointers to states of n_v_heads *
    // head_k_dim * head_v_dim floats; the other buffers hold `rows` tokens.
    unsafe {
        ffi::check(airun_delta_rule_rows(states as *const *mut c_void, q, k, v, decay, beta, out, rows as i32,
            n_k_heads as i32, n_v_heads as i32, head_k_dim as i32, head_v_dim as i32, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(states, q, k, v, decay, beta, out, rows, stream)
}

/// [`causal_conv1d_ex`] in place for one token of each of `rows`
/// conversations, row r's history at `states[r]` (device array of pointers).
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_rows(x: *mut c_void, weight: *const c_void, states: *const c_void, rows: usize,
    channels: usize, kernel: usize, apply_silu: bool, reverse: bool, stream: &Stream) -> Result<()> {
    if !(1..=8).contains(&kernel) {
        return Err(bad_arg(format!("convolution kernel width {kernel} is outside the supported 1..=8")));
    }
    #[cfg(airun_cuda)]
    // SAFETY: `x` holds rows * channels floats, `states` rows pointers to
    // channels * (kernel - 1) floats each.
    unsafe {
        ffi::check(airun_causal_conv1d_rows(x, weight, states as *const *mut c_void, rows as i32, channels as i32,
            kernel as i32, apply_silu as i32, reverse as i32, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(x, weight, states, rows, channels, apply_silu, reverse, stream)
}

/// RMSNorm over the last axis, fused with a SiLU gate.
///
/// `gate_first` selects where the gate lands. The reference formulation gates
/// before measuring the row, so the normalization divides the gate's own scale
/// back out; gating afterwards instead leaves it in the output. Both are
/// implemented because they are indistinguishable from shapes alone.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_gated(
    x: *mut c_void,
    weight: *const c_void,
    gate: *const c_void,
    n: usize,
    rows: usize,
    eps: f32,
    gate_first: bool,
    sigmoid_gate: bool,
    stream: &Stream,
) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: `x` and `gate` hold rows * n floats; `weight` holds n.
    unsafe {
        ffi::check(airun_rmsnorm_gated(
            x,
            weight,
            gate,
            n as i32,
            rows as i32,
            eps,
            gate_first as i32,
            sigmoid_gate as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(x, weight, gate, n, rows, eps, gate_first, sigmoid_gate, stream)
}

/// Splits a packed value/gate projection.
///
/// `interleaved` selects the layout: per head (`[head][value|gate]`, the
/// HuggingFace view) or blocked (`[all values][all gates]`).
#[allow(clippy::too_many_arguments)]
pub fn split_head_gate(
    src: *const c_void,
    value: *mut c_void,
    gate: *mut c_void,
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    interleaved: bool,
    stream: &Stream,
) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: `src` holds n_tokens * n_heads * 2 * head_dim floats; each output
    // holds half that, under either layout.
    unsafe {
        ffi::check(airun_split_head_gate(
            src,
            value,
            gate,
            n_tokens as i32,
            n_heads as i32,
            head_dim as i32,
            interleaved as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(src, value, gate, n_tokens, n_heads, head_dim, interleaved, stream)
}

/// [`sigmoid_gate`] over `rows` rows of `n` values (a multiple of 32, up to
/// 1024), and [`crate::ops::quantize_act`] of the result into `q8`, in one
/// launch. `x` stays as it is. The gates of a row start `step` floats after
/// those of the row before.
pub fn sigmoid_gate_q8(x: *const c_void, gate: *const c_void, q8: *mut c_void, n: usize, step: usize, rows: usize,
    stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: `x` holds rows * n floats, `gate` (rows - 1) * step + n, and `q8`
    // 36 bytes per 32 values.
    unsafe {
        ffi::check(airun_sigmoid_gate_q8(x, gate, q8, n as i32, step as i32, rows as i32, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(x, gate, q8, n, step, rows, stream)
}

/// `out *= sigmoid(gate)`, element-wise.
pub fn sigmoid_gate(out: *mut c_void, gate: *const c_void, n: usize, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: both buffers hold at least `n` floats.
    unsafe {
        ffi::check(airun_sigmoid_gate(out, gate, n as i64, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(out, gate, n, stream)
}

/// Extracts q, k and v from a projection grouped by key head.
///
/// Each key head's slice holds its queries, its keys, and the value heads that
/// share it, in that order.
#[allow(clippy::too_many_arguments)]
pub fn split_qkv_grouped(
    src: *const c_void,
    q: *mut c_void,
    k: *mut c_void,
    v: *mut c_void,
    n_tokens: usize,
    n_k_heads: usize,
    head_k: usize,
    head_v: usize,
    v_per_k: usize,
    stream: &Stream,
) -> Result<()> {
    if n_k_heads == 0 || v_per_k == 0 {
        return Err(bad_arg("head counts must be non-zero"));
    }
    #[cfg(airun_cuda)]
    // SAFETY: `src` holds n_tokens * n_k_heads * (2*head_k + v_per_k*head_v)
    // floats; the destinations together hold exactly the same count.
    unsafe {
        ffi::check(airun_split_qkv_grouped(
            src,
            q,
            k,
            v,
            n_tokens as i32,
            n_k_heads as i32,
            head_k as i32,
            head_v as i32,
            v_per_k as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(src, q, k, v, n_tokens, n_k_heads, head_k, head_v, v_per_k, stream)
}

/// Copies a column range out of each row of a wider buffer.
pub fn slice_columns(
    src: *const c_void,
    dst: *mut c_void,
    n_tokens: usize,
    src_width: usize,
    offset: usize,
    width: usize,
    stream: &Stream,
) -> Result<()> {
    if offset + width > src_width {
        return Err(bad_arg(format!(
            "slice [{offset}, {}) does not fit a row of {src_width}",
            offset + width
        )));
    }
    #[cfg(airun_cuda)]
    // SAFETY: bounds checked above; `dst` holds n_tokens * width floats.
    unsafe {
        ffi::check(airun_slice_columns(
            src,
            dst,
            n_tokens as i32,
            src_width as i32,
            offset as i32,
            width as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(src, dst, n_tokens, src_width, offset, width, stream)
}

/// Softmax over expert logits, then the top-k experts and their weights.
#[allow(clippy::too_many_arguments)]
pub fn moe_router(
    logits: *const c_void,
    out_ids: *mut c_void,
    out_weights: *mut c_void,
    n_tokens: usize,
    n_experts: usize,
    top_k: usize,
    normalize: bool,
    stream: &Stream,
) -> Result<()> {
    if top_k == 0 || top_k > n_experts {
        return Err(bad_arg(format!(
            "top_k {top_k} must be between 1 and the expert count {n_experts}"
        )));
    }
    #[cfg(airun_cuda)]
    // SAFETY: `logits` holds n_tokens * n_experts floats; the outputs hold
    // n_tokens * top_k each.
    unsafe {
        ffi::check(airun_moe_router(
            logits,
            out_ids,
            out_weights,
            n_tokens as i32,
            n_experts as i32,
            top_k as i32,
            normalize as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(logits, out_ids, out_weights, n_tokens, n_experts, top_k, normalize, stream)
}

/// `h = silu(gate_e @ x) * (up_e @ x)` for each token's selected experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up(
    ty: KernelType,
    gate_w: *const c_void,
    up_w: *const c_void,
    x: *const c_void,
    ids: *const c_void,
    h: *mut c_void,
    k: usize,
    ff: usize,
    n_tokens: usize,
    top_k: usize,
    row_bytes: usize,
    expert_stride: usize,
    q8: *mut c_void,
    scales: (f32, f32),
    gate_e: *const c_void,
    stream: &Stream,
) -> Result<()> {
    if k % 32 != 0 {
        return Err(bad_arg(format!(
            "expert inner dimension {k} must be divisible by 32"
        )));
    }
    #[cfg(airun_cuda)]
    // SAFETY: `h` holds n_tokens * top_k * ff floats; expert weights are indexed
    // by ids, which the router constrained to [0, n_experts).
    unsafe {
        ffi::check(airun_moe_gate_up(
            ty.0,
            gate_w,
            up_w,
            x,
            ids,
            h,
            k as i32,
            ff as i32,
            n_tokens as i32,
            top_k as i32,
            row_bytes as u64,
            expert_stride as u64,
            q8,
            scales.0,
            scales.1,
            gate_e,
            stream.raw(),
        ))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(gate_w, up_w, x, ids, h, ff, n_tokens, top_k, row_bytes, expert_stride, q8, scales, gate_e, stream)
}

/// `y += sum_k weight_k * (down_e @ h_k)`, accumulating into `y`.
#[allow(clippy::too_many_arguments)]
pub fn moe_down(
    ty: KernelType,
    down_w: *const c_void,
    h: *const c_void,
    ids: *const c_void,
    weights: *const c_void,
    y: *mut c_void,
    ff: usize,
    n_embd: usize,
    n_tokens: usize,
    top_k: usize,
    row_bytes: usize,
    expert_stride: usize,
    q8: *mut c_void,
    stream: &Stream,
) -> Result<()> {
    if ff % 32 != 0 {
        return Err(bad_arg(format!(
            "expert feed-forward width {ff} must be divisible by 32"
        )));
    }
    #[cfg(airun_cuda)]
    // SAFETY: `y` holds n_tokens * n_embd floats and is accumulated into, not
    // overwritten, so the caller must have initialized it.
    unsafe {
        ffi::check(airun_moe_down(
            ty.0,
            down_w,
            h,
            ids,
            weights,
            y,
            ff as i32,
            n_embd as i32,
            n_tokens as i32,
            top_k as i32,
            row_bytes as u64,
            expert_stride as u64,
            q8,
            stream.raw(),
        ))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(down_w, h, ids, weights, y, n_embd, n_tokens, top_k, row_bytes, expert_stride, q8, stream)
}

/// Bytes of the `q8` scratch the expert kernels take: with it, a pass of up
/// to 15 tokens (decode, a verify, batched rows: below the grouped kernels)
/// runs their integer kernels (activations as int8 per 32, __dp4a dots);
/// null keeps the float kernels.
pub fn moe_q8_scratch_bytes(k: usize, top_k: usize, ff: usize) -> usize {
    #[cfg(airun_cuda)]
    // SAFETY: pure arithmetic on the arguments.
    unsafe {
        airun_moe_q8_scratch_bytes(k as i32, top_k as i32, ff as i32) as usize
    }
    #[cfg(not(airun_cuda))]
    {
        let _ = (k, top_k, ff);
        0
    }
}

/// Whether the kernels per (token, expert) pair, given their `q8` scratch, run
/// a pass of `n_tokens` of this type on integers ([`moe_q8_scratch_bytes`])
/// rather than floats. AIRUN_MOE_F32=1 says no.
pub fn moe_q8_takes(ty: KernelType, n_tokens: usize) -> bool {
    #[cfg(airun_cuda)]
    // SAFETY: pure function of the arguments, touches nothing.
    unsafe {
        airun_moe_q8_takes(ty.0, n_tokens as i32) != 0
    }
    #[cfg(not(airun_cuda))]
    {
        let _ = (ty, n_tokens);
        false
    }
}

/// Scales each token's row by `sigmoid(logit[token])`.
/// Where the staged experts of a batch are (see [`moe_stage_plan`]): per
/// routed id its staging index or -1, and each tensor's staging area.
#[derive(Clone, Copy)]
pub struct Staged {
    pub sidx: *const c_void,
    pub stride: usize,
    /// Which slots this launch computes: 0 all, 1 the resident ones, 2 the
    /// staged ones (so the resident experts can run while the others copy).
    pub only: i32,
    /// Whether [`moe_down_tab`] starts the output rows (writes them) instead
    /// of adding to what they hold.
    pub first: bool,
}

/// [`moe_gate_up`] with the experts found through per-expert address tables
/// (u64, one per expert, in VRAM or mapped host memory) instead of a stride;
/// with `staged`, the ids it marks are read from `gate_stage`/`up_stage`.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_tab(ty: KernelType, gate_tab: *const c_void, up_tab: *const c_void, x: *const c_void,
    ids: *const c_void, h: *mut c_void, k: usize, ff: usize, n_tokens: usize, top_k: usize, row_bytes: usize,
    staged: Option<(Staged, *const c_void, *const c_void)>, q8: *mut c_void, scales: (f32, f32),
    gate_e: *const c_void, stream: &Stream) -> Result<()> {
    let (sidx, stride, gs, us, only) = staged.map_or((std::ptr::null(), 0, std::ptr::null(), std::ptr::null(), 0),
        |(s, g, u)| (s.sidx, s.stride, g, u, s.only));
    if k % 32 != 0 {
        return Err(bad_arg(format!("expert inner dimension {k} must be divisible by 32")));
    }
    #[cfg(airun_cuda)]
    // SAFETY: as moe_gate_up; every table entry addresses one whole expert.
    unsafe {
        ffi::check(airun_moe_gate_up_tab(ty.0, std::ptr::null(), std::ptr::null(), x, ids, h, k as i32, ff as i32,
            n_tokens as i32, top_k as i32, row_bytes as u64, stride as u64, gate_tab, up_tab, sidx, gs, us, only,
            q8, scales.0, scales.1, gate_e, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(ty, gate_tab, up_tab, x, ids, h, k, ff, n_tokens, top_k, row_bytes, sidx, stride, gs, us, only, q8, scales,
        gate_e, stream)
}

/// [`moe_down`] through an address table, as [`moe_gate_up_tab`].
#[allow(clippy::too_many_arguments)]
pub fn moe_down_tab(ty: KernelType, down_tab: *const c_void, h: *const c_void, ids: *const c_void,
    weights: *const c_void, y: *mut c_void, ff: usize, n_embd: usize, n_tokens: usize, top_k: usize,
    row_bytes: usize, staged: Option<(Staged, *const c_void)>, q8: *mut c_void, stream: &Stream) -> Result<()> {
    let (sidx, stride, ds, only, first) = staged.map_or((std::ptr::null(), 0, std::ptr::null(), 0, false),
        |(s, d)| (s.sidx, s.stride, d, s.only, s.first));
    if ff % 32 != 0 {
        return Err(bad_arg(format!("expert feed-forward width {ff} must be divisible by 32")));
    }
    #[cfg(airun_cuda)]
    // SAFETY: as moe_down; every table entry addresses one whole expert.
    unsafe {
        ffi::check(airun_moe_down_tab(ty.0, std::ptr::null(), h, ids, weights, y, ff as i32, n_embd as i32,
            n_tokens as i32, top_k as i32, row_bytes as u64, stride as u64, down_tab, sidx, ds, only, first as i32, q8,
            stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(ty, down_tab, h, ids, weights, y, ff, n_embd, n_tokens, top_k, row_bytes, sidx, stride, ds, only, first,
        q8, stream)
}

/// A pass of a few tokens whose experts are computed by this GPU, the CPU and
/// maybe another GPU (kernels/moe_few.cu).
/// Mirrors MoePost there, field for field.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoePost {
    pub ids: *const c_void,
    pub weights: *const c_void,
    /// Per expert: 1 in VRAM here, 0 in RAM, 3 on the other GPU.
    pub resident: *const c_void,
    /// Address tables of gate, up and down.
    pub tab: [*const c_void; 3],
    /// The layer's [`MoeMoveLayer`], its routing counts, the gate's scale per
    /// expert; each may be null.
    pub moves: *mut c_void,
    pub counts: *mut c_void,
    pub gse: *const c_void,
    /// A list of [`moe_work_bytes`]: what this GPU computes.
    pub here: *mut c_void,
    /// The CPU's counters ([`MOE_CPU_WORDS`]) and mailbox.
    pub cpu_seq: *mut c_void,
    pub cpu_mbox: *mut c_void,
    /// The other GPU's counters ([`crate::pool::HOME_WORDS`]) and mailbox, or null.
    pub pool_seq: *mut c_void,
    pub pool_mbox: *mut c_void,
    pub layer: i32,
    pub n_tokens: i32,
    pub top_k: i32,
    pub pad: i32,
}

/// What [`moe_answers`] is given; mirrors MoeAsk in moe_few.cu.
#[repr(C)]
pub struct MoeAsk {
    pub post: MoePost,
    /// Room for two answers of n_tokens rows of n_embd floats: the CPU's, then
    /// the other GPU's when there is one.
    pub far: *mut c_void,
    /// The quantized rows and the experts' shape, for the experts of a CPU that
    /// is late.
    pub xq: *const c_void,
    pub row_bytes: u64,
    pub down_bytes: u64,
    pub scales: [f32; 2],
    pub n_embd: i32,
    pub ff: i32,
    pub gate: i32,
    pub down: i32,
}

/// Bytes of a list of experts for the kernels below.
pub fn moe_work_bytes() -> usize {
    #[cfg(airun_cuda)]
    // SAFETY: a constant.
    unsafe {
        airun_moe_work_bytes() as usize
    }
    #[cfg(not(airun_cuda))]
    0
}

/// Whether [`moe_route_few`] and the kernels with it take a pass of `n_tokens`
/// tokens of `k` values routed to `top_k` experts of width `ff` each.
pub fn moe_few_takes(gate: KernelType, down: KernelType, n_tokens: usize, top_k: usize, k: usize, ff: usize) -> bool {
    #[cfg(airun_cuda)]
    // SAFETY: a pure function of the shape.
    unsafe {
        airun_moe_few_takes(gate.0, down.0, n_tokens as i32, top_k as i32, k as i32, ff as i32) != 0
    }
    #[cfg(not(airun_cuda))]
    {
        let _ = (gate, down, n_tokens, top_k, k, ff);
        false
    }
}

/// What a pass can do before its experts are known: its rows go into the
/// mailboxes of the CPU (floats, from `x`) and of the other GPU (from `q8`,
/// [`moe_quantize_rows`]'s), and the moves that landed take effect.
pub fn moe_ahead(p: &MoePost, x: *const c_void, q8: *const c_void, n_embd: usize, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: x holds n_tokens rows of n_embd floats, q8 their quantized form; the rest is as MoePost states, the
    // mailboxes those of moe_cpu.rs and expert_pool.rs.
    unsafe { ffi::check(airun_moe_ahead(p, x, q8, n_embd as i32, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(p, x, q8, n_embd, stream)
}

/// Most experts [`moe_route_few`] chooses from (ROUTE_PER_LANE).
pub const MOE_ROUTE_EXPERTS: usize = 512;

/// Asks the CPU and the other GPU for the routed experts they hold and lists in
/// `p.here` those this GPU computes, after [`moe_ahead`] with the same `p`.
/// With `logits` ([n_tokens][n_experts], up to [`MOE_ROUTE_EXPERTS`]) it writes
/// `p.ids` and `p.weights` first, as [`moe_router`] does; null: they are there.
pub fn moe_route_few(p: &MoePost, logits: *const c_void, n_experts: usize, normalize: bool,
    stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: the caller fills in live buffers of the sizes MoePost states.
    unsafe {
        ffi::check(airun_moe_route_few(p, logits, n_experts as i32, i32::from(normalize), stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(p, logits, n_experts, normalize, stream)
}

/// Waits for the sums of the experts [`moe_route_few`] asked the CPU and the
/// other GPU for, into `a.far`. Those of a CPU that is late it computes itself.
/// Runs beside this GPU's own experts, on another stream.
pub fn moe_answers(a: &MoeAsk, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: as moe_route_few; `far` holds two answers.
    unsafe { ffi::check(airun_moe_answers(a, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(a, stream)
}

/// Adds `n` floats of each of `more` that is not null to `y`.
pub fn moe_sum(y: *mut c_void, more: [*const c_void; 3], n: usize, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: n floats each, by the caller.
    unsafe { ffi::check(airun_moe_sum(y, more[0], more[1], more[2], n as i32, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(y, more, n, stream)
}

/// A layer's shared expert, which every token takes, for [`moe_gate_up_few`]
/// and [`moe_down_few`] to compute along with the routed ones. Mirrors
/// MoeShared in moe_few.cu.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeShared {
    /// Gate, up and down: of the routed experts' shape, of types of their own.
    pub at: [*const c_void; 3],
    pub row_bytes: [u64; 3],
    /// One row, whose product with a token says how much of it counts.
    pub router: *const c_void,
    pub ty: [i32; 3],
    /// Whether the router is BF16; f32 otherwise.
    pub router_bf16: i32,
}

/// What a GPU multiplies after its experts, in that order: [`moe_down_few`]
/// reads it into the L2 cache while the others' answers are out. Mirrors MoeNext
/// in moe_few.cu.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeNext {
    /// Up to three matrices in this GPU's memory (null: none), as much of each
    /// as is to be read.
    pub at: [*const c_void; 3],
    pub bytes: [u64; 3],
    /// The answers waited for: the CPU's and, with a pool, the other GPU's.
    pub answers: i32,
    pub pad: i32,
}

/// Whether those kernels take a shared expert whose gate, up, down and router
/// have these types.
pub fn moe_shared_takes(gate: KernelType, up: KernelType, down: KernelType, router: KernelType) -> bool {
    #[cfg(airun_cuda)]
    {
        // SAFETY: no pointers.
        unsafe { airun_moe_shared_takes(gate.0, up.0, down.0, router.0) != 0 }
    }
    #[cfg(not(airun_cuda))]
    {
        let _ = (gate, up, down, router);
        false
    }
}

/// The gate and up products and the SwiGLU of the experts listed in `work`
/// into `h` ([n_tokens * top_k][ff]), from quantized rows `xq`. The shared
/// expert's rows, one a token, follow the slots' in `h`; it comes with the
/// tokens' activations as floats.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_few(ty: KernelType, work: *mut c_void, xq: *const c_void, h: *mut c_void, k: usize, ff: usize,
    n_tokens: usize, top_k: usize, row_bytes: usize, scales: (f32, f32), gate_e: *const c_void,
    shared: Option<(&MoeShared, *const c_void)>, stream: &Stream) -> Result<()> {
    let (expert, x) = shared.map_or((std::ptr::null(), std::ptr::null()), |(e, x)| (e as *const MoeShared, x));
    #[cfg(airun_cuda)]
    // SAFETY: work is a list of this pass's slots with live addresses; the other sizes are as stated above.
    unsafe { ffi::check(airun_moe_gate_up_few(ty.0, work, xq, h, k as i32, ff as i32, n_tokens as i32, top_k as i32,
        row_bytes as u64, scales.0, scales.1, gate_e, expert, x, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(ty, work, xq, h, k, ff, n_tokens, top_k, row_bytes, scales, gate_e, expert, x, stream)
}

/// The down products of the experts in `work`, weighed and summed per token
/// into `y` (`first`: written, zeros included; else added to), and of the
/// shared expert [`moe_gate_up_few`] had. `hq` is scratch for h quantized.
/// `next`, of a pass whose answers [`moe_answers`] takes meanwhile, is only
/// read, and only for as long as one of them is out.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_few(ty: KernelType, work: *const c_void, h: *const c_void, hq: *mut c_void, y: *mut c_void, ff: usize,
    n_embd: usize, n_tokens: usize, top_k: usize, row_bytes: usize, first: bool, shared: Option<&MoeShared>,
    next: Option<&MoeNext>, stream: &Stream) -> Result<()> {
    let expert = shared.map_or(std::ptr::null(), |e| e as *const MoeShared);
    let after = next.map_or(std::ptr::null(), |x| x as *const MoeNext);
    #[cfg(airun_cuda)]
    // SAFETY: as moe_gate_up_few; hq holds 36 bytes per 32 values of h.
    unsafe { ffi::check(airun_moe_down_few(ty.0, work, h, hq, y, ff as i32, n_embd as i32, n_tokens as i32,
        top_k as i32, row_bytes as u64, first as i32, expert, after, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(ty, work, h, hq, y, ff, n_embd, n_tokens, top_k, row_bytes, first, expert, after, stream)
}

/// [`moe_down_few`] on a pool's GPU: the sums go into the mailbox as the answer
/// to the request pool::take_few took, while they are computed; [`moe_answers`]
/// takes them there.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_send(ty: KernelType, work: *mut c_void, h: *const c_void, hq: *mut c_void, mbox: *mut c_void,
    ff: usize, n_embd: usize, n_tokens: usize, top_k: usize, row_bytes: usize, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: as moe_down_few; the mailbox is pool::mailbox_bytes(n_embd) long.
    unsafe { ffi::check(airun_moe_down_send(ty.0, work, h, hq, mbox, ff as i32, n_embd as i32, n_tokens as i32,
        top_k as i32, row_bytes as u64, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(ty, work, h, hq, mbox, ff, n_embd, n_tokens, top_k, row_bytes, stream)
}

/// Assigns each routed expert that is not `resident` (u8 per expert) a
/// staging index: `sidx[i]` per id (-1 when resident), `list` the experts in
/// staging order, `n_list[0]` their count. The layer's [`MoeMoveLayer`]
/// (`moves`, nullable) first: moves that landed change its tables. The ids
/// also add to `counts` (nullable), as in [`moe_count`].
#[allow(clippy::too_many_arguments)]
pub fn moe_stage_plan(ids: *const c_void, n_ids: usize, resident: *const c_void, n_experts: usize,
    sidx: *mut c_void, list: *mut c_void, n_list: *mut c_void, moves: *mut c_void, counts: *mut c_void,
    stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: ids holds n_ids ids below n_experts; sidx n_ids and list n_ids
    // entries; moves is null or a MoeMoveLayer whose tables hold n_experts, as
    // counts does.
    unsafe { ffi::check(airun_moe_stage_plan(ids, n_ids as i32, resident, n_experts as i32, sidx, list, n_list,
        moves, counts, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(ids, n_ids, resident, n_experts, sidx, list, n_list, moves, counts, stream)
}

/// Moves a layer can have under way at once (MOE_MOVE_RECS in moe.cu).
pub const MOE_MOVE_RECS: usize = 4;

/// One expert move: `hot` to the free VRAM slot at `vram`, `cold` to the free
/// host slot at `host` (device addresses of gate, up and down); either may be
/// -1. `ready` numbers the last move that landed, `applied` the last one the
/// layer's tables follow. Mirrors MoeMoveRec in moe.cu, as the two below do
/// their namesakes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MoeMoveRec {
    pub ready: u32,
    pub applied: u32,
    pub hot: i32,
    pub cold: i32,
    pub vram: [u64; 3],
    pub host: [u64; 3],
}

/// A layer's moves: its gate, up and down address tables and residency maps,
/// and the mapped host array the applied numbers are reported in.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MoeMoveLayer {
    pub tab: [u64; 3],
    pub res: [u64; 3],
    pub done: u64,
    pub pad: u64,
    pub rec: [MoeMoveRec; MOE_MOVE_RECS],
}

/// One move for [`moe_move`]: where the two experts are now (0: nothing to
/// copy), the 16-byte units of a gate, up and down, the [`MoeMoveRec`] (device
/// address) that reports it and what that becomes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MoeMoveJob {
    pub hot_src: [u64; 3],
    pub cold_src: [u64; 3],
    pub units: [u64; 3],
    pub rec: u64,
    pub fill: MoeMoveRec,
}

const _: () = assert!(size_of::<MoeMoveRec>() == 64 && size_of::<MoeMoveLayer>() == 64 + 64 * MOE_MOVE_RECS
    && size_of::<MoeMoveJob>() == 144);

/// Copies the experts of `n_jobs` [`MoeMoveJob`]s (on the device), in order,
/// over `blocks` blocks. For a stream of its own: passes may go on reading
/// the experts where they are until their layer's [`moe_stage_plan`] finds the
/// move landed.
pub fn moe_move(jobs: *const c_void, n_jobs: usize, blocks: usize, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: every job names live ranges; its destinations are read by
    // nothing until its record says it landed.
    unsafe { ffi::check(airun_moe_move(jobs, n_jobs as i32, blocks as i32, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(jobs, n_jobs, blocks, stream)
}

/// Quantizes the rows `x` into `q8` (moe_q8_scratch_bytes) as the integer
/// expert kernels read them; [`moe_gate_up_tab`] then takes a null `x`.
pub fn moe_quantize_rows(x: *const c_void, q8: *mut c_void, n_tokens: usize, k: usize, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: x holds n_tokens rows of k floats, q8 as many blocks of 32.
    unsafe { ffi::check(airun_moe_quantize_rows(x, q8, n_tokens as i32, k as i32, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(x, q8, n_tokens, k, stream)
}

/// Copies the planned experts (`list`, at most `cap`) from where `tab` says
/// they are into `stage`, `stride` bytes each.
/// [`moe_stage_plan`] after a prefetch put the n_pre[0] experts of `pre_list`
/// at staging slots 0..: they keep their slots, the other host-side experts are
/// listed from slot `first[0]` = n_pre[0] on. `stats` (nullable, 3 u32) adds
/// prefetched experts used, missed by the prediction, and unused.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage_plan_pre(ids: *const c_void, n_ids: usize, resident: *const c_void, n_experts: usize,
    pre_list: *const c_void, n_pre: *const c_void, sidx: *mut c_void, list: *mut c_void, n_list: *mut c_void,
    first: *mut c_void, stats: *mut c_void, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: ids holds n_ids ids below n_experts; sidx and list n_ids entries;
    // pre_list n_pre[0] distinct experts.
    unsafe { ffi::check(airun_moe_stage_plan_pre(ids, n_ids as i32, resident, n_experts as i32, pre_list, n_pre,
        sidx, list, n_list, first, stats, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(ids, n_ids, resident, n_experts, pre_list, n_pre, sidx, list, n_list, first, stats, stream)
}

pub fn moe_stage_copy(tab: *const c_void, list: *const c_void, n_list: *const c_void, first: *const c_void,
    stage: *mut c_void, stride: usize, cap: usize, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: stage holds first[0] + cap experts of stride bytes; every listed
    // table entry one expert.
    unsafe { ffi::check(airun_moe_stage_copy(tab, list, n_list, first, stage, stride as u64, cap as i32,
        stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(tab, list, n_list, first, stage, stride, cap, stream)
}

/// Sorts the `n` routed pairs by expert: `offsets` (n_experts + 1) delimits
/// each expert's run of `perm` (n pair indices); `scratch` holds n_experts ints.
#[allow(clippy::too_many_arguments)]
pub fn moe_sort(ids: *const c_void, n: usize, n_experts: usize, scratch: *mut c_void, offsets: *mut c_void,
    perm: *mut c_void, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: sizes as documented; ids are below n_experts.
    unsafe { ffi::check(airun_moe_sort(ids, n as i32, n_experts as i32, scratch, offsets, perm, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(ids, n, n_experts, scratch, offsets, perm, stream)
}

/// `weights[i] *= a[ids[i]] * b[ids[i]]` over the `n` routed pairs, either
/// table null for ones: per-expert scales that are linear in an expert's
/// output (up's and down's) applied once, on its routing weight.
pub fn moe_expert_scale(weights: *mut c_void, ids: *const c_void, a: *const c_void, b: *const c_void, n: usize,
    stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: weights and ids hold n entries; ids index the n_experts-long tables.
    unsafe {
        ffi::check(airun_moe_expert_scale(weights, ids, a, b, n as i32, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(weights, ids, a, b, n, stream)
}

/// One expert tensor of a grouped MoE: a per-expert address table, or a
/// base with a stride; its kernel type and row size.
#[derive(Clone, Copy)]
pub struct ExpertWeights {
    pub ty: KernelType,
    pub tab: *const c_void,
    pub base: *const c_void,
    pub stride: usize,
    pub row_bytes: usize,
    /// With `tab`: u8 per expert, 1 when it is in VRAM (MappedExperts'
    /// residency map), so the kernels can read those in place.
    pub resident: *const c_void,
    /// The stack's NVFP4 global scale (1 without one). The kernels apply the
    /// gate's and up's before the SwiGLU; the caller folds down's into the
    /// routing weights.
    pub scale: f32,
    /// f32 per expert, or null: the stack's own scale for each expert (a
    /// ModelOpt export). The kernels read the gate's; the caller folds up's
    /// and down's into the routing weights ([`moe_expert_scale`]).
    pub escale: *const c_void,
}

/// The whole routed feed-forward of a batch, expert-major (see
/// `moe_grouped_gate_up_kernel`): `y += sum_k w * down(silu(gate x) * up x)`.
/// `h` holds n_tokens * top_k * ff floats and `ypair` n_tokens * top_k * k.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped(gate: ExpertWeights, up: ExpertWeights, down: ExpertWeights, x: *const c_void,
    perm: *const c_void, offsets: *const c_void, weights: *const c_void, h: *mut c_void, ypair: *mut c_void,
    y: *mut c_void, k: usize, ff: usize, n_tokens: usize, top_k: usize, n_experts: usize, xh: *mut c_void,
    side: Option<(&Stream, &crate::Event, &crate::Event)>, stream: &Stream) -> Result<()> {
    moe_grouped_phase(gate, up, down, x, perm, offsets, weights, h, ypair, y, k, ff, n_tokens, top_k, n_experts, xh,
        side, GROUPED_ALL, stream)
}

/// [`moe_grouped`]'s phases, for a caller that runs the experts in waves
/// (each wave's `offsets` give pairs only to the experts its tables hold):
/// prepare the activations once, run each wave's experts, combine once.
pub const GROUPED_PREPARE: i32 = 1;
pub const GROUPED_EXPERTS: i32 = 2;
pub const GROUPED_COMBINE: i32 = 4;
/// With a residency map: every expert that has pairs is in VRAM, so the
/// pass for experts in host memory is not launched.
pub const GROUPED_ALL_DIRECT: i32 = 8;
pub const GROUPED_ALL: i32 = GROUPED_PREPARE | GROUPED_EXPERTS | GROUPED_COMBINE;

/// [`moe_grouped`] restricted to the phases in `phase` (GROUPED_* flags).
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_phase(gate: ExpertWeights, up: ExpertWeights, down: ExpertWeights, x: *const c_void,
    perm: *const c_void, offsets: *const c_void, weights: *const c_void, h: *mut c_void, ypair: *mut c_void,
    y: *mut c_void, k: usize, ff: usize, n_tokens: usize, top_k: usize, n_experts: usize, xh: *mut c_void,
    side: Option<(&Stream, &crate::Event, &crate::Event)>, phase: i32, stream: &Stream) -> Result<()> {
    if gate.ty != up.ty || gate.row_bytes != up.row_bytes || gate.stride != up.stride {
        return Err(bad_arg("gate and up experts must share a type and layout".to_string()));
    }
    #[cfg(airun_cuda)]
    // SAFETY: sizes as documented; every table entry or base + e * stride is one expert.
    unsafe {
        ffi::check(airun_moe_grouped(gate.ty.0, down.ty.0, gate.tab, up.tab, down.tab, gate.base, up.base,
            down.base, gate.stride as u64, down.stride as u64, x, perm, offsets, weights, h, ypair, y, k as i32,
            ff as i32, n_tokens as i32, top_k as i32, n_experts as i32, gate.row_bytes as u64,
            down.row_bytes as u64, gate.resident, down.resident, xh,
            side.map_or(std::ptr::null_mut(), |(s, _, _)| s.raw()),
            side.map_or(std::ptr::null_mut(), |(_, f, _)| f.raw()),
            side.map_or(std::ptr::null_mut(), |(_, _, j)| j.raw()), gate.scale, up.scale, gate.escale, phase,
            stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(gate.ty, x, perm, offsets, weights, h, ypair, y, k, ff, n_tokens, top_k, n_experts, phase, stream)
}

/// Whether [`moe_mmq`] takes these experts: in VRAM at `base` + e * `stride`
/// (no address tables), of a type the grouped integer kernels are built for,
/// aligned for their asynchronous copies. AIRUN_NO_MOE_MMQ=1 says no.
pub fn moe_mmq_supported(gate: &ExpertWeights, up: &ExpertWeights, down: &ExpertWeights, k: usize, ff: usize)
    -> bool {
    if !gate.tab.is_null() || !up.tab.is_null() || !down.tab.is_null() || gate.ty != up.ty
        || gate.row_bytes != up.row_bytes || gate.stride != up.stride {
        return false;
    }
    #[cfg(airun_cuda)]
    // SAFETY: inspects the arguments and the device's capability; touches no memory.
    unsafe {
        airun_moe_mmq_supported(gate.ty.0, down.ty.0, gate.base, up.base, down.base, gate.stride as u64,
            down.stride as u64, gate.row_bytes as u64, down.row_bytes as u64, k as i32, ff as i32) != 0
    }
    #[cfg(not(airun_cuda))]
    {
        let _ = (down, k, ff);
        false
    }
}

/// Bytes of the two activation buffers [`moe_mmq`] quantizes into, per token
/// of the batch: `xq` (the layer input) and `hq` (the pairs' SwiGLU outputs).
pub fn moe_mmq_scratch_bytes(k: usize, ff: usize, top_k: usize) -> (usize, usize) {
    (k / 32 * 36, top_k * ff / 32 * 36)
}

/// The routed experts of a batch on the integer tensor-core kernels: `x`
/// (n_tokens x k, f32) is quantized into `xq`, each pair's gate and up go
/// through the SwiGLU into `h` (pairs x ff), which is quantized into `hq`, and
/// down writes `ypair` (pairs x k) -- rows indexed by pair id, as
/// [`moe_grouped`] leaves them for its combine. `perm` and `offsets` are
/// [`moe_sort`]'s; `xq` and `hq` hold [`moe_mmq_scratch_bytes`] per token.
/// The gate's scales (`scale`, `escale`) and up's `scale` are applied before
/// the SwiGLU, as in [`moe_grouped`]; the caller folds up's `escale` and
/// down's scales into the routing weights.
#[allow(clippy::too_many_arguments)]
pub fn moe_mmq(gate: &ExpertWeights, up: &ExpertWeights, down: &ExpertWeights, x: *const c_void, xq: *mut c_void,
    perm: *const c_void, offsets: *const c_void, h: *mut c_void, hq: *mut c_void, ypair: *mut c_void, k: usize,
    ff: usize, n_tokens: usize, top_k: usize, n_experts: usize, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: sizes as documented; base + e * stride is one expert of each tensor, and the gate's
    // escale, when set, holds one f32 per expert.
    unsafe {
        ffi::check(airun_moe_mmq(gate.ty.0, down.ty.0, gate.base, up.base, down.base, gate.stride as u64,
            down.stride as u64, gate.row_bytes as u64, down.row_bytes as u64, x, xq, perm, offsets, h, hq, ypair,
            k as i32, ff as i32, n_tokens as i32, top_k as i32, n_experts as i32, gate.escale, gate.scale, up.scale,
            stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(gate.ty, up.ty, down.ty, x, xq, perm, offsets, h, hq, ypair, k, ff, n_tokens, top_k, n_experts, stream)
}

/// Hands a pass's host-side experts to the CPU: of the `n_tokens * top_k`
/// routed slots whose `sidx` is set (moe_stage_plan), all but those of the
/// first `keep`/256 listed experts go, with their table addresses and weights
/// and the rows `x`, into the mapped mailbox `mbox`, and are re-marked in
/// `sidx` so no expert kernel here computes them; `n_copy` gets how many
/// experts the GPU keeps (to copy over PCIe as before). `seq` (three u32 on
/// the device) numbers the request. `gse`, the gate's per-expert scales
/// (F32 per expert) or null, gives each listed expert's into the mailbox.
/// At most MOE_CPU_TOKENS tokens and MOE_CPU_SLOTS slots; `n_embd` a
/// multiple of 4. See airun-core's moe_cpu.rs.
#[allow(clippy::too_many_arguments)]
pub fn moe_cpu_post(ids: *const c_void, weights: *const c_void, sidx: *mut c_void, n_list: *const c_void,
    n_copy: *mut c_void, keep: u32, top_k: usize, n_tokens: usize, gate_tab: *const c_void, up_tab: *const c_void,
    down_tab: *const c_void, x: *const c_void, n_embd: usize, seq: *mut c_void, layer: usize, mbox: *mut c_void,
    gse: *const c_void, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: ids/weights/sidx hold n_tokens * top_k entries, the tables one
    // address per expert (gse, when set, one float), x n_tokens rows of
    // n_embd floats; mbox is the mapped mailbox of moe_cpu.rs, sized for
    // MOE_CPU_TOKENS rows of n_embd.
    unsafe { ffi::check(airun_moe_cpu_post(ids, weights, sidx, n_list, n_copy, keep as i32, top_k as i32,
        n_tokens as i32, gate_tab, up_tab, down_tab, x, n_embd as i32, seq, layer as i32, mbox, gse, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(ids, weights, sidx, n_list, n_copy, keep, top_k, n_tokens, gate_tab, up_tab, down_tab, x, n_embd,
        seq, layer, mbox, gse, stream)
}

/// Waits for the CPU's answer to the last [`moe_cpu_post`] and adds its
/// `n_tokens` rows of n_embd floats to `y`; after 50 ms it gives up and flags
/// the mailbox instead. `plus` (nullable): as many rows in VRAM, added to `y`
/// either way.
/// Then readies `sidx` (`n_tokens * top_k` entries) for the fallback expert
/// pass that must follow (only = 1): the CPU's experts when it was late, else
/// nothing.
#[allow(clippy::too_many_arguments)]
pub fn moe_cpu_wait(seq: *const c_void, mbox: *mut c_void, y: *mut c_void, plus: *const c_void, n_embd: usize,
    sidx: *mut c_void, top_k: usize, n_tokens: usize, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: as moe_cpu_post; y holds n_tokens rows of n_embd floats, and so
    // does plus unless null.
    unsafe { ffi::check(airun_moe_cpu_wait(seq, mbox, y, plus, n_embd as i32, sidx, top_k as i32, n_tokens as i32,
        stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(seq, mbox, y, plus, n_embd, sidx, top_k, n_tokens, stream)
}

/// Tokens and routed slots one CPU expert request takes (MBOX_TOKENS and
/// MBOX_PAIRS in moe.cu).
pub const MOE_CPU_TOKENS: usize = 16;
/// The u32 counters a GPU keeps of its requests to the CPU: the last one's
/// number, whether the layer went without, the layers still to go without; the
/// same of prompt batches (moe.cu); the passes whose rows were sent, and whose
/// experts were chosen (moe_few.cu).
pub const MOE_CPU_WORDS: usize = 8;
pub const MOE_CPU_SLOTS: usize = 128;

/// A prompt batch's CPU expert request (`MoeCpuPf` in moe.cu, field for
/// field): the mailbox, the prompt area's arrays in mapped host memory (as
/// device addresses), the device scratch, capacities and the link's and an
/// expert's sizes the plan weighs. See airun-core's moe_cpu.rs.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MoeCpuPf {
    pub mbox: *mut c_void,
    /// u64 [n_experts][3]: gate, up, down of each listed expert.
    pub addr: *mut c_void,
    /// f32 [n_experts]: each listed expert's gate scale.
    pub gs: *mut c_void,
    /// i32, i32, f32 [cap_pairs]: each pair's listed expert, posted row and weight.
    pub pe: *mut c_void,
    pub pr: *mut c_void,
    pub pw: *mut c_void,
    /// f32 [cap_tokens][n_embd]: the posted rows, then the CPU's sums.
    pub x: *mut c_void,
    pub y: *mut c_void,
    /// Device u8 [n_experts]: this pass's residency map (2: the CPU's), and
    /// the fallback pass's after the wait.
    pub res: *mut c_void,
    pub fb: *mut c_void,
    /// Device i32 [cap_tokens]: token -> posted row and back.
    pub rowmap: *mut c_void,
    pub rowtok: *mut c_void,
    /// Device u32 [6], shared with the decode requests (`seq` there).
    pub seq: *mut c_void,
    pub cap_tokens: i32,
    pub cap_pairs: i32,
    /// Nanoseconds per byte over the GPU's host link.
    pub link_ns_per_byte: f32,
    /// Bytes of one expert's gate, up and down.
    pub expert_bytes: f32,
}

// Mirrored by the static_assert beside MoeCpuPf in moe.cu.
const _: () = assert!(std::mem::size_of::<MoeCpuPf>() == 13 * 8 + 4 * 4);

/// Whether [`moe_grouped`] runs `n_tokens` on its tensor-core kernels, the
/// ones that honour a residency map's 2s (experts another side computes).
pub fn moe_grouped_mma(n_tokens: usize, k: usize, ff: usize, gate_row_bytes: usize, down_row_bytes: usize) -> bool {
    #[cfg(airun_cuda)]
    // SAFETY: a pure query of the sizes and the current device.
    unsafe {
        airun_moe_grouped_mma(n_tokens as i32, k as i32, ff as i32, gate_row_bytes as u64, down_row_bytes as u64) != 0
    }
    #[cfg(not(airun_cuda))]
    {
        let _ = (n_tokens, k, ff, gate_row_bytes, down_row_bytes);
        false
    }
}

/// Plans a prompt batch's CPU share and posts it (see moe_cpu_plan_kernel):
/// of the host-side experts (`resident` 0) the batch routes to, those the CPU
/// finishes sooner than the link carries them become 2 in `pf.res`, which
/// the grouped kernels must then be given as their residency map. `offsets`
/// and `perm` are [`moe_sort`]'s; `weights`, `ids` n_tokens * top_k entries;
/// `x` the n_tokens rows the experts multiply.
#[allow(clippy::too_many_arguments)]
pub fn moe_cpu_pf_post(offsets: *const c_void, perm: *const c_void, weights: *const c_void, ids: *const c_void,
    resident: *const c_void, gate_tab: *const c_void, up_tab: *const c_void, down_tab: *const c_void,
    gse: *const c_void, x: *const c_void, n_tokens: usize, top_k: usize, n_experts: usize, n_embd: usize,
    layer: usize, pf: &MoeCpuPf, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: sizes as documented; pf's arrays are sized for cap_tokens and
    // cap_pairs, the kernels skip a batch past them.
    unsafe {
        ffi::check(airun_moe_cpu_pf_post(offsets, perm, weights, ids, resident, gate_tab, up_tab, down_tab, gse, x,
            n_tokens as i32, top_k as i32, n_experts as i32, n_embd as i32, layer as i32, pf, stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(offsets, perm, weights, ids, resident, gate_tab, up_tab, down_tab, gse, x, n_tokens, top_k,
        n_experts, n_embd, layer, pf, stream)
}

/// Waits for the CPU's answer to [`moe_cpu_pf_post`]: answered, the CPU's
/// pairs' `weights` become 0 (the combine skips them); late, `pf.fb` marks
/// its experts for a grouped pass from RAM, which must follow either way.
pub fn moe_cpu_pf_wait(ids: *const c_void, weights: *mut c_void, n_tokens: usize, top_k: usize, n_experts: usize,
    pf: &MoeCpuPf, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: ids and weights hold n_tokens * top_k entries; pf as in moe_cpu_pf_post.
    unsafe {
        ffi::check(airun_moe_cpu_pf_wait(ids, weights, n_tokens as i32, top_k as i32, n_experts as i32, pf,
            stream.raw()))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(ids, weights, n_tokens, top_k, n_experts, pf, stream)
}

/// Adds the CPU's sums of an answered [`moe_cpu_pf_post`] to `y` (n_tokens
/// rows of n_embd floats).
pub fn moe_cpu_pf_add(y: *mut c_void, n_tokens: usize, n_embd: usize, pf: &MoeCpuPf, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: y holds n_tokens rows; pf as in moe_cpu_pf_post.
    unsafe { ffi::check(airun_moe_cpu_pf_add(y, n_tokens as i32, n_embd as i32, pf, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(y, n_tokens, n_embd, pf, stream)
}

/// `n_jobs` copies in one launch over `blocks` blocks: job j moves
/// `start[j + 1] - start[j]` 16-byte units from `src[j]` to `dst[j]` (u64
/// device addresses, 16-byte aligned, any of them in mapped host memory).
/// The three arrays (n_jobs, n_jobs and n_jobs + 1 entries) live on the device.
pub fn moe_copy_jobs(src: *const c_void, dst: *const c_void, start: *const c_void, n_jobs: usize, blocks: usize,
    stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: the arrays hold the entries above, each job naming a live range
    // that no other job of the launch writes.
    unsafe { ffi::check(airun_moe_copy_jobs(src, dst, start, n_jobs as i32, blocks as i32, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(src, dst, start, n_jobs, blocks, stream)
}

/// Exchanges `start[j + 1] - start[j]` 16-byte units between `a[j]` and
/// `b[j]` (u64 device addresses, 16-byte aligned, either in mapped host
/// memory), as [`moe_copy_jobs`] lays its jobs out. No two jobs may overlap.
pub fn moe_swap_jobs(a: *const c_void, b: *const c_void, start: *const c_void, n_jobs: usize, blocks: usize,
    stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: the arrays hold the entries above, each job naming two live
    // ranges that no other job of the launch touches.
    unsafe { ffi::check(airun_moe_swap_jobs(a, b, start, n_jobs as i32, blocks as i32, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(a, b, start, n_jobs, blocks, stream)
}

/// `counts[ids[i]] += 1` for the `n` routed ids (u32 counts).
pub fn moe_count(ids: *const c_void, counts: *mut c_void, n: usize, stream: &Stream) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: `ids` holds n expert ids, each below counts' length.
    unsafe { ffi::check(airun_moe_count(ids, counts, n as i32, stream.raw())) }
    #[cfg(not(airun_cuda))]
    needs_cuda!(ids, counts, n, stream)
}

pub fn sigmoid_scale_rows(
    x: *mut c_void,
    logit: *const c_void,
    n_tokens: usize,
    width: usize,
    stream: &Stream,
) -> Result<()> {
    #[cfg(airun_cuda)]
    // SAFETY: `x` holds n_tokens * width floats; `logit` holds n_tokens.
    unsafe {
        ffi::check(airun_sigmoid_scale_rows(
            x,
            logit,
            n_tokens as i32,
            width as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(airun_cuda))]
    needs_cuda!(x, logit, n_tokens, width, stream)
}

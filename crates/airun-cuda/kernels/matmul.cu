// Quantized matrix-vector / matrix-matrix products.
//
// Decode (one token) is memory bound: the weights are read once and every byte
// fetched is used exactly once, so the win comes from reading the packed form
// straight into registers and never materialising a dequantized copy. Each
// warp owns a few output rows and strides over their 32-element groups.
//
// Prefill (many tokens) amortizes each fetched weight group across a register
// tile of tokens x rows, and additionally runs on the integer (dp4a) path
// against quantized activations where the weight type has one. Decode stays on
// the exact f32 path, which is also bit-identical to the CPU reference.
//
// A caution for future tuning, learned the hard way: the tile sizes appear
// both in the template instantiation and in the dispatch's grid arithmetic.
// Sweeping one without the other computes a fraction of the output and looks
// like a huge speedup while producing garbage -- `airun bench` does not check
// outputs. Change the defines, never the instantiations, and hold perplexity
// constant across any kernel experiment.

#include <cmath>
#include "dequant.cuh"
#include "vecdotq.cuh"
#include "mmq.cuh"

#define ROWS_PER_BLOCK 4

// f32 prefill tile (tokens x rows). vals[ROWS][32] keeps ROWS small; 16x4
// measured best (see the q8 defines below for the sweep method).
#define TOKENS_PER_BLOCK 16

// How many output rows one warp carries in the decode kernel.
//
// A lane needs 8 float4 loads to pull its 32-element slice of `x`, against 2
// 16-byte loads for a Q4_K weight group -- so at one row per warp the vector,
// not the weights, dominates the load pipeline, and every warp re-reads all of
// `x` for its own row. Holding several rows per warp loads that slice once and
// spends it against each row's weights. Widening the *block* does not help:
// the redundancy is per warp, and each warp reads the whole vector regardless.
//
// 4 is where this peaked on a Q4_K 9B: 1 row gives 57 tok/s, 4 gives 75, and 8
// falls back to 61 as the extra accumulators cost more occupancy than the saved
// loads buy back.
#define ROWS_PER_WARP 4

// y[0][row] = dot(W[row], x[0]) for ROWS_PER_WARP rows -- the decode path.
//
// W is row-major with `row_bytes` between rows -- rows are individually block
// aligned, which is how GGUF stores them.
//
// Kept separate from the token-tiled kernel below rather than instantiated from
// it at TOKENS == 1: even with the tile bounds constant-folded, the tiled form
// measured ~3% slower here (134 -> 130 tok/s on a 1.7B Q8_0). Decode is the
// path a user waits on token by token, so it gets its own kernel.
//
// Each row still accumulates its groups in the same order as before, so the
// result is bit-identical to the one-row-per-warp version.
// ROWS_PER_WARP rows starting at row0 of one matrix, for one token: the body of
// the decode kernels below.
template <int TYPE>
__device__ __forceinline__ void matvec_rows(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int row0,
    const int n_rows,
    const size_t row_bytes) {

    // Warp-uniform: derived from blockIdx and threadIdx.y only, so the loops
    // below exit together and warp_reduce_sum always sees a full warp.
    const int n_row = min(ROWS_PER_WARP, n_rows - row0);
    const int groups = K / 32;

    float acc[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    for (int g = threadIdx.x; g < groups; g += 32) {
        // Q8_0: every row's bytes are requested before any is used; left to
        // itself the compiler held rows 2 and 3 back until rows 0 and 1 were
        // done.
        q8_0_raw raw[ROWS_PER_WARP];
        if constexpr (TYPE == AIRUN_TYPE_Q8_0) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                q8_0_load(w + (size_t)(row0 + min(r, n_row - 1)) * row_bytes, g, raw[r]);
            }
        }
        // 32 floats == 8 float4 loads; x is 16-byte aligned at every group.
        float xv[32];
        const float4* xg = (const float4*)x + g * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = xg[i];
            xv[i * 4 + 0] = v.x;
            xv[i * 4 + 1] = v.y;
            xv[i * 4 + 2] = v.z;
            xv[i * 4 + 3] = v.w;
        }

        // No early exit for a short last warp: rows past the end re-read the
        // last row and their sums are dropped below. A `break` here made every
        // row's loads wait for the previous row's arithmetic -- one row in
        // flight per warp, and ncu put nearly all stall samples on the first
        // use of each load. Branch-free, the loads of all rows go out together.
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float vals[32];
            if constexpr (TYPE == AIRUN_TYPE_Q8_0) {
                q8_0_decode(raw[r], vals);
            } else {
                decode_group<TYPE>(w + (size_t)(row0 + min(r, n_row - 1)) * row_bytes, g, vals);
            }
#pragma unroll
            for (int i = 0; i < 32; ++i) acc[r] = fmaf(vals[i], xv[i], acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        if (r >= n_row) break;
        const float s = warp_reduce_sum(acc[r]);
        if (threadIdx.x == 0) {
            y[row0 + r] = s;
        }
    }
}

template <int TYPE>
__global__ __launch_bounds__(32 * ROWS_PER_BLOCK) void matvec_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    const int row0 = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.y) * ROWS_PER_WARP;
    if (row0 >= n_rows) return;
    matvec_rows<TYPE>(w, x, y, K, row0, n_rows, row_bytes);
}

// matvec_kernel for rows of at most 16 groups (K <= 512: Qwen4-35B-A3B's
// rank-256 hyper-connection up projection, 8192 x 256 twice a layer). A lane
// per group left 24 of 32 lanes idle there: 9 us for 2.2 MB on a 5060 Ti. The
// warp's lanes form teams of L (8 or 16), a row per team at a time, as
// matvec_q8_short_kernel does for 2..8 tokens. Each lane sums its one group
// as matvec_rows does, and a team's reduction is the tail of warp_reduce_sum's
// tree (the lanes it drops held zeros): the sums are matvec_kernel's to the bit.
template <int TYPE, int L>
__global__ __launch_bounds__(32 * ROWS_PER_BLOCK) void matvec_short_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    constexpr int TEAMS = 32 / L;
    const int g = threadIdx.x % L, team = threadIdx.x / L;
    const int groups = K / 32;
    // The warp's rows: ROWS_PER_WARP rounds of TEAMS consecutive rows.
    const int row0 = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.y) * ROWS_PER_WARP * TEAMS;
    if (row0 >= n_rows) return;

    float acc[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;
    if (g < groups) {
        q8_0_raw raw[ROWS_PER_WARP];
        if constexpr (TYPE == AIRUN_TYPE_Q8_0) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                q8_0_load(w + (size_t)min(row0 + r * TEAMS + team, n_rows - 1) * row_bytes, g, raw[r]);
            }
        }
        float xv[32];
        const float4* xg = (const float4*)x + g * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = xg[i];
            xv[i * 4 + 0] = v.x;
            xv[i * 4 + 1] = v.y;
            xv[i * 4 + 2] = v.z;
            xv[i * 4 + 3] = v.w;
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float vals[32];
            if constexpr (TYPE == AIRUN_TYPE_Q8_0) {
                q8_0_decode(raw[r], vals);
            } else {
                decode_group<TYPE>(w + (size_t)min(row0 + r * TEAMS + team, n_rows - 1) * row_bytes, g, vals);
            }
#pragma unroll
            for (int i = 0; i < 32; ++i) acc[r] = fmaf(vals[i], xv[i], acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float s = acc[r];
#pragma unroll
        for (int off = L / 2; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        const int row = row0 + r * TEAMS + team;
        if (g == 0 && row < n_rows) y[row] = s;
    }
}

// Decode FFN: gate and up rows against the same x, SwiGLU applied on the way
// out -- y = silu(gate x) * (up x) -- in one launch, as llama.cpp's fused
// mul_mat_vec_q does. Each warp carries the same R rows of both matrices, so
// every x slice it loads serves 2R rows. Measured on Qwen3-4B: 178 us for gate
// and up as two launches, against 163 us in llama.cpp's; Q8_0's explicit
// load-then-decode (below) took it from 128 registers to 80 and from 170 to
// 161 us, llama.cpp's 159.
template <int TYPE, int R>
__global__ __launch_bounds__(32 * ROWS_PER_BLOCK) void matvec_glu_kernel(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    const int row0 = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.y) * R;
    if (row0 >= n_rows) return;
    const int n_row = min(R, n_rows - row0);
    const int groups = K / 32;

    float ag[R], au[R];
#pragma unroll
    for (int r = 0; r < R; ++r) ag[r] = au[r] = 0.0f;

    for (int g = threadIdx.x; g < groups; g += 32) {
        q8_0_raw rg[R], ru[R];
        if constexpr (TYPE == AIRUN_TYPE_Q8_0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const size_t off = (size_t)(row0 + min(r, n_row - 1)) * row_bytes;
                q8_0_load(wg + off, g, rg[r]);
                q8_0_load(wu + off, g, ru[r]);
            }
        }
        float xv[32];
        const float4* xg = (const float4*)x + g * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = xg[i];
            xv[i * 4 + 0] = v.x;
            xv[i * 4 + 1] = v.y;
            xv[i * 4 + 2] = v.z;
            xv[i * 4 + 3] = v.w;
        }
        // Branch-free for the reason in matvec_rows.
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t off = (size_t)(row0 + min(r, n_row - 1)) * row_bytes;
            float vals[32];
            if constexpr (TYPE == AIRUN_TYPE_Q8_0) q8_0_decode(rg[r], vals);
            else decode_group<TYPE>(wg + off, g, vals);
#pragma unroll
            for (int i = 0; i < 32; ++i) ag[r] = fmaf(vals[i], xv[i], ag[r]);
            if constexpr (TYPE == AIRUN_TYPE_Q8_0) q8_0_decode(ru[r], vals);
            else decode_group<TYPE>(wu + off, g, vals);
#pragma unroll
            for (int i = 0; i < 32; ++i) au[r] = fmaf(vals[i], xv[i], au[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= n_row) break;
        const float g = warp_reduce_sum(ag[r]);
        const float u = warp_reduce_sum(au[r]);
        // Same accumulation order as matvec_kernel and the same SwiGLU as
        // swiglu_kernel, so decode stays bit-identical to the unfused path.
        if (threadIdx.x == 0) y[row0 + r] = (g / (1.0f + __expf(-g))) * u;
    }
}
// Three matrices against the same x in one launch: the q, k and v projections
// of a decode step. On their own k and v (1024 rows on Qwen3-4B) are 64-block
// grids that kept DRAM at half its bandwidth -- 15.6 us each where the bytes
// justify 8 -- and q at 71%. As one 6144-row grid they stream like the big FFN
// matrices. Each warp's rows lie in one matrix: the boundaries are multiples of
// ROWS_PER_WARP, which dispatch checks.
template <int TYPE>
__global__ __launch_bounds__(32 * ROWS_PER_BLOCK) void matvec3_kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    const float* __restrict__ x,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
    const int K, const int n0, const int n1, const int n2,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    int row = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.y) * ROWS_PER_WARP;
    if (row < n0) {
        matvec_rows<TYPE>(w0, x, y0, K, row, n0, row_bytes);
    } else if ((row -= n0) < n1) {
        matvec_rows<TYPE>(w1, x, y1, K, row, n1, row_bytes);
    } else if ((row -= n1) < n2) {
        matvec_rows<TYPE>(w2, x, y2, K, row, n2, row_bytes);
    }
}
// One block per output row, for decode against matrices too narrow to fill
// the GPU with row parallelism. The 9B's 32-row alpha/beta projections ran on
// a 2-block grid through the warp-per-rows kernel -- 36us each at essentially
// zero utilization, twice per linear layer, which was 15% of a decode step.
// Here 128 threads split the row's groups and a block reduction folds them;
// the reduction order differs from the warp kernel's, so this path is held to
// the selftest bound rather than bit equality, and dispatch only takes it for
// matrices the exact kernel serves badly.
template <int TYPE>
__global__ __launch_bounds__(128) void matvec_tallk_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    const int row = blockIdx.x;
    if (row >= n_rows) return;
    // A few tokens (a --parallel step, an MTP verify): one per blockIdx.y. The
    // row is small enough to come from L2 after the first.
    x += (size_t)blockIdx.y * K;
    y += (size_t)blockIdx.y * n_rows;

    const int groups = K / 32;
    const uint8_t* wr = w + (size_t)row * row_bytes;

    float acc = 0.0f;
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
        float vals[32];
        decode_group<TYPE>(wr, g, vals);
        const float4* xg = (const float4*)x + g * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = xg[i];
            acc = fmaf(vals[i * 4 + 0], v.x, acc);
            acc = fmaf(vals[i * 4 + 1], v.y, acc);
            acc = fmaf(vals[i * 4 + 2], v.z, acc);
            acc = fmaf(vals[i * 4 + 3], v.w, acc);
        }
    }

    __shared__ float red[4];
    acc = block_reduce_sum(acc, red);
    if (threadIdx.x == 0) {
        y[row] = acc;
    }
}

// A matrix of a few rows against several tokens: a warp per token, its lanes
// over the row's groups, every row of the matrix in turn. A MoE's shared-expert
// gate is a single row; parallel over rows, one block did all the tokens --
// 40 to 80 us a layer on the 35B-A3B at 16 to 128 prompt tokens, where reading
// the activations once takes a few. The rows come from L2 after the first warp.
#define FEW_ROWS 4
template <int TYPE>
__global__ __launch_bounds__(128) void matvec_few_rows_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (t >= n_tokens) return;
    const float* xt = x + (size_t)t * K;
    const int groups = K / 32;
    float acc[FEW_ROWS] = {};
    for (int g = lane; g < groups; g += 32) {
        float xv[32];
        const float4* xg = (const float4*)xt + g * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = xg[i];
            xv[i * 4 + 0] = v.x; xv[i * 4 + 1] = v.y; xv[i * 4 + 2] = v.z; xv[i * 4 + 3] = v.w;
        }
#pragma unroll
        for (int r = 0; r < FEW_ROWS; ++r) {
            if (r >= n_rows) break;
            float vals[32];
            decode_group<TYPE>(w + (size_t)r * row_bytes, g, vals);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) s = fmaf(vals[i], xv[i], s);
            acc[r] += s;
        }
    }
#pragma unroll
    for (int r = 0; r < FEW_ROWS; ++r) {
        if (r >= n_rows) break;
        const float s = warp_reduce_sum(acc[r]);
        if (lane == 0) y[(size_t)t * n_rows + r] = s;
    }
}

// An F32 matrix of a few hundred rows (a MoE router: 256 x 2048) against a
// batch, in exact f32: a warp per row, its lanes four columns each, the batch's
// activations staged 128 columns at a time in shared memory for the block's
// four rows; blocks split the rows and the tokens, 32 at a time (with eight rows
// and every token in a block, the router's 32 blocks lost to the WMMA kernel
// from 128 tokens). matvec_tallk_kernel, a block per row and
// per token, took 80 us a layer for 16 tokens on the 35B-A3B; the fp16 WMMA
// kernel 110 us for 128. Rows past the end compute row 0 and are not stored.
#define F32_ROWS_TT 32
#define F32_ROWS_RB 4
__global__ __launch_bounds__(32 * F32_ROWS_RB) void matvec_f32_rows_kernel(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens) {
    AIRUN_PDL_WAIT();

    __shared__ float4 xs[F32_ROWS_TT * 32];   // [token][128 columns]
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * F32_ROWS_RB + warp;
    const bool row_ok = r < n_rows;
    const float4* wr = (const float4*)(w + (size_t)(row_ok ? r : 0) * K);
    {
        const int t0 = blockIdx.y * F32_ROWS_TT;
        const int nt = min(F32_ROWS_TT, n_tokens - t0);
        float acc[F32_ROWS_TT];
#pragma unroll
        for (int t = 0; t < F32_ROWS_TT; ++t) acc[t] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 128) {
            __syncthreads();   // every warp is done with the previous slice
            for (int i = threadIdx.x; i < nt * 32; i += 32 * F32_ROWS_RB) {
                xs[i] = ((const float4*)(x + (size_t)(t0 + i / 32) * K + k0))[i % 32];
            }
            __syncthreads();
            const float4 wv = wr[k0 / 4 + lane];
#pragma unroll
            for (int t = 0; t < F32_ROWS_TT; ++t) {
                if (t < nt) {
                    const float4 xv = xs[t * 32 + lane];
                    acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                }
            }
        }
#pragma unroll
        for (int t = 0; t < F32_ROWS_TT; ++t) {
            if (t < nt) {
                const float s = warp_reduce_sum(acc[t]);
                if (lane == 0 && row_ok) y[(size_t)(t0 + t) * n_rows + r] = s;
            }
        }
    }
}

// matvec_f32_rows_kernel for 2..8 tokens: a block a row, its 128 threads four
// columns at a time, every token's activations (from L2 after the first
// block) against the row read once. The rows kernel's 64 blocks staged the
// activations through shared memory 128 columns at a time, two barriers
// each: a 3-token verify's MoE router (256 x 2048) took 12.5 us on a 5060 Ti,
// a third of what its 2 MB allow. Each token's dot is summed in another
// order than the rows kernel's, so this path is held to the selftest bound.
template <int NT>
__global__ __launch_bounds__(128) void matvec_f32_narrow_kernel(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens) {
    AIRUN_PDL_WAIT();

    const int row = blockIdx.x;
    const float4* wr = (const float4*)(w + (size_t)row * K);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int c = threadIdx.x; c < K / 4; c += 128) {
        const float4 wv = wr[c];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < n_tokens) {
                const float4 xv = ((const float4*)(x + (size_t)t * K))[c];
                acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
            }
        }
    }
    __shared__ float red[NT][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0) red[t][warp] = s;
    }
    __syncthreads();
    if (threadIdx.x < NT && threadIdx.x < n_tokens) {
        const int t = threadIdx.x;
        y[(size_t)t * n_rows + row] = (red[t][0] + red[t][1]) + (red[t][2] + red[t][3]);
    }
}

// AIRUN_NO_FEW_ROWS=1 sends a matrix of a few rows back to the row-parallel
// kernels.
static bool few_rows_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_FEW_ROWS");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

#define PREFILL_ROWS 4
// Tokens up to which a narrow matrix stays on matvec_tallk_kernel.
#define TALLK_TOKENS 16

// Integer-path prefill tile, separate from the f32 one because the register
// pressure differs: the dp4a kernel holds no decoded-float arrays, only the
// accumulators, so it can afford a different shape.
#define Q8_TOKENS_PER_BLOCK 16
#define Q8_PREFILL_ROWS 4

// Same product for TOKENS consecutive tokens and ROWS consecutive rows at once
// -- the prefill path. Every accumulator still walks its groups in the order
// the decode kernel uses, so results stay bit-identical.
template <int TYPE, int TOKENS, int ROWS>
__global__ __launch_bounds__(32 * ROWS_PER_BLOCK) void matvec_tiled_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    const int row0 = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.y) * ROWS;
    if (row0 >= n_rows) return;

    const int tok0 = blockIdx.y * TOKENS;
    // Derived from blockIdx and threadIdx.y alone, so every lane agrees and the
    // exits below stay warp-uniform -- warp_reduce_sum needs a full warp.
    const int n_tok = min(TOKENS, n_tokens - tok0);
    const int n_row = min(ROWS, n_rows - row0);

    const int groups = K / 32;

    float acc[TOKENS][ROWS];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[t][r] = 0.0f;

    for (int g = threadIdx.x; g < groups; g += 32) {
        float vals[ROWS][32];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (r >= n_row) break;
            decode_group<TYPE>(w + (size_t)(row0 + r) * row_bytes, g, vals[r]);
        }

#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            if (t >= n_tok) break;
            // 32 floats == 8 float4 loads; x is 16-byte aligned at every group.
            const float4* xg = (const float4*)(x + (size_t)(tok0 + t) * K) + g * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 v = xg[i];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    if (r >= n_row) break;
                    acc[t][r] = fmaf(vals[r][i * 4 + 0], v.x, acc[t][r]);
                    acc[t][r] = fmaf(vals[r][i * 4 + 1], v.y, acc[t][r]);
                    acc[t][r] = fmaf(vals[r][i * 4 + 2], v.z, acc[t][r]);
                    acc[t][r] = fmaf(vals[r][i * 4 + 3], v.w, acc[t][r]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        if (t >= n_tok) break;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (r >= n_row) break;
            const float s = warp_reduce_sum(acc[t][r]);
            if (threadIdx.x == 0) {
                y[(size_t)(tok0 + t) * n_rows + row0 + r] = s;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor-core path: fp16 tiles in shared memory, fp32 accumulation.
//
// Large-batch prefill is arithmetic bound, and the register-tiled kernels top
// out around 4 MACs per instruction (dp4a). The tensor cores do a 16x16x16
// matrix product per warp instruction, an order of magnitude more. Weights are
// dequantized tile-by-tile into shared fp16 through the same decode_group
// oracle every other kernel uses, so this path works for every weight type,
// and the activation is rounded once to fp16 -- an 11-bit mantissa, which is
// *less* loss than the 8-bit codes the dp4a path feeds on.
//
// Accumulation is fp32. Not bit-identical to the f32 reference (fp16 rounding
// of both operands); validated by the selftest bound and end-to-end
// perplexity, and AIRUN_MATVEC_F32=1 forces the exact path throughout.
// ---------------------------------------------------------------------------

#include <mma.h>

// Output tile per block: WMMA_TR rows x WMMA_TC tokens, 4 warps, each warp
// owning a 16-row slice across all WMMA_TC tokens. K advances in 64-wide
// slabs (two 32-element quant groups), staged through shared memory.
// Output tile per block: TR rows x TC tokens; K advances in TK-wide slabs
// (multiples of 32, i.e. whole quant groups), staged through one shared-memory
// buffer. Double buffering was tried and measured slower (983 -> 908 tok/s on
// the 9B): the second buffer pushes shared memory to 92 KiB, which caps the SM
// at one block and starves the L1 that the staging loads live off. The
// latency-hiding the pipeline was meant to buy, the extra resident warps of
// the leaner layout buy better.
//
// Tile sizes are template parameters because the right size is a function of
// the shared memory the architecture offers: an 87 KiB tile that suits
// Blackwell does not launch on Turing's 64 KiB limit, so dispatch picks a
// configuration per device at runtime.
#define WMMA_PAD 8

template <int TYPE, int TR, int TC, int TK>
__global__ __launch_bounds__(32 * TR / 16) void matvec_wmma_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    using namespace nvcuda::wmma;

    constexpr int WARPS = TR / 16;
    constexpr int THREADS = 32 * WARPS;
    constexpr int LD = TK + WMMA_PAD;

    // Dynamic so the tiles can exceed the 48 KiB static limit; the dispatch
    // raises the function's shared-memory ceiling before launching.
    extern __shared__ half wmma_smem[];
    half (*ws)[LD] = (half (*)[LD])wmma_smem;
    half (*xs)[LD] = (half (*)[LD])(wmma_smem + TR * LD);

    const int row0 = blockIdx.x * TR;
    const int tok0 = blockIdx.y * TC;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    fragment<accumulator, 16, 16, 16, float> acc[TC / 16];
#pragma unroll
    for (int i = 0; i < TC / 16; ++i) fill_fragment(acc[i], 0.0f);

    // Stages one TK-wide slab of weights and activations. Edge rows and
    // tokens stage zeros so the fragment math needs no bounds checks; the
    // fp16 rounding happens here, once per staged element.
    auto stage = [&](int k0) {
        for (int task = threadIdx.x; task < TR * (TK / 32); task += THREADS) {
            const int r = task / (TK / 32);
            const int gsub = task % (TK / 32);
            const int row = row0 + r;
            half* dst = &ws[r][gsub * 32];
            if (row < n_rows) {
                float vals[32];
                decode_group<TYPE>(w + (size_t)row * row_bytes,
                                   k0 / 32 + gsub, vals);
#pragma unroll
                for (int i = 0; i < 32; ++i) dst[i] = __float2half(vals[i]);
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) dst[i] = __float2half(0.0f);
            }
        }
        // Token-major, so the b fragment reads it as a column-major k x token
        // matrix.
        for (int task = threadIdx.x; task < TC * (TK / 32); task += THREADS) {
            const int t = task / (TK / 32);
            const int gsub = task % (TK / 32);
            const int tok = tok0 + t;
            half* dst = &xs[t][gsub * 32];
            if (tok < n_tokens) {
                const float* src = x + (size_t)tok * K + k0 + gsub * 32;
#pragma unroll
                for (int i = 0; i < 32; ++i) dst[i] = __float2half(src[i]);
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) dst[i] = __float2half(0.0f);
            }
        }
    };

    for (int k0 = 0; k0 < K; k0 += TK) {
        stage(k0);
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < TK; kk += 16) {
            fragment<matrix_a, 16, 16, 16, half, row_major> a;
            load_matrix_sync(a, &ws[warp * 16][kk], LD);
#pragma unroll
            for (int j = 0; j < TC / 16; ++j) {
                fragment<matrix_b, 16, 16, 16, half, col_major> b;
                load_matrix_sync(b, &xs[j * 16][kk], LD);
                mma_sync(acc[j], a, b, acc[j]);
            }
        }
        __syncthreads();
    }

    // y[token][row]: element (m=row, n=token) lives at y[n * n_rows + m],
    // which is a column-major view with leading dimension n_rows. Edge tiles
    // spill into a staging buffer first so nothing writes out of bounds.
    const int rows_here = n_rows - row0;
    const int toks_here = n_tokens - tok0;
    if (rows_here >= TR && toks_here >= TC) {
#pragma unroll
        for (int j = 0; j < TC / 16; ++j) {
            store_matrix_sync(&y[(size_t)(tok0 + j * 16) * n_rows + row0 + warp * 16],
                              acc[j], n_rows, mem_col_major);
        }
    } else {
        // Reuse the weight tile's shared memory as a 16x16 float staging pad
        // per warp; fragments cannot be indexed directly by (m, n).
        float* pad = (float*)&ws[warp * 16][0];
#pragma unroll
        for (int j = 0; j < TC / 16; ++j) {
            store_matrix_sync(pad, acc[j], 16, mem_col_major);
            __syncwarp();
            for (int e = lane; e < 16 * 16; e += 32) {
                const int n = e / 16;
                const int m = e % 16;
                const int row = row0 + warp * 16 + m;
                const int tok = tok0 + j * 16 + n;
                if (row < n_rows && tok < n_tokens) {
                    y[(size_t)tok * n_rows + row] = pad[n * 16 + m];
                }
            }
            __syncwarp();
        }
    }
}

// The two launch configurations dispatch chooses between at runtime:
// Blackwell/Ampere-class devices take the tall double-buffered tile, Turing
// the one that fits its 64 KiB dynamic shared-memory ceiling.
#define WMMA_BIG_TR 256
#define WMMA_BIG_TC 96
#define WMMA_BIG_TK 64
#define WMMA_SMALL_TR 128
#define WMMA_SMALL_TC 64
#define WMMA_SMALL_TK 64
// For few rows and a long K (the hyper-connection down projection, 320 rows x
// 10240; the MoE router, 512 x 2560) the big tile made ~12 blocks for a 70-SM
// card, each walking all of K: the tensor cores sat mostly idle. A small tile
// spreads the same work over ~7x the blocks.
#define WMMA_MID_TR 64
#define WMMA_MID_TC 32
#define WMMA_MID_TK 64

// ---------------------------------------------------------------------------
// Integer (dp4a) path: quantized activations against quantized weights.
// See vecdotq.cuh for the trade being made and the validation story.
// ---------------------------------------------------------------------------

// f32 -> block_q8a, one thread per 32-element group. Memory bound and tiny
// next to any matvec that consumes it.
// One warp per group, a lane per element: loads and stores are coalesced and
// the max and sum are shuffles. A thread per group (the previous form) had the
// lanes of a warp 128 bytes apart and took 26 ms of a 512-token Qwen3-4B
// prefill for ~1.3 GB of traffic. Same arithmetic as before, so the CPU mirror
// in selftest is unchanged.
__global__ void quantize_q8a_kernel(
    const float* __restrict__ x,
    block_q8a* __restrict__ out,
    const int64_t n_groups) {
    AIRUN_PDL_WAIT();

    const int64_t g = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= n_groups) return;   // g is warp-uniform

    const float v = x[g * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));

    const float d  = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    // Round-to-nearest-even, mirrored by round_ties_even in the CPU check.
    const int qi = __float2int_rn(v * id);
    int sum = qi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);

    out[g].qs[lane] = (int8_t)qi;
    if (lane == 0) out[g].ds = __floats2half2_rn(d, d * (float)sum);
}

// Decode: same warp layout as matvec_kernel, integer dots instead of FMAs.
template <int TYPE>
__global__ __launch_bounds__(32 * ROWS_PER_BLOCK) void matvec_q8_kernel(
    const uint8_t* __restrict__ w,
    const block_q8a* __restrict__ xq,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    const int row0 = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.y) * ROWS_PER_WARP;
    if (row0 >= n_rows) return;

    const int n_row = min(ROWS_PER_WARP, n_rows - row0);
    const int groups = K / 32;

    float acc[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    for (int g = threadIdx.x; g < groups; g += 32) {
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            if (r >= n_row) break;
            acc[r] += q8dot<TYPE>::dot(w + (size_t)(row0 + r) * row_bytes, g, xq);
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        if (r >= n_row) break;
        const float s = warp_reduce_sum(acc[r]);
        if (threadIdx.x == 0) {
            y[row0 + r] = s;
        }
    }
}

// Decode for the 4-bit types: a block of 128 threads covers the whole K of R
// rows, so every group of a short row is requested at once. With a warp per
// four rows (matvec_q8_kernel) a 5120-wide row is five groups per lane, and
// the loads of one iteration were too few bytes in flight to keep DRAM busy:
// the 27B NVFP4 decode ran its matvecs at 73% of bandwidth.
#define WIDE_THREADS 128
template <int TYPE, int R>
__global__ __launch_bounds__(WIDE_THREADS) void matvec_q8_wide_kernel(
    const uint8_t* __restrict__ w,
    const block_q8a* __restrict__ xq,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    const int row0 = blockIdx.x * R;
    const int groups = K / 32;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int g = threadIdx.x; g < groups; g += WIDE_THREADS) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] += q8dot<TYPE>::dot(w + (size_t)min(row0 + r, n_rows - 1) * row_bytes, g, xq);
        }
    }

    __shared__ float red[R][WIDE_THREADS / 32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float s = warp_reduce_sum(acc[r]);
        if (lane == 0) red[r][warp] = s;
    }
    __syncthreads();
    if (threadIdx.x < R && row0 + threadIdx.x < n_rows) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < WIDE_THREADS / 32; ++i) s += red[threadIdx.x][i];
        y[row0 + threadIdx.x] = s;
    }
}

// The grid IQ types (IQ2_S, IQ3_S, IQ3_XXS) for 1..NT tokens: a warp per row,
// so a 5120-wide row is exactly 5 groups a lane (a 128-thread row left the
// second pass of 160 groups three-quarters idle), the codebook copied into
// shared memory once per block (the lanes' scattered reads of the global
// table were many L1 wavefronts each), and persistent blocks walking the rows
// so the copy is paid ~once per SM. Each group is decoded once and spent on
// every token (q8codes).
#define IQ_WARPS 8
// Rows per warp: each activation group is loaded once for all of them. Two
// for one token (four measured slower there), four for a verify's few, where
// the per-token activation loads are the larger cost.
#ifndef IQ_VERIFY_ROWS
#define IQ_VERIFY_ROWS 4
#endif
template <int NT> struct iq_rows { static constexpr int value = NT == 1 ? 2 : IQ_VERIFY_ROWS; };
// STAGE: the tokens' activations are copied into shared memory once per block,
// codes 16-byte aligned, so a lane reads a group's 32 codes as two 16-byte
// loads instead of eight 4-byte ones (36-byte blocks are only 4-byte
// aligned). For up to IQ_STAGE_TOKENS tokens of up to IQ_STAGE_GROUPS groups.
#define IQ_STAGE_TOKENS 4
#define IQ_STAGE_GROUPS 160   // a 5120-wide row; wider ones go by chunks (matvec_iq_chunk_kernel)
// Three blocks an SM for a verify (NT > 1): 109 registers and 36 KB of shared
// memory a block held it to two, a third of the warps, and the kernel waited
// on latency with DRAM half busy.
template <int TYPE, int NT, bool STAGE = false>
__global__ __launch_bounds__(32 * IQ_WARPS, NT > 1 ? 3 : 1) void matvec_iq_kernel(
    const uint8_t* __restrict__ w,
    const block_q8a* __restrict__ xq,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();
    using D = q8decode<TYPE>;
    using grid_t = typename D::grid_t;
    constexpr int IQ_ROWS = iq_rows<NT>::value;
    __shared__ grid_t grid[D::GRID];
    constexpr int SQ = STAGE ? IQ_STAGE_TOKENS * IQ_STAGE_GROUPS : 1;
    __shared__ uint4 sq[SQ][2];
    __shared__ float sd[SQ];
    for (int i = threadIdx.x; i < D::GRID; i += blockDim.x) grid[i] = D::table()[i];
    const int groups = K / 32;
    if constexpr (STAGE) {
        // Word by word: the source blocks are 4-byte aligned.
        for (int i = threadIdx.x; i < n_tokens * groups * 8; i += blockDim.x) {
            const int tg = i >> 3, wd = i & 7;
            ((uint32_t*)sq[tg])[wd] = ((const uint32_t*)xq[tg].qs)[wd];
        }
        for (int i = threadIdx.x; i < n_tokens * groups; i += blockDim.x) sd[i] = __low2float(xq[i].ds);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int step = gridDim.x * IQ_WARPS * IQ_ROWS;
    for (int row0 = (blockIdx.x * IQ_WARPS + warp) * IQ_ROWS; row0 < n_rows; row0 += step) {
        const uint8_t* wr[IQ_ROWS];
#pragma unroll
        for (int r = 0; r < IQ_ROWS; ++r) wr[r] = w + (size_t)min(row0 + r, n_rows - 1) * row_bytes;
        float acc[NT][IQ_ROWS];
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int r = 0; r < IQ_ROWS; ++r) acc[t][r] = 0.0f;
        for (int g = lane; g < groups; g += 32) {
            q8codes c[IQ_ROWS];
#pragma unroll
            for (int r = 0; r < IQ_ROWS; ++r) D::run(wr[r], g, c[r], grid);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < n_tokens) {
                    int av[8];
                    float da;
                    if constexpr (STAGE) {
                        const uint4 lo = sq[t * groups + g][0], hi = sq[t * groups + g][1];
                        av[0] = (int)lo.x; av[1] = (int)lo.y; av[2] = (int)lo.z; av[3] = (int)lo.w;
                        av[4] = (int)hi.x; av[5] = (int)hi.y; av[6] = (int)hi.z; av[7] = (int)hi.w;
                        da = sd[t * groups + g];
                    } else {
                        const block_q8a& a = xq[(size_t)t * groups + g];
                        const int* aw = (const int*)a.qs;
#pragma unroll
                        for (int i = 0; i < 8; ++i) av[i] = aw[i];
                        da = __low2float(a.ds);
                    }
#pragma unroll
                    for (int r = 0; r < IQ_ROWS; ++r) {
                        int d0 = 0, d1 = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) d0 = __dp4a(c[r].v[i], av[i], d0);
#pragma unroll
                        for (int i = 4; i < 8; ++i) d1 = __dp4a(c[r].v[i], av[i], d1);
                        acc[t][r] += da * (c[r].w0 * (float)d0 + c[r].w1 * (float)d1);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tokens) break;
#pragma unroll
            for (int r = 0; r < IQ_ROWS; ++r) {
                const float s = warp_reduce_sum(acc[t][r]);
                if (lane == 0 && row0 + r < n_rows) y[(size_t)t * n_rows + row0 + r] = s;
            }
        }
    }
}

// matvec_iq_kernel's STAGE for rows wider than IQ_STAGE_GROUPS groups (a 27B's
// ffn_down, 544): the activations are staged a chunk of groups at a time,
// and the block's warps walk their rows chunk by chunk between barriers,
// keeping the sums in registers. Each chunk is restaged per pass of
// IQ_WARPS x rows, which the L2 serves.
template <int TYPE, int NT>
__global__ __launch_bounds__(32 * IQ_WARPS, 3) void matvec_iq_chunk_kernel(
    const uint8_t* __restrict__ w,
    const block_q8a* __restrict__ xq,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();
    using D = q8decode<TYPE>;
    using grid_t = typename D::grid_t;
    constexpr int IQ_ROWS = iq_rows<NT>::value;
    constexpr int CH = IQ_STAGE_GROUPS;
    __shared__ grid_t grid[D::GRID];
    __shared__ uint4 sq[IQ_STAGE_TOKENS * CH][2];
    __shared__ float sd[IQ_STAGE_TOKENS * CH];
    for (int i = threadIdx.x; i < D::GRID; i += blockDim.x) grid[i] = D::table()[i];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int groups = K / 32;
    constexpr int RPB = IQ_WARPS * IQ_ROWS;
    for (int base = blockIdx.x * RPB; base < n_rows; base += gridDim.x * RPB) {
        const int row0 = base + warp * IQ_ROWS;
        const uint8_t* wr[IQ_ROWS];
#pragma unroll
        for (int r = 0; r < IQ_ROWS; ++r) wr[r] = w + (size_t)min(row0 + r, n_rows - 1) * row_bytes;
        float acc[NT][IQ_ROWS];
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int r = 0; r < IQ_ROWS; ++r) acc[t][r] = 0.0f;
        for (int c0 = 0; c0 < groups; c0 += CH) {
            const int cn = min(CH, groups - c0);
            __syncthreads();   // the previous chunk is no longer read
            for (int i = threadIdx.x; i < n_tokens * cn * 8; i += blockDim.x) {
                const int tg = i >> 3, wd = i & 7;
                const int t = tg / cn, g = tg % cn;
                ((uint32_t*)sq[t * CH + g])[wd] = ((const uint32_t*)xq[(size_t)t * groups + c0 + g].qs)[wd];
            }
            for (int i = threadIdx.x; i < n_tokens * cn; i += blockDim.x) {
                const int t = i / cn, g = i % cn;
                sd[t * CH + g] = __low2float(xq[(size_t)t * groups + c0 + g].ds);
            }
            __syncthreads();
            if (row0 >= n_rows) continue;
            for (int g = lane; g < cn; g += 32) {
                q8codes c[IQ_ROWS];
#pragma unroll
                for (int r = 0; r < IQ_ROWS; ++r) D::run(wr[r], c0 + g, c[r], grid);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < n_tokens) {
                        const uint4 lo = sq[t * CH + g][0], hi = sq[t * CH + g][1];
                        const int av[8] = {(int)lo.x, (int)lo.y, (int)lo.z, (int)lo.w,
                                           (int)hi.x, (int)hi.y, (int)hi.z, (int)hi.w};
                        const float da = sd[t * CH + g];
#pragma unroll
                        for (int r = 0; r < IQ_ROWS; ++r) {
                            int d0 = 0, d1 = 0;
#pragma unroll
                            for (int i = 0; i < 4; ++i) d0 = __dp4a(c[r].v[i], av[i], d0);
#pragma unroll
                            for (int i = 4; i < 8; ++i) d1 = __dp4a(c[r].v[i], av[i], d1);
                            acc[t][r] += da * (c[r].w0 * (float)d0 + c[r].w1 * (float)d1);
                        }
                    }
                }
            }
        }
        if (row0 >= n_rows) continue;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tokens) break;
#pragma unroll
            for (int r = 0; r < IQ_ROWS; ++r) {
                const float s = warp_reduce_sum(acc[t][r]);
                if (lane == 0 && row0 + r < n_rows) y[(size_t)t * n_rows + row0 + r] = s;
            }
        }
    }
}

// AIRUN_NO_IQ_KERNEL=1 keeps the grid IQ types on matvec_q8_wide_kernel /
// matvec_q8_dot_multi_kernel.
static bool iq_kernel_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_IQ_KERNEL");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

// AIRUN_NO_IQ_STAGE=1 reads a verify's activations from global memory.
static bool iq_stage_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_IQ_STAGE");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

// Persistent blocks: as many as fit the GPU at once (the kernel's occupancy,
// or AIRUN_IQ_BLOCKS_PER_SM), never more than the rows need. A block beyond
// what is resident would wait out a whole other block's rows.
template <auto KERNEL>
static int iq_blocks(int n_rows, int rows_per_warp) {
    static int sms = 0, forced = -1, occ = 0;   // per kernel instantiation
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 1;
        const char* v = getenv("AIRUN_IQ_BLOCKS_PER_SM");
        forced = v && v[0] ? atoi(v) : 0;
    }
    int per_sm = forced;
    if (per_sm <= 0) {
        if (occ == 0) {
            int b = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, KERNEL, 32 * IQ_WARPS, 0) != cudaSuccess || b <= 0) b = 2;
            occ = b;
        }
        per_sm = occ;
    }
    const int need = (n_rows + IQ_WARPS * rows_per_warp - 1) / (IQ_WARPS * rows_per_warp);
    return min(need, sms * per_sm);
}

// 2..NT tokens for the types without an mmq_decode (IQ, Q2_0): each token
// takes q8dot against the same group, whose bytes the first one brought into
// L1, so DRAM sees the weights once per launch. The f32 kernel these batches
// used before decoded every weight through the grid tables per token and ran
// a 27B IQ2_M's MTP verify ~25x slower than one decode step.
template <int TYPE, int R, int NT>
__global__ __launch_bounds__(WIDE_THREADS) void matvec_q8_dot_multi_kernel(
    const uint8_t* __restrict__ w,
    const block_q8a* __restrict__ xq,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    const int row0 = blockIdx.x * R;
    const int groups = K / 32;
    float acc[NT][R];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.0f;

    for (int g = threadIdx.x; g < groups; g += WIDE_THREADS) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* wr = w + (size_t)min(row0 + r, n_rows - 1) * row_bytes;
            if constexpr (q8decode<TYPE>::ok) {
                q8codes c;
                q8decode<TYPE>::run(wr, g, c);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < n_tokens) acc[t][r] += c.dot(xq[(size_t)t * groups + g]);
                }
            } else {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < n_tokens) acc[t][r] += q8dot<TYPE>::dot(wr, g, xq + (size_t)t * groups);
                }
            }
        }
    }

    __shared__ float red[NT][R][WIDE_THREADS / 32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float s = warp_reduce_sum(acc[t][r]);
            if (lane == 0) red[t][r][warp] = s;
        }
    __syncthreads();
    for (int i = threadIdx.x; i < NT * R; i += WIDE_THREADS) {
        const int t = i / R, r = i % R;
        if (t < n_tokens && row0 + r < n_rows) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < WIDE_THREADS / 32; ++k) s += red[t][r][k];
            y[(size_t)t * n_rows + row0 + r] = s;
        }
    }
}

// matvec_q8_wide_kernel for 2..NT tokens (the speculative verify): each group
// is decoded once (mmq_decode) and spent against every token's activation.
template <int TYPE, int R, int NT>
__global__ __launch_bounds__(WIDE_THREADS) void matvec_q8_wide_multi_kernel(
    const uint8_t* __restrict__ w,
    const block_q8a* __restrict__ xq,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    using D = mmq_decode<TYPE>;
    const int row0 = blockIdx.x * R;
    const int groups = K / 32;
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;

    for (int g = threadIdx.x; g < groups; g += WIDE_THREADS) {
        typename D::Raw raw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) D::load(w + (size_t)min(row0 + r, n_rows - 1) * row_bytes, g, raw[r]);
        uint32_t q[R][8];
        float s0[R], s1[R], m[R];
#pragma unroll
        for (int r = 0; r < R; ++r) D::decode(raw[r], g, q[r], s0[r], s1[r], m[r]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tokens) continue;
            const block_q8a* a = xq + (size_t)t * groups + g;
            int aw[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) aw[i] = ((const int*)a->qs)[i];
            const float2 ds = __half22float2(a->ds);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if constexpr (D::SPLIT) {
                    int d0 = 0, d1 = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) d0 = __dp4a((int)q[r][i], aw[i], d0);
#pragma unroll
                    for (int i = 4; i < 8; ++i) d1 = __dp4a((int)q[r][i], aw[i], d1);
                    acc[r][t] += (s0[r] * (float)d0 + s1[r] * (float)d1) * ds.x;
                } else {
                    int d = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) d = __dp4a((int)q[r][i], aw[i], d);
                    float v = s0[r] * ds.x * (float)d;
                    if constexpr (D::HAS_MIN) v -= m[r] * ds.y;
                    acc[r][t] += v;
                }
            }
        }
    }

    __shared__ float red[R][NT][WIDE_THREADS / 32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float s = warp_reduce_sum(acc[r][t]);
            if (lane == 0) red[r][t][warp] = s;
        }
    __syncthreads();
    if (threadIdx.x < R * NT) {
        const int r = threadIdx.x / NT, t = threadIdx.x % NT;
        if (row0 + r < n_rows && t < n_tokens) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < WIDE_THREADS / 32; ++i) s += red[r][t][i];
            y[(size_t)t * n_rows + row0 + r] = s;
        }
    }
}

// Q6_K decode and speculative verify (1..NT tokens) on the integer path.
//
// The per-group kernels above read a Q6_K group as ~21 loads for 26 bytes: its
// low nibbles, its share of the high bits (which four groups share, so every
// group re-read them), two scale bytes and d, all off word alignment. The 27B
// Q6_K decoded at ~70% of what its bytes allow. Here a thread takes half a
// superblock -- four groups whose ql (64 bytes), qh (32) and scales (8) are
// each one contiguous run -- of R rows: 30 aligned word loads per 105 bytes,
// every byte read once, and the four activation blocks as nine 16-byte loads
// spent on all R rows. Codes and per-group products are vdot_q6_K's; the sums
// are taken in another order, so it is held to the selftest bound.
//
// Needs K % 256 == 0 (always, for Q6_K), xq 16-byte aligned, and a matrix that
// starts and ends on a 4-byte boundary so the aligned words stay inside it;
// dispatch checks.
//
// TPR lanes take a row pair's halves: the next power of 2 of the row's
// halves, up to the whole block. With one pair a block, a row of 256 values
// (2 halves, Qwen4's hyper-connection up projections) left 62 of 64 lanes
// idle and ran at ~80 GB/s. Each lane still sums the halves it did before and
// the lanes past the row's halves hold zeros, so the sums are bit-identical
// to one pair a block.
//
// One launch takes up to Q6K_MATS matrices of the same width against the same
// activations (Q6kMats, airun_matvec_q6k_group): the blocks of each follow the
// previous one's. A Qwen4 layer ran ~13 Q6_K launches a step, the small ones
// (hc inject 8192x4, ssm_beta, the shared expert, k/v) mostly fixed cost.
#define Q6K_WIDE_THREADS 64
#define Q6K_MATS 4
struct Q6kMats {
    const uint8_t* w[Q6K_MATS];
    float* y[Q6K_MATS];
    int rows[Q6K_MATS];
    int first[Q6K_MATS];   // each matrix's first block
    int count;
};

template <int R, int NT, int TPR>
__global__ __launch_bounds__(Q6K_WIDE_THREADS) void matvec_q6k_wide_kernel(
    const Q6kMats mats,
    const block_q8a* __restrict__ xq,
    const int K,
    const int n_tokens,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    static_assert(TPR >= 2 && TPR <= Q6K_WIDE_THREADS && (TPR & (TPR - 1)) == 0, "TPR: a power of 2 up to the block");
    // Which matrix this block reads: constant indices, so no local copy.
    const uint8_t* w = mats.w[0];
    float* y = mats.y[0];
    int n_rows = mats.rows[0], first = 0;
#pragma unroll
    for (int i = 1; i < Q6K_MATS; ++i) {
        if (i < mats.count && (int)blockIdx.x >= mats.first[i]) {
            w = mats.w[i];
            y = mats.y[i];
            n_rows = mats.rows[i];
            first = mats.first[i];
        }
    }
    constexpr int G = Q6K_WIDE_THREADS / TPR;
    const int sub = threadIdx.x % TPR;
    const int row0 = (((int)blockIdx.x - first) * G + threadIdx.x / TPR) * R;
    const int halves = K / 128;
    const int groups = K / 32;
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;

    for (int hb = sub; hb < halves; hb += TPR) {
        // Every row's words are requested before any is used (see q8_0_load).
        uint32_t rl[R][17], rh[R][9], rt[R][3], sh[R];
        float d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* b = w + (size_t)min(row0 + r, n_rows - 1) * row_bytes + (size_t)(hb >> 1) * 210;
            const uintptr_t a = (uintptr_t)b + (hb & 1) * 64;          // this half's ql
            const uintptr_t ah = (uintptr_t)b + 128 + (hb & 1) * 32;   // its qh
            const uintptr_t at = (uintptr_t)b + 192 + (hb & 1) * 8;    // its scales
            // All three are a multiple of 4 from the block's start: one phase.
            sh[r] = 8u * (uint32_t)(a & 3);
            const uint32_t* pl = (const uint32_t*)(a & ~(uintptr_t)3);
            const uint32_t* ph = (const uint32_t*)(ah & ~(uintptr_t)3);
            const uint32_t* pt = (const uint32_t*)(at & ~(uintptr_t)3);
#pragma unroll
            for (int i = 0; i < 17; ++i) rl[r][i] = pl[i];
#pragma unroll
            for (int i = 0; i < 9; ++i) rh[r][i] = ph[i];
#pragma unroll
            for (int i = 0; i < 3; ++i) rt[r][i] = pt[i];
            d[r] = __half2float(__ushort_as_half(*(const uint16_t*)(b + 208)));
        }

        // Codes of the four groups and their two int8 scales each.
        uint32_t q[R][4][8];
        int sc[R][4][2];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t s_lo = __funnelshift_r(rt[r][0], rt[r][1], sh[r]);
            const uint32_t s_hi = __funnelshift_r(rt[r][1], rt[r][2], sh[r]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t s = j < 2 ? s_lo : s_hi;
                sc[r][j][0] = (int)(int8_t)(s >> (16 * (j & 1)));
                sc[r][j][1] = (int)(int8_t)(s >> (16 * (j & 1) + 8));
                const int loshift = j >= 2 ? 4 : 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int li = (j & 1) * 8 + i;
                    const uint32_t wl = __funnelshift_r(rl[r][li], rl[r][li + 1], sh[r]);
                    const uint32_t wh = __funnelshift_r(rh[r][i], rh[r][i + 1], sh[r]);
                    const uint32_t lo = (wl >> loshift) & 0x0F0F0F0Fu;
                    const uint32_t hi = ((wh >> (2 * j)) & 0x03030303u) << 4;
                    q[r][j][i] = __vsub4(lo | hi, 0x20202020u);
                }
            }
        }

#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tokens) continue;
            // Four 36-byte activation blocks: 144 bytes, 16-byte aligned.
            const uint4* xp = (const uint4*)(xq + (size_t)t * groups + (size_t)hb * 4);
            int xw[36];
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const uint4 v = xp[i];
                xw[4 * i + 0] = (int)v.x;
                xw[4 * i + 1] = (int)v.y;
                xw[4 * i + 2] = (int)v.z;
                xw[4 * i + 3] = (int)v.w;
            }
            float part[R];
#pragma unroll
            for (int r = 0; r < R; ++r) part[r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float dx = __half2float(__ushort_as_half((unsigned short)(xw[j * 9 + 8] & 0xFFFF)));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int d0 = 0, d1 = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) d0 = __dp4a((int)q[r][j][i], xw[j * 9 + i], d0);
#pragma unroll
                    for (int i = 4; i < 8; ++i) d1 = __dp4a((int)q[r][j][i], xw[j * 9 + i], d1);
                    // |scale * dot| <= 128 * 16 * 32 * 127 each: the sum of the
                    // two stays below 2^24, so one exact int-to-float.
                    part[r] = fmaf(dx, (float)(sc[r][j][0] * d0 + sc[r][j][1] * d1), part[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][t] = fmaf(d[r], part[r], acc[r][t]);
        }
    }

    if constexpr (TPR == Q6K_WIDE_THREADS) {
        __shared__ float red[R][NT][Q6K_WIDE_THREADS / 32];
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float s = warp_reduce_sum(acc[r][t]);
                if (lane == 0) red[r][t][warp] = s;
            }
        __syncthreads();
        if (threadIdx.x < R * NT) {
            const int r = threadIdx.x / NT, t = threadIdx.x % NT;
            if (row0 + r < n_rows && t < n_tokens) {
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < Q6K_WIDE_THREADS / 32; ++i) s += red[r][t][i];
                y[(size_t)t * n_rows + row0 + r] = s;
            }
        }
    } else {
        // The same butterfly as warp_reduce_sum, whose steps past TPR only
        // added the idle lanes' zeros.
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int off = TPR / 2; off > 0; off >>= 1)
                    acc[r][t] += __shfl_xor_sync(0xffffffff, acc[r][t], off);
        if (sub == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (row0 + r < n_rows && t < n_tokens) y[(size_t)t * n_rows + row0 + r] = acc[r][t];
        }
    }
}

// A few tokens (speculative verify, 2..8): each weight group is loaded and
// decoded to its integer codes once -- mmq_decode, the same codes and scales
// the tensor-core kernel uses -- and spent against every token's activation.
// The tiled kernel below re-decoded the group per token, and for NVFP4, whose
// decode is all byte permutes, a 4-token verify cost twice a decode step.
template <int TYPE, int NT>
__global__ __launch_bounds__(32 * ROWS_PER_BLOCK) void matvec_q8_multi_kernel(
    const uint8_t* __restrict__ w,
    const block_q8a* __restrict__ xq,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    using D = mmq_decode<TYPE>;
    const int row0 = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.y) * ROWS_PER_WARP;
    if (row0 >= n_rows) return;
    const int n_row = min(ROWS_PER_WARP, n_rows - row0);
    const int groups = K / 32;

    float acc[ROWS_PER_WARP][NT];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;

    for (int g = threadIdx.x; g < groups; g += 32) {
        // All rows' bytes requested before any is decoded (see q8_0_load),
        // then every row decoded before the tokens: each token's activation
        // is loaded once and spent against all rows.
        typename D::Raw raw[ROWS_PER_WARP];
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            D::load(w + (size_t)(row0 + min(r, n_row - 1)) * row_bytes, g, raw[r]);
        }
        uint32_t q[ROWS_PER_WARP][8];
        float s0[ROWS_PER_WARP], s1[ROWS_PER_WARP], m[ROWS_PER_WARP];
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) D::decode(raw[r], g, q[r], s0[r], s1[r], m[r]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tokens) continue;
            const block_q8a* a = xq + (size_t)t * groups + g;
            // 36-byte blocks: 4-byte alignment only.
            int aw[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) aw[i] = ((const int*)a->qs)[i];
            const float2 ds = __half22float2(a->ds);
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if constexpr (D::SPLIT) {
                    int d0 = 0, d1 = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) d0 = __dp4a((int)q[r][i], aw[i], d0);
#pragma unroll
                    for (int i = 4; i < 8; ++i) d1 = __dp4a((int)q[r][i], aw[i], d1);
                    acc[r][t] += (s0[r] * (float)d0 + s1[r] * (float)d1) * ds.x;
                } else {
                    int d = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) d = __dp4a((int)q[r][i], aw[i], d);
                    float v = s0[r] * ds.x * (float)d;
                    if constexpr (D::HAS_MIN) v -= m[r] * ds.y;
                    acc[r][t] += v;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        if (r >= n_row) break;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tokens) break;
            const float s = warp_reduce_sum(acc[r][t]);
            if (threadIdx.x == 0) y[(size_t)t * n_rows + row0 + r] = s;
        }
    }
}

// One group of matvec_q8_multi_kernel's inner loop: an activation block's
// codes and scales (q8a_words), then decoded codes q and scales against them,
// into acc.
__device__ __forceinline__ void q8a_words(const block_q8a* a, int aw[8], float2& ds) {
    // 36-byte blocks: 4-byte alignment only.
#pragma unroll
    for (int i = 0; i < 8; ++i) aw[i] = ((const int*)a->qs)[i];
    ds = __half22float2(a->ds);
}
template <int TYPE>
__device__ __forceinline__ void q8_group_dot(const uint32_t q[8], float s0, float s1, float m,
                                             const int aw[8], const float2 ds, float& acc) {
    using D = mmq_decode<TYPE>;
    if constexpr (D::SPLIT) {
        int d0 = 0, d1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) d0 = __dp4a((int)q[i], aw[i], d0);
#pragma unroll
        for (int i = 4; i < 8; ++i) d1 = __dp4a((int)q[i], aw[i], d1);
        acc += (s0 * (float)d0 + s1 * (float)d1) * ds.x;
    } else {
        int d = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) d = __dp4a((int)q[i], aw[i], d);
        float v = s0 * ds.x * (float)d;
        if constexpr (D::HAS_MIN) v -= m * ds.y;
        acc += v;
    }
}

// matvec_q8_multi_kernel for a matrix too narrow to fill the GPU at 16 rows a
// block, against 2..8 tokens: a block per row, THREADS threads over its groups
// (matvec_tallk_kernel's layout, on the integer path). Qwen4-35B-A3B's
// hyper-connection mixes read their 8192 columns into 256 rows and 4 stream
// weights twice a layer: on a 5060 Ti the 4-row matrix took 10 us on the
// single block the warp kernel gave it, the 256-row one 12 us on 16 blocks,
// for 2.2 MB. The block reduction sums in another order than the warp kernel,
// so this path is held to the selftest bound, not bit equality.
template <int TYPE, int NT, int THREADS>
__global__ __launch_bounds__(THREADS) void matvec_q8_narrow_kernel(
    const uint8_t* __restrict__ w,
    const block_q8a* __restrict__ xq,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    using D = mmq_decode<TYPE>;
    const int row = blockIdx.x;
    const int groups = K / 32;
    const uint8_t* wr = w + (size_t)row * row_bytes;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int g = threadIdx.x; g < groups; g += THREADS) {
        typename D::Raw raw;
        D::load(wr, g, raw);
        uint32_t q[8];
        float s0, s1, m;
        D::decode(raw, g, q, s0, s1, m);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tokens) continue;
            int aw[8];
            float2 ds;
            q8a_words(xq + (size_t)t * groups + g, aw, ds);
            q8_group_dot<TYPE>(q, s0, s1, m, aw, ds, acc[t]);
        }
    }
    __shared__ float red[NT][THREADS / 32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0) red[t][warp] = s;
    }
    __syncthreads();
    if (threadIdx.x < NT && threadIdx.x < n_tokens) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < THREADS / 32; ++i) s += red[threadIdx.x][i];
        y[(size_t)threadIdx.x * n_rows + row] = s;
    }
}

// matvec_q8_multi_kernel for a matrix of few columns (K <= 512: Qwen4-35B-
// A3B's rank-256 hyper-connection up projection, a shared expert's 512-wide
// down) against 2..8 tokens. A lane per group left most of each warp idle --
// 8 of 32 lanes at K = 256, 9 us for 2.2 MB on a 5060 Ti. Here the warp's lanes
// form teams of L (the groups, rounded up to a power of two), a row per team
// at a time. A team's reduction is the tail of warp_reduce_sum's tree, the
// lanes it drops held zeros: the sums are the warp kernel's to the bit.
template <int TYPE, int NT, int L>
__global__ __launch_bounds__(32 * ROWS_PER_BLOCK) void matvec_q8_short_kernel(
    const uint8_t* __restrict__ w,
    const block_q8a* __restrict__ xq,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    using D = mmq_decode<TYPE>;
    constexpr int TEAMS = 32 / L;
    const int g = threadIdx.x % L, team = threadIdx.x / L;
    const int groups = K / 32;
    // The warp's rows: ROWS_PER_WARP rounds of TEAMS consecutive rows, so
    // each round reads one contiguous run.
    const int row0 = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.y) * ROWS_PER_WARP * TEAMS;
    if (row0 >= n_rows) return;

    float acc[ROWS_PER_WARP][NT];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    if (g < groups) {
        typename D::Raw raw[ROWS_PER_WARP];
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            D::load(w + (size_t)min(row0 + r * TEAMS + team, n_rows - 1) * row_bytes, g, raw[r]);
        }
        uint32_t q[ROWS_PER_WARP][8];
        float s0[ROWS_PER_WARP], s1[ROWS_PER_WARP], m[ROWS_PER_WARP];
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) D::decode(raw[r], g, q[r], s0[r], s1[r], m[r]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tokens) continue;
            int aw[8];
            float2 ds;
            q8a_words(xq + (size_t)t * groups + g, aw, ds);
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) q8_group_dot<TYPE>(q[r], s0[r], s1[r], m[r], aw, ds, acc[r][t]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row = row0 + r * TEAMS + team;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float s = acc[r][t];
#pragma unroll
            for (int off = L / 2; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (g == 0 && row < n_rows && t < n_tokens) y[(size_t)t * n_rows + row] = s;
        }
    }
}

// Prefill: token x row tile as in matvec_tiled_kernel. The integer dot both
// shrinks the activation reads 4x and replaces 32 FMAs with 8 dp4a per group,
// which is what an instruction-bound kernel wants.
// No min-blocks occupancy hint here: it was tried (6 resident blocks, capping
// registers at 85) against the profiled 33% theoretical occupancy, and the
// spills it forced cost more than the extra warps bought -- prefill dropped
// about 9% on both test models. The tile size is the occupancy lever instead.
template <int TYPE, int TOKENS, int ROWS>
__global__ __launch_bounds__(32 * ROWS_PER_BLOCK) void matvec_q8_tiled_kernel(
    const uint8_t* __restrict__ w,
    const block_q8a* __restrict__ xq,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const int n_tokens,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    const int row0 = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.y) * ROWS;
    if (row0 >= n_rows) return;

    const int tok0 = blockIdx.y * TOKENS;
    const int n_tok = min(TOKENS, n_tokens - tok0);
    const int n_row = min(ROWS, n_rows - row0);
    const int groups = K / 32;

    float acc[TOKENS][ROWS];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[t][r] = 0.0f;

    for (int g = threadIdx.x; g < groups; g += 32) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            if (t >= n_tok) break;
            const block_q8a* at = xq + (size_t)(tok0 + t) * groups;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (r >= n_row) break;
                acc[t][r] += q8dot<TYPE>::dot(
                    w + (size_t)(row0 + r) * row_bytes, g, at);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        if (t >= n_tok) break;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (r >= n_row) break;
            const float s = warp_reduce_sum(acc[t][r]);
            if (threadIdx.x == 0) {
                y[(size_t)(tok0 + t) * n_rows + row0 + r] = s;
            }
        }
    }
}

// Expands a packed tensor to f32. Used by the converter and by the numerical
// self-test that checks the GPU decoders against the CPU reference.
template <int TYPE>
__global__ void dequantize_kernel(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    const int64_t n_groups) {
    AIRUN_PDL_WAIT();

    const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;

    float vals[32];
    decode_group<TYPE>(src, (int)g, vals);

    float* out = dst + g * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) out[i] = vals[i];
}

// Dispatch: one case per supported type id, each instantiating the template so
// the decoder inlines with no runtime branch in the inner loop. `LAUNCH` is
// defined at each call site and consumed by `AIRUN_CASE`.
#define AIRUN_CASE(TYPE) case TYPE: LAUNCH(TYPE); break;

#define AIRUN_FOR_EACH_TYPE(X)   \
    X(AIRUN_TYPE_F32)            \
    X(AIRUN_TYPE_F16)            \
    X(AIRUN_TYPE_BF16)           \
    X(AIRUN_TYPE_Q4_0)           \
    X(AIRUN_TYPE_Q4_1)           \
    X(AIRUN_TYPE_Q5_0)           \
    X(AIRUN_TYPE_Q5_1)           \
    X(AIRUN_TYPE_Q8_0)           \
    X(AIRUN_TYPE_Q2_K)           \
    X(AIRUN_TYPE_Q3_K)           \
    X(AIRUN_TYPE_Q4_K)           \
    X(AIRUN_TYPE_Q5_K)           \
    X(AIRUN_TYPE_Q6_K)           \
    X(AIRUN_TYPE_IQ4_NL)         \
    X(AIRUN_TYPE_IQ4_XS)         \
    X(AIRUN_TYPE_IQ2_S)          \
    X(AIRUN_TYPE_IQ3_XXS)        \
    X(AIRUN_TYPE_IQ3_S)          \
    X(AIRUN_TYPE_Q2_0)           \
    X(AIRUN_TYPE_MXFP4)         \
    X(AIRUN_TYPE_NVFP4)

// BF16 / F16 weights against 1..8 tokens: each lane loads 16 bytes (8 weights)
// of a row per step, so a warp reads 512 contiguous bytes, and every weight
// serves all M tokens. The group-at-a-time decode kernel had each lane fetch a
// 64-byte group -- strided across the warp -- and re-read W once per token in
// the tiled path: the 248k x 5120 BF16 output head of a Qwen3.8-27B took 6 ms
// for one token (420 GB/s on an RTX 5070 Ti) and 13 ms for four.
#define HALF_MV_R 4
// sig_logit (or null): every output of token m times sigmoid(sig_logit[m]),
// sigmoid_scale_rows_kernel's arithmetic -- the shared expert's gate on its
// down projection.
template <int TYPE, int M>
__global__ __launch_bounds__(128) void matvec_half_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const size_t row_bytes,
    const float* __restrict__ sig_logit = nullptr) {
    AIRUN_PDL_WAIT();

    constexpr int R = HALF_MV_R;
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * R;
    if (row0 >= n_rows) return;
    const int n_row = min(R, n_rows - row0);

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    for (int k0 = threadIdx.x * 8; k0 < K; k0 += 256) {
        // Every row's bytes requested before any arithmetic (see matvec_rows).
        uint4 q[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            q[r] = *(const uint4*)(w + (size_t)(row0 + min(r, n_row - 1)) * row_bytes + (size_t)k0 * 2);
        }
        float xv[M][8];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4* xp = (const float4*)(x + (size_t)m * K + k0);
            const float4 a = xp[0], b = xp[1];
            xv[m][0] = a.x; xv[m][1] = a.y; xv[m][2] = a.z; xv[m][3] = a.w;
            xv[m][4] = b.x; xv[m][5] = b.y; xv[m][6] = b.z; xv[m][7] = b.w;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t u[4] = { q[r].x, q[r].y, q[r].z, q[r].w };
            float wv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (TYPE == AIRUN_TYPE_BF16) {
                    wv[2 * j + 0] = bf16_to_f32((uint16_t)(u[j] & 0xFFFF));
                    wv[2 * j + 1] = bf16_to_f32((uint16_t)(u[j] >> 16));
                } else {
                    wv[2 * j + 0] = __half2float(__ushort_as_half((unsigned short)(u[j] & 0xFFFF)));
                    wv[2 * j + 1] = __half2float(__ushort_as_half((unsigned short)(u[j] >> 16)));
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r][m] = fmaf(wv[i], xv[m][i], acc[r][m]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= n_row) break;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = warp_reduce_sum(acc[r][m]);
            if (sig_logit != nullptr) s *= 1.0f / (1.0f + __expf(-sig_logit[m]));
            if (threadIdx.x == 0) y[(size_t)m * n_rows + row0 + r] = s;
        }
    }
}

// Gate, up and the SwiGLU of a BF16/F16 feed-forward against 1..8 tokens in
// one launch, y = silu(Wg x) * (Wu x), with matvec_half_kernel's 16-byte
// loads. A block's warps split K over the same rows of both matrices and add
// up in shared memory, so a matrix of few rows still fills the GPU: Qwen4-
// 35B-A3B's 512-row shared expert ran as two 32-block matvec_half_kernel
// grids and a swiglu at 200-250 GB/s (8.4 + 8.5 + 0.7 us a layer on an RTX
// 5070 Ti, 10.8 + 8.9 + 0.7 on a 5060 Ti). wl (or null): an F32 row whose
// product with x the block after the rows writes into logit[m] -- the shared
// expert's gate logit, a one-block launch of its own otherwise.
#define HALF_GLU_R 2
#define HALF_GLU_W 4
template <int TYPE, int M>
__global__ __launch_bounds__(32 * HALF_GLU_W) void matvec_half_glu_kernel(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const size_t row_bytes,
    const float* __restrict__ wl,
    float* __restrict__ logit) {
    AIRUN_PDL_WAIT();

    constexpr int R = HALF_GLU_R, W = HALF_GLU_W;
    __shared__ float part[W][2][R][M];
    const int warp = threadIdx.y;
    if (wl != nullptr && blockIdx.x == gridDim.x - 1) {
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        for (int k0 = (warp * 32 + threadIdx.x) * 4; k0 < K; k0 += W * 128) {
            const float4 a = *(const float4*)(wl + k0);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 b = *(const float4*)(x + (size_t)m * K + k0);
                acc[m] = fmaf(a.x, b.x, acc[m]);
                acc[m] = fmaf(a.y, b.y, acc[m]);
                acc[m] = fmaf(a.z, b.z, acc[m]);
                acc[m] = fmaf(a.w, b.w, acc[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float t = warp_reduce_sum(acc[m]);
            if (threadIdx.x == 0) part[warp][0][0][m] = t;
        }
        __syncthreads();
        const int t = warp * 32 + threadIdx.x;
        if (t < M) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < W; ++w) sum += part[w][0][0][t];
            logit[t] = sum;
        }
        return;
    }
    const int row0 = blockIdx.x * R;
    const int n_row = min(R, n_rows - row0);

    float ag[R][M], au[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) ag[r][m] = au[r][m] = 0.0f;

    for (int k0 = (warp * 32 + threadIdx.x) * 8; k0 < K; k0 += W * 256) {
        // Both matrices' bytes requested before any arithmetic.
        uint4 q[2][R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t off = (size_t)(row0 + min(r, n_row - 1)) * row_bytes + (size_t)k0 * 2;
            q[0][r] = *(const uint4*)(wg + off);
            q[1][r] = *(const uint4*)(wu + off);
        }
        float wv[2][R][8];
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t u[4] = { q[s][r].x, q[s][r].y, q[s][r].z, q[s][r].w };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (TYPE == AIRUN_TYPE_BF16) {
                        wv[s][r][2 * j + 0] = bf16_to_f32((uint16_t)(u[j] & 0xFFFF));
                        wv[s][r][2 * j + 1] = bf16_to_f32((uint16_t)(u[j] >> 16));
                    } else {
                        wv[s][r][2 * j + 0] = __half2float(__ushort_as_half((unsigned short)(u[j] & 0xFFFF)));
                        wv[s][r][2 * j + 1] = __half2float(__ushort_as_half((unsigned short)(u[j] >> 16)));
                    }
                }
            }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4* xp = (const float4*)(x + (size_t)m * K + k0);
            const float4 a = xp[0], b = xp[1];
            const float xv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ag[r][m] = fmaf(wv[0][r][i], xv[i], ag[r][m]);
                    au[r][m] = fmaf(wv[1][r][i], xv[i], au[r][m]);
                }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float g = warp_reduce_sum(ag[r][m]);
            const float u = warp_reduce_sum(au[r][m]);
            if (threadIdx.x == 0) {
                part[warp][0][r][m] = g;
                part[warp][1][r][m] = u;
            }
        }
    __syncthreads();
    const int t = warp * 32 + threadIdx.x;
    if (t < R * M) {
        const int r = t / M, m = t % M;
        if (r < n_row) {
            float g = 0.0f, u = 0.0f;
#pragma unroll
            for (int w = 0; w < W; ++w) {
                g += part[w][0][r][m];
                u += part[w][1][r][m];
            }
            // The SwiGLU of swiglu_kernel.
            y[(size_t)m * n_rows + row0 + r] = (g / (1.0f + __expf(-g))) * u;
        }
    }
}

// matvec_tallk_kernel for BF16/F16 with matvec_half_kernel's loads: a block
// per row and token, each lane 8 weights (16 bytes) a step, so a warp reads
// 512 contiguous bytes and a lane holds 8 floats instead of a 32-value group.
// Qwen4 Flash-Next's hyper-connection down projections (320 rows of 10240
// BF16, two a layer) ran at ~190 GB/s of an RTX 3060's ~360 on the group
// kernel, which also fit fewer blocks per SM.
template <int TYPE>
__global__ __launch_bounds__(128) void matvec_half_tallk_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    const int row = blockIdx.x;
    if (row >= n_rows) return;
    x += (size_t)blockIdx.y * K;
    y += (size_t)blockIdx.y * n_rows;
    const uint8_t* wr = w + (size_t)row * row_bytes;

    float acc = 0.0f;
    for (int k0 = threadIdx.x * 8; k0 < K; k0 += 128 * 8) {
        const uint4 q = *(const uint4*)(wr + (size_t)k0 * 2);
        const float4 a = *(const float4*)(x + k0);
        const float4 b = *(const float4*)(x + k0 + 4);
        const float xv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        const uint32_t u[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float lo, hi;
            if constexpr (TYPE == AIRUN_TYPE_BF16) {
                lo = bf16_to_f32((uint16_t)(u[j] & 0xFFFF));
                hi = bf16_to_f32((uint16_t)(u[j] >> 16));
            } else {
                lo = __half2float(__ushort_as_half((unsigned short)(u[j] & 0xFFFF)));
                hi = __half2float(__ushort_as_half((unsigned short)(u[j] >> 16)));
            }
            acc = fmaf(lo, xv[2 * j], acc);
            acc = fmaf(hi, xv[2 * j + 1], acc);
        }
    }

    __shared__ float red[4];
    acc = block_reduce_sum(acc, red);
    if (threadIdx.x == 0) {
        y[row] = acc;
    }
}

// BF16/F16 rows too short for a warp each, against one token: eight lanes per
// row, each over a fixed K/8 slice of x it keeps in registers for every row
// its group takes. Qwen4 Flash-Next's hyper-connection up projections (10240
// rows of 320, two a layer) left 22 of 32 lanes idle on the group kernel
// (10 groups a row) and ran at ~234 GB/s of an RTX 3060's ~360.
#define SHORTK_MAX 512
#define SHORTK_ROWS 4    // rows each 8-lane group takes
template <int TYPE>
__global__ __launch_bounds__(128) void matvec_half_shortk_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int K,
    const int n_rows,
    const size_t row_bytes) {
    AIRUN_PDL_WAIT();

    const int lane8 = threadIdx.x & 7;
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const int slice = K >> 3;                // elements a lane covers, a multiple of 8
    const int k0 = lane8 * slice;
    float xv[SHORTK_MAX / 8];
#pragma unroll
    for (int i = 0; i < SHORTK_MAX / 8; i += 4) {
        if (i < slice) {
            const float4 v = *(const float4*)(x + k0 + i);
            xv[i] = v.x; xv[i + 1] = v.y; xv[i + 2] = v.z; xv[i + 3] = v.w;
        }
    }
#pragma unroll
    for (int r = 0; r < SHORTK_ROWS; ++r) {
        const int row = group * SHORTK_ROWS + r;
        float acc = 0.0f;
        if (row < n_rows) {
            const uint8_t* wr = w + (size_t)row * row_bytes + (size_t)k0 * 2;
#pragma unroll
            for (int i = 0; i < SHORTK_MAX / 8; i += 8) {
                if (i < slice) {
                    const uint4 q = *(const uint4*)(wr + (size_t)i * 2);
                    const uint32_t u[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float lo, hi;
                        if constexpr (TYPE == AIRUN_TYPE_BF16) {
                            lo = bf16_to_f32((uint16_t)(u[j] & 0xFFFF));
                            hi = bf16_to_f32((uint16_t)(u[j] >> 16));
                        } else {
                            lo = __half2float(__ushort_as_half((unsigned short)(u[j] & 0xFFFF)));
                            hi = __half2float(__ushort_as_half((unsigned short)(u[j] >> 16)));
                        }
                        acc = fmaf(lo, xv[i + 2 * j], acc);
                        acc = fmaf(hi, xv[i + 2 * j + 1], acc);
                    }
                }
            }
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane8 == 0 && row < n_rows) y[row] = acc;
    }
}

// AIRUN_NO_TALLK_TOKENS=1 sends narrow matrices with 2+ tokens back to the
// tiled kernel.
static bool tallk_tokens_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_TALLK_TOKENS");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

// AIRUN_NO_HALF_MATVEC=1 keeps BF16/F16 decode on the group kernels.
static bool half_matvec_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_HALF_MATVEC");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

// AIRUN_NO_WMMA=1 keeps large batches on the register-tiled kernels, so the
// tensor-core path can be measured against them without a rebuild.
static bool airun_force_no_wmma() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_WMMA");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

// AIRUN_NO_Q8_WIDE=1 keeps NVFP4 decode on the warp-per-four-rows kernel.
static bool q8_wide_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_Q8_WIDE");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

// Whether matvec_q6k_wide_kernel can read this matrix (see its comment).
// AIRUN_NO_Q6K_WIDE=1 keeps Q6_K on the per-group kernels.
static bool q6k_wide_ok(const void* w, const void* xq, int k, int n_rows, uint64_t row_bytes) {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_Q6K_WIDE");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 0 && k % 256 == 0 && (uintptr_t)w % 4 == 0 && (uintptr_t)xq % 16 == 0 &&
           ((uint64_t)n_rows * row_bytes) % 4 == 0;
}

// matvec_q6k_wide_kernel over mats (1..8 tokens): each matrix's blocks after
// the previous one's. The caller checked every matrix with q6k_wide_ok.
static void launch_q6k_wide(Q6kMats& mats, const void* xq, int k, int n_tokens, uint64_t row_bytes,
                            cudaStream_t stream) {
    constexpr int R = 2;
    // Lanes per row pair: the next power of 2 of its halves (see the kernel).
    const int halves = k / 128;
    int tpr = 2;
    while (tpr < halves && tpr < Q6K_WIDE_THREADS) tpr *= 2;
    const int rows_per_block = Q6K_WIDE_THREADS / tpr * R;
    int blocks = 0;
    for (int i = 0; i < mats.count; ++i) {
        mats.first[i] = blocks;
        blocks += (mats.rows[i] + rows_per_block - 1) / rows_per_block;
    }
#define Q6K_LAUNCH(NT, TPR) matvec_q6k_wide_kernel<R, NT, TPR><<<blocks, Q6K_WIDE_THREADS, 0, stream>>>( \
        mats, (const block_q8a*)xq, k, n_tokens, (size_t)row_bytes)
#define Q6K_TPR(NT) switch (tpr) {                \
        case 2: Q6K_LAUNCH(NT, 2); break;          \
        case 4: Q6K_LAUNCH(NT, 4); break;          \
        case 8: Q6K_LAUNCH(NT, 8); break;          \
        case 16: Q6K_LAUNCH(NT, 16); break;        \
        case 32: Q6K_LAUNCH(NT, 32); break;        \
        default: Q6K_LAUNCH(NT, Q6K_WIDE_THREADS); \
    }
    if (n_tokens == 1) Q6K_TPR(1)
    else if (n_tokens == 2) Q6K_TPR(2)
    else if (n_tokens <= 4) Q6K_TPR(4)
    else Q6K_TPR(8)
#undef Q6K_TPR
#undef Q6K_LAUNCH
}

// AIRUN_NO_Q8_MULTI=1 sends 2..8-token batches back to the tiled kernel.
static bool q8_multi_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_Q8_MULTI");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

// AIRUN_NO_NARROW=1 keeps a 2..8-token pass over a narrow or few-column
// matrix on the row-parallel kernels (matvec_q8_multi_kernel,
// matvec_f32_rows_kernel; see matvec_q8_narrow_kernel, matvec_q8_short_kernel
// and matvec_f32_narrow_kernel).
static bool narrow_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_NARROW");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

// Smallest batch the integer tensor-core kernel takes. Up to 8 tokens the
// multi-token dp4a kernels read each weight once at memory bandwidth and win;
// from 9 the dp4a tile re-reads the matrix per 16 tokens and decodes each
// group per token, and a mostly empty 64-token MMQ tile still beats it. On the
// 27B's 17408 x 5120 FFN (matvec_bench, RTX 5070 Ti / 5060 Ti), 31 tokens:
// Q4_K 404 -> 111 us / 838 -> 232, Q6_K 906 -> 160 / 1836 -> 346, NVFP4
// 701 -> 146 / 1467 -> 338; 9 tokens ties or wins everywhere but NVFP4 on the
// 5070 Ti (129 -> 141). It was 32 until 2026-11-15. AIRUN_MMQ_MIN sets it
// (=32 also puts the selftest's 12- and 16-token cases back on the dp4a tile).
static int mmq_min_tokens() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_MMQ_MIN");
        cached = v && atoi(v) > 0 ? atoi(v) : 9;
    }
    return cached;
}
#define MMQ_MIN_TOKENS mmq_min_tokens()
// Batches from here always took MMQ; smaller ones only outside a graph capture
// (see airun_matvec_q8).
#define MMQ_ALWAYS_TOKENS 32

static bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
           capture != cudaStreamCaptureStatusNone;
}

// 1 when the current device runs matvec_mmq_kernel: m16n8k32 integer MMA is
// sm_80+. AIRUN_NO_MMQ=1 turns it off to measure it against the fp16 path.
extern "C" int32_t airun_mmq_supported() {
    static int disabled = -1;
    if (disabled < 0) {
        const char* v = getenv("AIRUN_NO_MMQ");
        disabled = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    if (disabled) return 0;
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    return major >= 8 ? 1 : 0;
}

// AIRUN_NO_MMQ_ASYNC=1 keeps every type on the synchronous MMQ kernel.
static bool mmq_async_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_MMQ_ASYNC");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

// Split-K: how many K slices to cut the grid into, from how well the plain grid
// fills the GPU. `per_sm` blocks fit an SM at once, so the grid runs in waves of
// SMs * per_sm; a 16-block grid on 28 SMs leaves 12 idle, and 40 blocks run as
// a full wave plus a 12-block one. Splitting multiplies the blocks; each extra
// split costs a partial write and a read in the reduction, priced here at 10%.
// AIRUN_NO_MMQ_SPLIT=1 turns it off.
// A 128-token Qwen3-4B prefill measured 46 ms of MMQ without this, llama.cpp's
// stream-k 30 ms.
// SMs of the current device; per device, as the two cards of a split differ.
static int mmq_sm_count() {
    static int sms[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    if (sms[dev] == 0) {
        int n = 0;
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        sms[dev] = n > 0 ? n : 1;
    }
    return sms[dev];
}

static int mmq_splits(int blocks, int per_sm, int chunks) {
    const int sms = mmq_sm_count();
    static int disabled = -1;
    if (disabled < 0) {
        const char* v = getenv("AIRUN_NO_MMQ_SPLIT");
        disabled = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    const double slots = (double)sms * per_sm;
    const double waves1 = blocks / slots;
    // Splitting every grid measured slower: a split halves each block's K
    // loop (more pipeline fill per MAC) and adds the reduction. Only grids
    // that fill the GPU badly are worth it.
    // 0.80: the 64-block k/v grids of a Qwen3-4B 512-token prefill (76%) do
    // split; at 0.75 they did not and ran 34% behind llama.cpp's stream-k.
    if (disabled || waves1 / std::ceil(waves1) >= 0.80) return 1;
    int best = 1;
    double best_score = 0.0;
    for (int s = 1; s <= 4 && chunks / s >= 2; ++s) {
        const double waves = blocks * s / slots;
        const double eff = waves / std::ceil(waves) - 0.10 * (s - 1);
        if (eff > best_score + 1e-9) { best_score = eff; best = s; }
    }
    return best;
}

// Per-device scratch for the split partials, grown on demand. Not during a
// graph capture, which an allocation would end: one split instead.
static float* mmq_scratch(size_t floats, cudaStream_t stream) {
    static float* buf[16] = {};
    static size_t cap[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return nullptr;
    if (cap[dev] < floats) {
        if (stream_is_capturing(stream)) return nullptr;
        if (buf[dev]) cudaFree(buf[dev]);
        buf[dev] = nullptr;
        cap[dev] = 0;
        // A failed allocation falls back to one split; clear its error, or the
        // next launch check reports it.
        if (cudaMalloc(&buf[dev], floats * sizeof(float)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        cap[dev] = floats;
    }
    return buf[dev];
}

// AIRUN_NO_MMQ_STREAMK=1 leaves the asynchronous kernel on whole-tile grids
// (with split-K where they fill the GPU badly).
static bool mmq_streamk_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_MMQ_STREAMK");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

// Set on the capturing thread while it records a graph that is launched once,
// right after, and never replayed (a prompt chunk, queue_forward_graphed):
// stream-K may go into it, since its launches still run in the order their
// epochs were drawn. A replayed graph would reuse a stale epoch.
static thread_local bool capture_once = false;

extern "C" void airun_capture_once(int32_t on) {
    capture_once = on != 0;
}

// Plans a stream-K launch of `kernel` over `tiles` tiles (see MmqStreamK):
// whole waves as whole tiles, the leftover tiles shared by one wave of blocks.
// False when the tiles already make whole waves, or the launch cannot use it:
// a stream being captured into a graph that is replayed would freeze the flag
// epoch into it (capture_once), and a capture cannot allocate the slots.
//
// Not below MMQ_ALWAYS_TOKENS (32) either: those batches (one token tile, so
// a tile is cut across several blocks that wait on each other) took the GPU
// off the bus. A 27B Q6_K split over a 5060 Ti and a 5070 Ti (driver 621.01)
// lost the 5070 Ti ("GPU is lost", a reboot to recover) once every few
// processes, each a 16-token prompt and some 2048-token ones; with MMQ from
// 32 tokens, or without stream-K, 12 processes in a row ran clean each, and
// the build before MMQ came down to 9 tokens likewise. Those batches split K
// instead (mmq_splits), as below 32 tokens before stream-K came in.
static bool mmq_streamk_plan(const void* kernel, size_t smem, int tiles, int tok_tiles, int n_tokens,
                             size_t slot_floats, cudaStream_t stream, MmqStreamK& sk) {
    if (mmq_streamk_disabled() || n_tokens < MMQ_ALWAYS_TOKENS) return false;
    const bool capturing = stream_is_capturing(stream);
    if (capturing && !capture_once) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    int per_sm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, 256, smem) != cudaSuccess ||
        per_sm < 1) {
        return false;
    }
    // At most one resident wave of stream-K blocks: a head spins until the
    // tails after it have run, so they must be able to be on the GPU at once.
    const int wave = mmq_sm_count() * per_sm;
    const int rest = tiles % wave;
    if (rest == 0) return false;

    static float* slots[16] = {};
    static size_t slots_cap[16] = {};
    static unsigned* flags[16] = {};
    static int flags_cap[16] = {};
    static unsigned epoch[16] = {};
    const size_t need = (size_t)wave * slot_floats;
    // A capture cannot allocate: the slots and flags come from an earlier,
    // uncaptured batch of the same shape, or the capture takes whole tiles.
    if (capturing && (slots_cap[dev] < need || flags_cap[dev] < wave)) return false;
    if (slots_cap[dev] < need) {
        if (slots[dev]) cudaFree(slots[dev]);
        slots[dev] = nullptr;
        slots_cap[dev] = 0;
        // As mmq_scratch: whole tiles instead, without the allocation's error.
        if (cudaMalloc(&slots[dev], need * sizeof(float)) != cudaSuccess) { cudaGetLastError(); return false; }
        slots_cap[dev] = need;
    }
    if (flags_cap[dev] < wave) {
        if (flags[dev]) cudaFree(flags[dev]);
        flags[dev] = nullptr;
        flags_cap[dev] = 0;
        if (cudaMalloc(&flags[dev], wave * sizeof(unsigned)) != cudaSuccess) { cudaGetLastError(); return false; }
        // Synchronous, so no launch sees the buffer before it is zeroed.
        if (cudaMemset(flags[dev], 0, wave * sizeof(unsigned)) != cudaSuccess) return false;
        flags_cap[dev] = wave;
    }
    if (++epoch[dev] == 0) epoch[dev] = 1;   // 0 is what a fresh flag holds
    sk.tiles = tiles;
    sk.dp = tiles - rest;
    sk.sk = wave;
    sk.tok_tiles = tok_tiles;
    sk.epoch = epoch[dev];
    sk.slots = slots[dev];
    sk.flags = flags[dev];
    return true;
}

// Whether the cp.async kernel can read this matrix: whole chunks, and 16-byte
// copies that stay inside it. Types whose rows are 16-byte multiples copy from
// row-relative offsets; the ROW_SKEW ones (Q6_K) align each row's copies
// themselves, which only needs the matrix to start and end on a boundary.
template <int TYPE>
static bool mmq_async_fits(const void* w, const void* xq, int k, int n_rows, uint64_t row_bytes) {
    using A = mmq_async<TYPE>;
    const bool rows = A::ROW_SKEW ? ((uint64_t)n_rows * row_bytes) % 16 == 0 : row_bytes % 16 == 0;
    return rows && (uintptr_t)w % 16 == 0 && (uintptr_t)xq % 16 == 0 &&
           (k / 32) % A::GROUP_MULTIPLE == 0;
}

// The cp.async kernel needs whole, aligned chunks; anything else (a K that is
// not a multiple of 128 or 256) takes the synchronous one.
template <int TYPE, int TC>
static void launch_mmq_tc(const void* w, const void* xq, void* y, int k, int n_rows,
                          int n_tokens, uint64_t row_bytes, cudaStream_t stream) {
    bool async = false;
    if constexpr (mmq_async<TYPE>::OK) {
        async = mmq_async_fits<TYPE>(w, xq, k, n_rows, row_bytes) && !mmq_async_disabled();
    }
    const int tok_tiles = (n_tokens + TC - 1) / TC;
    const int tiles = tok_tiles * ((n_rows + MMQ_TR - 1) / MMQ_TR);
    const int chunks = (k / 32 + MMQ_KG - 1) / MMQ_KG;
    if constexpr (mmq_async<TYPE>::OK) {
        if (async) {
            constexpr size_t smem = mmq_async_smem<TYPE, TC>();
            const void* kernel = (const void*)matvec_mmq_async_kernel<TYPE, TC>;
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            MmqStreamK sk = {};
            if (mmq_streamk_plan(kernel, smem, tiles, tok_tiles, n_tokens, (size_t)MMQ_TR * TC, stream, sk)) {
                matvec_mmq_async_kernel<TYPE, TC><<<sk.dp + sk.sk, 256, smem, stream>>>(
                    (const uint8_t*)w, nullptr, (const block_q8a*)xq, (float*)y, nullptr, k,
                    n_rows, n_tokens, (size_t)row_bytes, sk);
                return;
            }
        }
    }
    int splits = mmq_splits(tiles, async ? 1 : 2, chunks);
    float* partial = nullptr;
    if (splits > 1) {
        partial = mmq_scratch((size_t)splits * n_rows * n_tokens, stream);
        if (!partial) splits = 1;
    }
    const dim3 grid(tok_tiles, (n_rows + MMQ_TR - 1) / MMQ_TR, splits);
    if constexpr (mmq_async<TYPE>::OK) {
        if (async) {
            constexpr size_t smem = mmq_async_smem<TYPE, TC>();
            matvec_mmq_async_kernel<TYPE, TC><<<grid, 256, smem, stream>>>(
                (const uint8_t*)w, nullptr, (const block_q8a*)xq, (float*)y, partial, k, n_rows,
                n_tokens, (size_t)row_bytes, MmqStreamK{});
        }
    }
    if (!async) {
        constexpr int smem = mmq_sync_smem<TYPE, TC>();
        cudaFuncSetAttribute(matvec_mmq_kernel<TYPE, TC>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        matvec_mmq_kernel<TYPE, TC><<<grid, 256, smem, stream>>>(
            (const uint8_t*)w, (const block_q8a*)xq, (float*)y, partial, k, n_rows, n_tokens,
            (size_t)row_bytes);
    }
    if (splits > 1) {
        const int64_t n = (int64_t)n_rows * n_tokens;
        mmq_reduce_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>((float*)y, partial, n,
                                                                             splits);
    }
}
// 128-token tiles from 128 tokens up: a wider tile does twice the MMAs per
// staged weight and per barrier; below that it is mostly padding. AIRUN_MMQ_TC=64 or =128 forces one.
static int mmq_forced_tc() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_MMQ_TC");
        cached = v ? atoi(v) : 0;
    }
    return cached;
}
template <int TYPE>
static void launch_mmq(const void* w, const void* xq, void* y, int k, int n_rows,
                       int n_tokens, uint64_t row_bytes, cudaStream_t stream) {
    // 99 KiB is the per-block opt-in on sm_86/89/120. Two buffers of Q5_K's
    // 176-byte superblocks made the 128-token asynchronous tile 106 KiB, and
    // Q6_K's 224-byte copies 118: those two keep one weight buffer and copy a
    // superblock once for its two chunks (mmq_async's BLOCK2), 84 and 90 KiB.
    // A 96-token tile was measured too (Q5_K, 2048 tokens: 51.6 T MAC/s at 64,
    // 59.4 at 96) and loses to 128 wherever 128 fits.
    // The synchronous kernel wants two blocks an SM (100 KiB on sm_86): IQ2_S's
    // 8 KiB codebook pushes its 128-token tile past that, so it keeps 64.
    constexpr bool wide_fits = mmq_async<TYPE>::OK ? mmq_async_smem<TYPE, 128>() <= 99 * 1024
                                                   : 2 * mmq_sync_smem<TYPE, 128>() <= 98 * 1024;
    const int forced = mmq_forced_tc();
    // Measured on Qwen3-4B (best of 3): at 128 tokens the wide tile wins 13%
    // even as a single token tile (split-K fills the grid), ties at 192 and
    // loses 25% at 64.
    const bool wide = forced ? forced == 128 : n_tokens >= 128;
    if (wide_fits && wide) {
        launch_mmq_tc<TYPE, 128>(w, xq, y, k, n_rows, n_tokens, row_bytes, stream);
    } else {
        launch_mmq_tc<TYPE, 64>(w, xq, y, k, n_rows, n_tokens, row_bytes, stream);
    }
}
#ifndef AIRUN_ERR_BAD_TYPE
#define AIRUN_ERR_BAD_TYPE 1   // cudaErrorInvalidValue
#endif

// Gate and up projections plus SwiGLU in one launch (see matvec_mmq_async_kernel):
// y = silu(w_gate x) * (w_up x). Only where the asynchronous MMQ kernel runs;
// airun_mmq_glu_supported says whether this call qualifies, and the caller
// keeps the separate path otherwise.
template <int TYPE, int TC>
static void launch_mmq_glu_tc(const void* wg, const void* wu, const void* xq, void* y, int k,
                              int n_rows, int n_tokens, uint64_t row_bytes, cudaStream_t stream) {
    const int tok_tiles = (n_tokens + TC - 1) / TC;
    const int row_tiles = (n_rows + MMQ_TR / 2 - 1) / (MMQ_TR / 2);
    constexpr size_t smem = mmq_async_smem<TYPE, TC>();
    const void* kernel = (const void*)matvec_mmq_async_kernel<TYPE, TC, true>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    // SwiGLU is not linear, so gate/up cannot split K into partial outputs; the
    // stream-K slots carry the raw gate and up sums, and the epilogue runs once
    // the head block has all of them.
    MmqStreamK sk = {};
    const bool streamk = mmq_streamk_plan(kernel, smem, tok_tiles * row_tiles, tok_tiles, n_tokens,
                                          (size_t)MMQ_TR * TC, stream, sk);
    const dim3 grid = streamk ? dim3(sk.dp + sk.sk) : dim3(tok_tiles, row_tiles);
    matvec_mmq_async_kernel<TYPE, TC, true><<<grid, 256, smem, stream>>>(
        (const uint8_t*)wg, (const uint8_t*)wu, (const block_q8a*)xq, (float*)y, nullptr, k,
        n_rows, n_tokens, (size_t)row_bytes, sk);
}

template <int TYPE>
static bool mmq_glu_ok(const void* wg, const void* wu, const void* xq, int k, int n_rows,
                       uint64_t row_bytes, int n_tokens) {
    if constexpr (!mmq_async<TYPE>::OK) {
        return false;
    } else {
        return n_tokens >= MMQ_MIN_TOKENS && airun_mmq_supported() && !mmq_async_disabled() &&
               mmq_async_fits<TYPE>(wg, xq, k, n_rows, row_bytes) &&
               mmq_async_fits<TYPE>(wu, xq, k, n_rows, row_bytes);
    }
}

// AIRUN_NO_MMQ_GLU=1 keeps gate, up and SwiGLU as three launches.
static bool mmq_glu_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_MMQ_GLU");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

extern "C" int32_t airun_matvec_q8_decode_only(int32_t type_id);
extern "C" int32_t airun_matvec_q8_iq_mmq(int32_t type_id);

extern "C" int32_t airun_mmq_glu_supported(int32_t type_id, const void* wg, const void* wu,
                                           const void* xq, int32_t k, int32_t n_rows,
                                           uint64_t row_bytes, int32_t n_tokens) {
    if (mmq_glu_disabled() || k % 32 != 0) return 0;
    // The IQ types keep their own kernels up to AIRUN_Q8_DECODE_ONLY_MAX tokens.
    if (airun_matvec_q8_decode_only(type_id) &&
        (n_tokens <= AIRUN_Q8_DECODE_ONLY_MAX || !airun_matvec_q8_iq_mmq(type_id))) return 0;
    switch (type_id) {
#define GLU_CASE(TYPE) case TYPE: return mmq_glu_ok<TYPE>(wg, wu, xq, k, n_rows, row_bytes, n_tokens) ? 1 : 0;
        AIRUN_FOR_EACH_Q8_TYPE(GLU_CASE)
        AIRUN_FOR_EACH_IQ_MMQ_TYPE(GLU_CASE)
#undef GLU_CASE
        default: return 0;
    }
}

extern "C" airun_status airun_matvec_q8_glu(
    int32_t type_id, const void* wg, const void* wu, const void* xq, void* y,
    int32_t k, int32_t n_rows, int32_t n_tokens, uint64_t row_bytes, cudaStream_t stream) {
    if (!airun_mmq_glu_supported(type_id, wg, wu, xq, k, n_rows, row_bytes, n_tokens)) return AIRUN_ERR_BAD_TYPE;
    const int forced = mmq_forced_tc();
    const bool wide = forced ? forced == 128 : n_tokens >= 128;
    switch (type_id) {
#define GLU_LAUNCH(TYPE)                                                                         \
    case TYPE: {                                                                                 \
        constexpr bool fits = mmq_async<TYPE>::OK && mmq_async_smem<TYPE, 128>() <= 99 * 1024;  \
        if (fits && wide) launch_mmq_glu_tc<TYPE, 128>(wg, wu, xq, y, k, n_rows, n_tokens, row_bytes, stream); \
        else launch_mmq_glu_tc<TYPE, 64>(wg, wu, xq, y, k, n_rows, n_tokens, row_bytes, stream); \
        break;                                                                                   \
    }
        GLU_LAUNCH(AIRUN_TYPE_Q8_0)
        GLU_LAUNCH(AIRUN_TYPE_Q4_K)
        GLU_LAUNCH(AIRUN_TYPE_Q5_K)
        GLU_LAUNCH(AIRUN_TYPE_Q6_K)
        GLU_LAUNCH(AIRUN_TYPE_NVFP4)
        GLU_LAUNCH(AIRUN_TYPE_IQ2_S)
        GLU_LAUNCH(AIRUN_TYPE_IQ3_XXS)
#undef GLU_LAUNCH
        default: return AIRUN_ERR_BAD_TYPE;
    }
    AIRUN_CHECK_LAUNCH();
}
// --- grouped MoE on the integer kernels ---------------------------------------
// A MoE layer's experts as two grouped launches of matvec_mmq_async_kernel (see
// MmqGroups): gate and up with the SwiGLU into h, then down into ypair, each
// expert's weights read once for all its pairs. The fp16 grouped kernels in
// moe.cu decoded every weight to float and read a 32-row tile's activations from
// L2 again for each tile: on the 35B-A3B (Q5_K_M) their gate/up launch was 405,
// 972 and 1580 us per layer at 16, 128 and 512 prompt tokens.

// AIRUN_NO_MOE_MMQ=1 keeps the fp16 grouped kernels.
static bool moe_mmq_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_MOE_MMQ");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

// Every expert of the tensor at `base`, `stride` bytes apart, is readable by
// the asynchronous kernel.
template <int TYPE>
static bool moe_mmq_fits(const void* base, uint64_t stride, int k, int n_rows, uint64_t row_bytes) {
    if constexpr (!mmq_async<TYPE>::OK) {
        return false;
    } else {
        return base && stride % 16 == 0 && mmq_async_fits<TYPE>(base, base, k, n_rows, row_bytes);
    }
}

template <int TYPE>
static bool moe_mmq_type_fits(int32_t type_id, const void* base, uint64_t stride, int k, int n_rows,
                              uint64_t row_bytes) {
    return type_id == TYPE && moe_mmq_fits<TYPE>(base, stride, k, n_rows, row_bytes);
}

// The types the grouped launches are built for. NVFP4 stacks bring their
// scales (MmqGroups::gse, sg, su): Qwen4-35B-A3B's ModelOpt experts went
// through the fp16 grouped kernels, ~7 of a 5060 Ti's ~23 ms a layer per
// 2048-token chunk.
#define AIRUN_FOR_EACH_MOE_MMQ_TYPE(X) \
    X(AIRUN_TYPE_Q8_0)                 \
    X(AIRUN_TYPE_Q4_K)                 \
    X(AIRUN_TYPE_Q5_K)                 \
    X(AIRUN_TYPE_Q6_K)                 \
    X(AIRUN_TYPE_NVFP4)

static bool moe_mmq_ok(int32_t type_id, const void* base, uint64_t stride, int k, int n_rows, uint64_t row_bytes) {
    switch (type_id) {
#define MOE_FIT(TYPE) case TYPE: return moe_mmq_type_fits<TYPE>(type_id, base, stride, k, n_rows, row_bytes);
        AIRUN_FOR_EACH_MOE_MMQ_TYPE(MOE_FIT)
#undef MOE_FIT
        default: return false;
    }
}

template <int TYPE, int TC>
static void launch_moe_mmq_glu(const void* gate_w, const void* up_w, const void* xq, void* h,
                               const MmqGroups& g, int k, int ff, uint64_t row_bytes, int n_experts,
                               cudaStream_t stream) {
    constexpr size_t smem = mmq_async_smem<TYPE, TC>();
    cudaFuncSetAttribute(matvec_mmq_async_kernel<TYPE, TC, true, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    const dim3 grid((ff + MMQ_TR / 2 - 1) / (MMQ_TR / 2), n_experts);
    matvec_mmq_async_kernel<TYPE, TC, true, true><<<grid, 256, smem, stream>>>(
        (const uint8_t*)gate_w, (const uint8_t*)up_w, (const block_q8a*)xq, (float*)h, nullptr, k, ff, 0,
        (size_t)row_bytes, MmqStreamK{}, g);
}

template <int TYPE, int TC>
static void launch_moe_mmq_down(const void* down_w, const void* hq, void* ypair, const MmqGroups& g, int ff,
                                int n_embd, uint64_t row_bytes, int n_experts, cudaStream_t stream) {
    constexpr size_t smem = mmq_async_smem<TYPE, TC>();
    cudaFuncSetAttribute(matvec_mmq_async_kernel<TYPE, TC, false, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    const dim3 grid((n_embd + MMQ_TR - 1) / MMQ_TR, n_experts);
    matvec_mmq_async_kernel<TYPE, TC, false, true><<<grid, 256, smem, stream>>>(
        (const uint8_t*)down_w, nullptr, (const block_q8a*)hq, (float*)ypair, nullptr, ff, n_embd, 0,
        (size_t)row_bytes, MmqStreamK{}, g);
}

extern "C" int32_t airun_moe_mmq_supported(int32_t gate_type, int32_t down_type, const void* gate_w,
                                           const void* up_w, const void* down_w, uint64_t gate_stride,
                                           uint64_t down_stride, uint64_t gate_row_bytes, uint64_t down_row_bytes,
                                           int32_t k, int32_t ff) {
    if (moe_mmq_disabled() || !airun_mmq_supported() || k % 32 != 0 || ff % 32 != 0) return 0;
    return moe_mmq_ok(gate_type, gate_w, gate_stride, k, ff, gate_row_bytes) &&
           moe_mmq_ok(gate_type, up_w, gate_stride, k, ff, gate_row_bytes) &&
           moe_mmq_ok(down_type, down_w, down_stride, ff, k, down_row_bytes) ? 1 : 0;
}

// The routed experts of a batch, expert-major: x (n_tokens x k, f32) is
// quantized into xq, gate and up of each pair go through the SwiGLU into h
// (pairs x ff, f32, row = pair id), h is quantized into hq, and down writes
// ypair (pairs x k, row = pair id). `perm` and `offsets` are moe_sort's.
// `gate_escale` (f32 per expert, or null), `gate_scale` and `up_scale` are
// applied before the SwiGLU, as the fp16 grouped kernels do.
extern "C" airun_status airun_moe_mmq(
    int32_t gate_type, int32_t down_type, const void* gate_w, const void* up_w, const void* down_w,
    uint64_t gate_stride, uint64_t down_stride, uint64_t gate_row_bytes, uint64_t down_row_bytes,
    const void* x, void* xq, const void* perm, const void* offsets, void* h, void* hq, void* ypair,
    int32_t k, int32_t ff, int32_t n_tokens, int32_t top_k, int32_t n_experts, const void* gate_escale,
    float gate_scale, float up_scale, cudaStream_t stream) {
    if (n_tokens <= 0) return AIRUN_OK;
    if (!airun_moe_mmq_supported(gate_type, down_type, gate_w, up_w, down_w, gate_stride, down_stride,
                                 gate_row_bytes, down_row_bytes, k, ff)) {
        return AIRUN_ERR_BAD_TYPE;
    }
    const int64_t n_pairs = (int64_t)n_tokens * top_k;
    const int threads = 256;
    {
        const int64_t groups = (int64_t)n_tokens * k / 32;
        quantize_q8a_kernel<<<(unsigned)((groups * 32 + threads - 1) / threads), threads, 0, stream>>>(
            (const float*)x, (block_q8a*)xq, groups);
    }
    // 64-token tiles once an expert averages that many pairs; below, 32.
    const bool wide = n_pairs >= (int64_t)48 * n_experts;
    const MmqGroups gu{(const int32_t*)offsets, (const int32_t*)perm, top_k, (size_t)gate_stride,
                       (const float*)gate_escale, gate_scale, up_scale};
    switch (gate_type) {
#define MOE_GLU(TYPE) case TYPE:                                                                          \
        if (wide) launch_moe_mmq_glu<TYPE, 64>(gate_w, up_w, xq, h, gu, k, ff, gate_row_bytes, \
                                               n_experts, stream);                                         \
        else launch_moe_mmq_glu<TYPE, 32>(gate_w, up_w, xq, h, gu, k, ff, gate_row_bytes,      \
                                          n_experts, stream);                                              \
        break;
        AIRUN_FOR_EACH_MOE_MMQ_TYPE(MOE_GLU)
#undef MOE_GLU
        default: return AIRUN_ERR_BAD_TYPE;
    }
    {
        const int64_t groups = n_pairs * ff / 32;
        quantize_q8a_kernel<<<(unsigned)((groups * 32 + threads - 1) / threads), threads, 0, stream>>>(
            (const float*)h, (block_q8a*)hq, groups);
    }
    const MmqGroups dn{(const int32_t*)offsets, (const int32_t*)perm, 1, (size_t)down_stride};
    switch (down_type) {
#define MOE_DOWN(TYPE) case TYPE:                                                                       \
        if (wide) launch_moe_mmq_down<TYPE, 64>(down_w, hq, ypair, dn, ff, k, down_row_bytes, n_experts, \
                                                stream);                                                \
        else launch_moe_mmq_down<TYPE, 32>(down_w, hq, ypair, dn, ff, k, down_row_bytes, n_experts, stream); \
        break;
        AIRUN_FOR_EACH_MOE_MMQ_TYPE(MOE_DOWN)
#undef MOE_DOWN
        default: return AIRUN_ERR_BAD_TYPE;
    }
    AIRUN_CHECK_LAUNCH();
}

extern "C" {
// cudaErrorInvalidValue, returned for a type this build has no kernel for;
// defined above, where the gate/up entry point first needs it.

// AIRUN_NO_SPLIT_FEW=1 keeps 2..16 tokens of a type without a multi-token
// kernel on the tiled kernel (see airun_matvec).
static bool split_few_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("AIRUN_NO_SPLIT_FEW");
        cached = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

airun_status airun_matvec(
    int32_t type_id,
    const void* w,
    const void* x,
    void* y,
    int32_t k,
    int32_t n_rows,
    int32_t n_tokens,
    uint64_t row_bytes,
    cudaStream_t stream) {

    if (k % 32 != 0) return AIRUN_ERR_BAD_TYPE;
    if (n_rows <= 0 || n_tokens <= 0) return AIRUN_OK;

    const dim3 block(32, ROWS_PER_BLOCK);
    const int grid_rows = (n_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

    if (type_id == AIRUN_TYPE_F32 && n_tokens > 1 && n_tokens <= 8 && n_rows > FEW_ROWS && n_rows < 512
        && k % 128 == 0 && !few_rows_disabled() && !narrow_disabled()) {
        if (n_tokens <= 2) matvec_f32_narrow_kernel<2><<<n_rows, 128, 0, stream>>>((const float*)w, (const float*)x,
            (float*)y, k, n_rows, n_tokens);
        else if (n_tokens <= 4) matvec_f32_narrow_kernel<4><<<n_rows, 128, 0, stream>>>((const float*)w, (const float*)x,
            (float*)y, k, n_rows, n_tokens);
        else matvec_f32_narrow_kernel<8><<<n_rows, 128, 0, stream>>>((const float*)w, (const float*)x,
            (float*)y, k, n_rows, n_tokens);
        AIRUN_CHECK_LAUNCH();
    }
    if (type_id == AIRUN_TYPE_F32 && n_tokens > 1 && n_tokens <= 256 && n_rows > FEW_ROWS && n_rows < 512
        && k % 128 == 0 && !few_rows_disabled()) {
        const dim3 fgrid((n_rows + F32_ROWS_RB - 1) / F32_ROWS_RB, (n_tokens + F32_ROWS_TT - 1) / F32_ROWS_TT);
        matvec_f32_rows_kernel<<<fgrid, 32 * F32_ROWS_RB, 0, stream>>>((const float*)w, (const float*)x,
                                                                       (float*)y, k, n_rows, n_tokens);
    } else if (n_tokens > 1 && n_rows <= FEW_ROWS && !few_rows_disabled()
               && (n_tokens > TALLK_TOKENS || tallk_tokens_disabled())) {
        // From 17 tokens. Below, a block a warp of 4 tokens left the GPU idle:
        // Qwen4's hyper-connection inject (4 x 8192 BF16) took ~25 us a mix at
        // 4 to 8 tokens (two a layer, a batched or verify step); the tall-K
        // kernel below runs a block per row and token.
#define LAUNCH(TYPE)                                                                        \
        matvec_few_rows_kernel<TYPE><<<(n_tokens + 3) / 4, 128, 0, stream>>>(               \
            (const uint8_t*)w, (const float*)x, (float*)y, k, n_rows, n_tokens, (size_t)row_bytes);
        switch (type_id) {
            AIRUN_FOR_EACH_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
    } else if ((n_tokens == 1 || (n_tokens <= TALLK_TOKENS && !tallk_tokens_disabled())) && n_rows < 512) {
        // Narrow decode matrices: one block per row (see matvec_tallk_kernel),
        // and per token. With 4 tokens the tiled kernel below ran 3 blocks:
        // 55us for a 48-row delta-net gate, against 5us for one token.
        const dim3 tgrid(n_rows, n_tokens);
        const dim3 tblock(128);
        if ((type_id == AIRUN_TYPE_BF16 || type_id == AIRUN_TYPE_F16) && k % 8 == 0 && row_bytes % 16 == 0
            && ((uintptr_t)w & 15) == 0 && ((uintptr_t)x & 15) == 0 && !half_matvec_disabled()) {
            if (type_id == AIRUN_TYPE_BF16) {
                matvec_half_tallk_kernel<AIRUN_TYPE_BF16><<<tgrid, tblock, 0, stream>>>(
                    (const uint8_t*)w, (const float*)x, (float*)y, k, n_rows, (size_t)row_bytes);
            } else {
                matvec_half_tallk_kernel<AIRUN_TYPE_F16><<<tgrid, tblock, 0, stream>>>(
                    (const uint8_t*)w, (const float*)x, (float*)y, k, n_rows, (size_t)row_bytes);
            }
            AIRUN_CHECK_LAUNCH();
        }

#define LAUNCH(TYPE)                                                           matvec_tallk_kernel<TYPE><<<tgrid, tblock, 0, stream>>>(                       (const uint8_t*)w, (const float*)x, (float*)y,                             k, n_rows, (size_t)row_bytes);

        switch (type_id) {
            AIRUN_FOR_EACH_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
    } else if ((type_id == AIRUN_TYPE_BF16 || type_id == AIRUN_TYPE_F16) && n_tokens == 1 && k % 64 == 0
               && k <= SHORTK_MAX && k % 256 != 0 && row_bytes % 16 == 0 && ((uintptr_t)w & 15) == 0
               && ((uintptr_t)x & 15) == 0 && !half_matvec_disabled()) {
        const int blocks = (n_rows + 128 / 8 * SHORTK_ROWS - 1) / (128 / 8 * SHORTK_ROWS);
        if (type_id == AIRUN_TYPE_BF16) {
            matvec_half_shortk_kernel<AIRUN_TYPE_BF16><<<blocks, 128, 0, stream>>>(
                (const uint8_t*)w, (const float*)x, (float*)y, k, n_rows, (size_t)row_bytes);
        } else {
            matvec_half_shortk_kernel<AIRUN_TYPE_F16><<<blocks, 128, 0, stream>>>(
                (const uint8_t*)w, (const float*)x, (float*)y, k, n_rows, (size_t)row_bytes);
        }
    } else if ((type_id == AIRUN_TYPE_BF16 || type_id == AIRUN_TYPE_F16) && n_tokens <= 8
               && k % 256 == 0 && !half_matvec_disabled()) {
        const dim3 hblock(32, 4);
        const dim3 hgrid((n_rows + 4 * HALF_MV_R - 1) / (4 * HALF_MV_R));
#define HALF_LAUNCH(TYPE, M) matvec_half_kernel<TYPE, M><<<hgrid, hblock, 0, stream>>>( \
            (const uint8_t*)w, (const float*)x, (float*)y, k, n_rows, (size_t)row_bytes)
#define HALF_CASES(TYPE) switch (n_tokens) { \
            case 1: HALF_LAUNCH(TYPE, 1); break; case 2: HALF_LAUNCH(TYPE, 2); break; \
            case 3: HALF_LAUNCH(TYPE, 3); break; case 4: HALF_LAUNCH(TYPE, 4); break; \
            case 5: HALF_LAUNCH(TYPE, 5); break; case 6: HALF_LAUNCH(TYPE, 6); break; \
            case 7: HALF_LAUNCH(TYPE, 7); break; default: HALF_LAUNCH(TYPE, 8); break; }
        if (type_id == AIRUN_TYPE_BF16) { HALF_CASES(AIRUN_TYPE_BF16) } else { HALF_CASES(AIRUN_TYPE_F16) }
#undef HALF_CASES
#undef HALF_LAUNCH
    } else if (n_tokens == 1 && k <= 512 && type_id != AIRUN_TYPE_F32 && type_id != AIRUN_TYPE_F16
               && type_id != AIRUN_TYPE_BF16 && !narrow_disabled()) {
        // Few columns: the warp's lanes in teams of the row's groups.
        const int L = k / 32 <= 8 ? 8 : 16;
        const int rows_per_block = ROWS_PER_BLOCK * ROWS_PER_WARP * (32 / L);
        const dim3 sgrid((n_rows + rows_per_block - 1) / rows_per_block, 1);
#define LAUNCH(TYPE)                                                                                  \
        if (L == 8) matvec_short_kernel<TYPE, 8><<<sgrid, block, 0, stream>>>(                       \
            (const uint8_t*)w, (const float*)x, (float*)y, k, n_rows, (size_t)row_bytes);              \
        else matvec_short_kernel<TYPE, 16><<<sgrid, block, 0, stream>>>(                             \
            (const uint8_t*)w, (const float*)x, (float*)y, k, n_rows, (size_t)row_bytes);
        switch (type_id) {
            AIRUN_FOR_EACH_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
    } else if (n_tokens == 1) {
        // Each warp covers ROWS_PER_WARP rows in this path.
        const int warps = (n_rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
        const dim3 grid((warps + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, 1);

#define LAUNCH(TYPE)                                                       \
    matvec_kernel<TYPE><<<grid, block, 0, stream>>>(                       \
        (const uint8_t*)w, (const float*)x, (float*)y,                     \
        k, n_rows, (size_t)row_bytes);

        switch (type_id) {
            AIRUN_FOR_EACH_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
    } else if (n_tokens >= 64 && k % 64 == 0 && !airun_force_no_wmma()) {
        // Large batches go to the tensor cores. K is a multiple of 64 for
        // every projection in the supported models; anything else falls
        // through to the register-tiled kernel below. The tile is chosen by
        // what the device's shared memory allows.
        int dev = 0, cc_major = 8;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);

        int n_sm = 1;
        cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev);
        const long big_blocks = (long)((n_rows + WMMA_BIG_TR - 1) / WMMA_BIG_TR)
                              * ((n_tokens + WMMA_BIG_TC - 1) / WMMA_BIG_TC);
        if (cc_major >= 8 && big_blocks < 2L * n_sm) {
            const dim3 wblock(32 * WMMA_MID_TR / 16);
            const dim3 wgrid((n_rows + WMMA_MID_TR - 1) / WMMA_MID_TR,
                             (n_tokens + WMMA_MID_TC - 1) / WMMA_MID_TC);
            const size_t wsmem = (size_t)(WMMA_MID_TR + WMMA_MID_TC)
                               * (WMMA_MID_TK + WMMA_PAD) * sizeof(half);
#define LAUNCH(TYPE)                                                                          matvec_wmma_kernel<TYPE, WMMA_MID_TR, WMMA_MID_TC, WMMA_MID_TK>                       <<<wgrid, wblock, wsmem, stream>>>(                                               (const uint8_t*)w, (const float*)x, (float*)y,                                    k, n_rows, n_tokens, (size_t)row_bytes);
            switch (type_id) {
                AIRUN_FOR_EACH_TYPE(AIRUN_CASE)
                default: return AIRUN_ERR_BAD_TYPE;
            }
#undef LAUNCH
        } else if (cc_major >= 8) {
            const dim3 wblock(32 * WMMA_BIG_TR / 16);
            const dim3 wgrid((n_rows + WMMA_BIG_TR - 1) / WMMA_BIG_TR,
                             (n_tokens + WMMA_BIG_TC - 1) / WMMA_BIG_TC);
            const size_t wsmem = (size_t)(WMMA_BIG_TR + WMMA_BIG_TC)
                               * (WMMA_BIG_TK + WMMA_PAD) * sizeof(half);

#define LAUNCH(TYPE)                                                              cudaFuncSetAttribute(                                                             matvec_wmma_kernel<TYPE, WMMA_BIG_TR, WMMA_BIG_TC, WMMA_BIG_TK>,              cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wsmem);                 matvec_wmma_kernel<TYPE, WMMA_BIG_TR, WMMA_BIG_TC, WMMA_BIG_TK>                   <<<wgrid, wblock, wsmem, stream>>>(                                           (const uint8_t*)w, (const float*)x, (float*)y,                                k, n_rows, n_tokens, (size_t)row_bytes);

            switch (type_id) {
                AIRUN_FOR_EACH_TYPE(AIRUN_CASE)
                default: return AIRUN_ERR_BAD_TYPE;
            }
#undef LAUNCH
        } else {
            const dim3 wblock(32 * WMMA_SMALL_TR / 16);
            const dim3 wgrid((n_rows + WMMA_SMALL_TR - 1) / WMMA_SMALL_TR,
                             (n_tokens + WMMA_SMALL_TC - 1) / WMMA_SMALL_TC);
            const size_t wsmem = (size_t)(WMMA_SMALL_TR + WMMA_SMALL_TC)
                               * (WMMA_SMALL_TK + WMMA_PAD) * sizeof(half);

#define LAUNCH(TYPE)                                                              cudaFuncSetAttribute(                                                             matvec_wmma_kernel<TYPE, WMMA_SMALL_TR, WMMA_SMALL_TC,                                           WMMA_SMALL_TK>,                                            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wsmem);                 matvec_wmma_kernel<TYPE, WMMA_SMALL_TR, WMMA_SMALL_TC, WMMA_SMALL_TK>             <<<wgrid, wblock, wsmem, stream>>>(                                           (const uint8_t*)w, (const float*)x, (float*)y,                                k, n_rows, n_tokens, (size_t)row_bytes);

            switch (type_id) {
                AIRUN_FOR_EACH_TYPE(AIRUN_CASE)
                default: return AIRUN_ERR_BAD_TYPE;
            }
#undef LAUNCH
        }
    } else if (n_tokens <= 16 && !split_few_disabled()) {
        // A few tokens on a type with no multi-token kernel (IQ4_XS, as the
        // Qwen3.8 MTP head is): the one-token kernel once per token reads the
        // weights n times at full bandwidth, where the tiled kernel below is
        // compute-bound -- 1.67 ms for 16 tokens of a 5120 x 17408 IQ4_XS
        // matrix (5070 Ti), against ~30 us a token.
        for (int t = 0; t < n_tokens; ++t) {
            const airun_status s = airun_matvec(type_id, w, (const float*)x + (size_t)t * k,
                                                (float*)y + (size_t)t * n_rows, k, n_rows, 1, row_bytes, stream);
            if (s != AIRUN_OK) return s;
        }
        return AIRUN_OK;
    } else {
        // Each warp covers PREFILL_ROWS rows and TOKENS_PER_BLOCK tokens.
        const int warps = (n_rows + PREFILL_ROWS - 1) / PREFILL_ROWS;
        const dim3 grid((warps + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK,
                        (n_tokens + TOKENS_PER_BLOCK - 1) / TOKENS_PER_BLOCK);

#define LAUNCH(TYPE)                                                          \
    matvec_tiled_kernel<TYPE, TOKENS_PER_BLOCK, PREFILL_ROWS>                 \
        <<<grid, block, 0, stream>>>(                                         \
        (const uint8_t*)w, (const float*)x, (float*)y,                        \
        k, n_rows, n_tokens, (size_t)row_bytes);

        switch (type_id) {
            AIRUN_FOR_EACH_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
    }

    AIRUN_CHECK_LAUNCH();
}

// Decode (one token): y = silu(w_gate x) * (w_up x). Same type and shape.
airun_status airun_matvec_glu(
    int32_t type_id, const void* wg, const void* wu, const void* x, void* y,
    int32_t k, int32_t n_rows, uint64_t row_bytes, cudaStream_t stream) {

    if (k % 32 != 0) return AIRUN_ERR_BAD_TYPE;
    if (n_rows <= 0) return AIRUN_OK;
    // Rows per warp: 2 and 4 measured the same on Qwen3-4B (93% of DRAM peak
    // under ncu); 1 fell to 85%, the x loads no longer amortized.
    constexpr int R = ROWS_PER_WARP;
    const dim3 block(32, ROWS_PER_BLOCK);
    const int warps = (n_rows + R - 1) / R;
    const dim3 grid((warps + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);

#define LAUNCH(TYPE)                                                             \
    matvec_glu_kernel<TYPE, R><<<grid, block, 0, stream>>>(                      \
        (const uint8_t*)wg, (const uint8_t*)wu, (const float*)x, (float*)y,     \
        k, n_rows, (size_t)row_bytes);

    switch (type_id) {
        AIRUN_FOR_EACH_TYPE(AIRUN_CASE)
        default: return AIRUN_ERR_BAD_TYPE;
    }
#undef LAUNCH
    AIRUN_CHECK_LAUNCH();
}
// Gate, up and SwiGLU of BF16/F16 matrices against 1..8 tokens (see
// matvec_half_glu_kernel): K a multiple of 256, rows and pointers 16-byte
// aligned, as matvec_half_kernel's dispatch requires.
// wl and logit (or null): an F32 row of k and its product with every token,
// written into logit[n_tokens].
airun_status airun_matvec_half_glu(
    int32_t type_id, const void* wg, const void* wu, const void* x, void* y,
    int32_t k, int32_t n_rows, int32_t n_tokens, uint64_t row_bytes, const void* wl, void* logit,
    cudaStream_t stream) {

    if ((type_id != AIRUN_TYPE_BF16 && type_id != AIRUN_TYPE_F16) || n_tokens < 1 || n_tokens > 8
        || k % 256 != 0 || row_bytes % 16 != 0
        || (((uintptr_t)wg | (uintptr_t)wu | (uintptr_t)x | (uintptr_t)wl) & 15) != 0
        || (wl == nullptr) != (logit == nullptr))
        return AIRUN_ERR_BAD_TYPE;
    if (n_rows <= 0) return AIRUN_OK;
    const dim3 block(32, HALF_GLU_W);
    const dim3 grid((n_rows + HALF_GLU_R - 1) / HALF_GLU_R + (wl != nullptr ? 1 : 0));
#define GLU_LAUNCH(TYPE, M) matvec_half_glu_kernel<TYPE, M><<<grid, block, 0, stream>>>( \
        (const uint8_t*)wg, (const uint8_t*)wu, (const float*)x, (float*)y, k, n_rows, (size_t)row_bytes, \
        (const float*)wl, (float*)logit)
#define GLU_CASES(TYPE) switch (n_tokens) { \
        case 1: GLU_LAUNCH(TYPE, 1); break; case 2: GLU_LAUNCH(TYPE, 2); break; \
        case 3: GLU_LAUNCH(TYPE, 3); break; case 4: GLU_LAUNCH(TYPE, 4); break; \
        case 5: GLU_LAUNCH(TYPE, 5); break; case 6: GLU_LAUNCH(TYPE, 6); break; \
        case 7: GLU_LAUNCH(TYPE, 7); break; default: GLU_LAUNCH(TYPE, 8); break; }
    if (type_id == AIRUN_TYPE_BF16) { GLU_CASES(AIRUN_TYPE_BF16) } else { GLU_CASES(AIRUN_TYPE_F16) }
#undef GLU_CASES
#undef GLU_LAUNCH
    AIRUN_CHECK_LAUNCH();
}

// matvec_half_kernel for 1..8 tokens with every output of token m times
// sigmoid(logit[m]) (the shared expert's down and gate in one launch): BF16 or
// F16, K a multiple of 256.
airun_status airun_matvec_half_sigmoid(
    int32_t type_id, const void* w, const void* x, void* y, int32_t k, int32_t n_rows, int32_t n_tokens,
    uint64_t row_bytes, const void* logit, cudaStream_t stream) {

    if ((type_id != AIRUN_TYPE_BF16 && type_id != AIRUN_TYPE_F16) || n_tokens < 1 || n_tokens > 8
        || k % 256 != 0 || logit == nullptr)
        return AIRUN_ERR_BAD_TYPE;
    if (n_rows <= 0) return AIRUN_OK;
    const dim3 hblock(32, 4);
    const dim3 hgrid((n_rows + 4 * HALF_MV_R - 1) / (4 * HALF_MV_R));
#define SIG_LAUNCH(TYPE, M) matvec_half_kernel<TYPE, M><<<hgrid, hblock, 0, stream>>>( \
        (const uint8_t*)w, (const float*)x, (float*)y, k, n_rows, (size_t)row_bytes, (const float*)logit)
#define SIG_CASES(TYPE) switch (n_tokens) { \
        case 1: SIG_LAUNCH(TYPE, 1); break; case 2: SIG_LAUNCH(TYPE, 2); break; \
        case 3: SIG_LAUNCH(TYPE, 3); break; case 4: SIG_LAUNCH(TYPE, 4); break; \
        case 5: SIG_LAUNCH(TYPE, 5); break; case 6: SIG_LAUNCH(TYPE, 6); break; \
        case 7: SIG_LAUNCH(TYPE, 7); break; default: SIG_LAUNCH(TYPE, 8); break; }
    if (type_id == AIRUN_TYPE_BF16) { SIG_CASES(AIRUN_TYPE_BF16) } else { SIG_CASES(AIRUN_TYPE_F16) }
#undef SIG_CASES
#undef SIG_LAUNCH
    AIRUN_CHECK_LAUNCH();
}

// Decode (one token) against three matrices sharing K, type and row size.
airun_status airun_matvec3(
    int32_t type_id,
    const void* w0, const void* w1, const void* w2,
    const void* x,
    void* y0, void* y1, void* y2,
    int32_t k, int32_t n0, int32_t n1, int32_t n2,
    uint64_t row_bytes,
    cudaStream_t stream) {

    if (k % 32 != 0 || n0 % ROWS_PER_WARP != 0 || n1 % ROWS_PER_WARP != 0) return AIRUN_ERR_BAD_TYPE;
    const int rows = n0 + n1 + n2;
    if (rows <= 0) return AIRUN_OK;
    const dim3 block(32, ROWS_PER_BLOCK);
    const int warps = (rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
    const dim3 grid((warps + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);

#define LAUNCH(TYPE)                                                             \
    matvec3_kernel<TYPE><<<grid, block, 0, stream>>>(                            \
        (const uint8_t*)w0, (const uint8_t*)w1, (const uint8_t*)w2,             \
        (const float*)x, (float*)y0, (float*)y1, (float*)y2, k, n0, n1, n2,     \
        (size_t)row_bytes);

    switch (type_id) {
        AIRUN_FOR_EACH_TYPE(AIRUN_CASE)
        default: return AIRUN_ERR_BAD_TYPE;
    }
#undef LAUNCH
    AIRUN_CHECK_LAUNCH();
}
// 1 when airun_matvec_q8 has a kernel for this type. The host uses this to
// decide whether to quantize the activation at all.
int32_t airun_matvec_has_q8(int32_t type_id) {
    switch (type_id) {
#define Q8CASE(TYPE) case TYPE:
        AIRUN_FOR_EACH_Q8_TYPE(Q8CASE)
#undef Q8CASE
        return 1;
        default:
            return 0;
    }
}

// 1 when airun_matvec_q8 serves this type only up to
// AIRUN_Q8_DECODE_ONLY_MAX tokens.
int32_t airun_matvec_q8_decode_only(int32_t type_id) {
    switch (type_id) {
#define Q8CASE(TYPE) case TYPE:
        AIRUN_FOR_EACH_Q8_DECODE_ONLY_TYPE(Q8CASE)
#undef Q8CASE
        return 1;
        default:
            return 0;
    }
}

// 1 when airun_matvec_q8 also takes this decode-only type past
// AIRUN_Q8_DECODE_ONLY_MAX tokens, on MMQ (sm_80+, AIRUN_NO_IQ_MMQ unset).
int32_t airun_matvec_q8_iq_mmq(int32_t type_id) {
    static int disabled = -1;
    if (disabled < 0) {
        const char* v = getenv("AIRUN_NO_IQ_MMQ");
        disabled = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    if (disabled || !airun_mmq_supported()) return 0;
    switch (type_id) {
#define Q8CASE(TYPE) case TYPE:
        AIRUN_FOR_EACH_IQ_MMQ_TYPE(Q8CASE)
#undef Q8CASE
        return 1;
        default:
            return 0;
    }
}

airun_status airun_quantize_act(
    const void* x,
    void* out,
    int64_t n_elements,
    cudaStream_t stream) {

    if (n_elements % 32 != 0) return AIRUN_ERR_BAD_TYPE;
    const int64_t n_groups = n_elements / 32;
    if (n_groups == 0) return AIRUN_OK;

    const int threads = 256;
    const int64_t blocks = (n_groups * 32 + threads - 1) / threads;
    quantize_q8a_kernel<<<(unsigned)blocks, threads, 0, stream>>>(
        (const float*)x, (block_q8a*)out, n_groups);

    AIRUN_CHECK_LAUNCH();
}

// 1 when airun_matvec_q6k_group takes these count Q6_K matrices of width k
// against n_tokens tokens: 2..Q6K_MATS of them, 1..8 tokens, each readable by
// the wide kernel. Otherwise the caller runs them one by one.
// AIRUN_NO_Q6K_GROUP=1 always says no.
int32_t airun_matvec_q6k_group_takes(const void* const* w, const int32_t* n_rows, int32_t count,
                                     const void* xq, int32_t k, int32_t n_tokens, uint64_t row_bytes) {
    static int off = -1;
    if (off < 0) {
        const char* v = getenv("AIRUN_NO_Q6K_GROUP");
        off = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    if (off || count < 2 || count > Q6K_MATS || n_tokens < 1 || n_tokens > 8) return 0;
    for (int i = 0; i < count; ++i)
        if (n_rows[i] <= 0 || !q6k_wide_ok(w[i], xq, k, n_rows[i], row_bytes)) return 0;
    return 1;
}

// y[i] = w[i] . x for count Q6_K matrices of the same width and row size, x
// quantized once (block_q8a), in one launch. Check
// airun_matvec_q6k_group_takes first.
airun_status airun_matvec_q6k_group(const void* const* w, void* const* y, const int32_t* n_rows, int32_t count,
                                    const void* xq, int32_t k, int32_t n_tokens, uint64_t row_bytes,
                                    cudaStream_t stream) {
    if (!airun_matvec_q6k_group_takes(w, n_rows, count, xq, k, n_tokens, row_bytes)) return AIRUN_ERR_BAD_TYPE;
    Q6kMats mats = {};
    for (int i = 0; i < count; ++i) {
        mats.w[i] = (const uint8_t*)w[i];
        mats.y[i] = (float*)y[i];
        mats.rows[i] = n_rows[i];
    }
    mats.count = count;
    launch_q6k_wide(mats, xq, k, n_tokens, row_bytes, stream);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_matvec_q8(
    int32_t type_id,
    const void* w,
    const void* xq,
    void* y,
    int32_t k,
    int32_t n_rows,
    int32_t n_tokens,
    uint64_t row_bytes,
    cudaStream_t stream) {

    if (k % 32 != 0) return AIRUN_ERR_BAD_TYPE;
    if (n_rows <= 0 || n_tokens <= 0) return AIRUN_OK;

    const dim3 block(32, ROWS_PER_BLOCK);

    // IQ types and Q2_0, up to AIRUN_Q8_DECODE_ONLY_MAX tokens: decode, MTP
    // verify and short prompt chunks, in passes of up to 8 tokens. The f32
    // kernel decodes each weight through the grid tables and FMAs it, which
    // kept a 27B IQ2_M entirely in VRAM compute-bound at a fraction of its
    // bandwidth.
    if (airun_matvec_q8_decode_only(type_id) && n_tokens > AIRUN_Q8_DECODE_ONLY_MAX) {
        if (!airun_matvec_q8_iq_mmq(type_id)) return AIRUN_ERR_BAD_TYPE;
#define LAUNCH(TYPE) launch_mmq<TYPE>(w, xq, y, k, n_rows, n_tokens, row_bytes, stream);
        switch (type_id) {
            AIRUN_FOR_EACH_IQ_MMQ_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
        AIRUN_CHECK_LAUNCH();
    }
    if (airun_matvec_q8_decode_only(type_id)) {
        constexpr int R = 2;
        const int blocks = (n_rows + R - 1) / R;
        const int groups = k / 32;
        for (int t0 = 0; t0 < n_tokens; t0 += 8) {
            const int nt = min(8, n_tokens - t0);
            const block_q8a* xt = (const block_q8a*)xq + (size_t)t0 * groups;
            float* yt = (float*)y + (size_t)t0 * n_rows;
        if ((type_id == AIRUN_TYPE_IQ2_S || type_id == AIRUN_TYPE_IQ3_S || type_id == AIRUN_TYPE_IQ3_XXS)
            && !iq_kernel_disabled()) {
            const bool stage = !iq_stage_disabled();
            const bool chunk = groups > IQ_STAGE_GROUPS;
#define IQ_LAUNCH(TYPE, NT, ST) matvec_iq_kernel<TYPE, NT, ST><<<iq_blocks<matvec_iq_kernel<TYPE, NT, ST>>(n_rows, iq_rows<NT>::value), 32 * IQ_WARPS, 0, stream>>>( \
                (const uint8_t*)w, xt, yt, k, n_rows, nt, (size_t)row_bytes)
#define IQ_CHUNK(TYPE, NT) matvec_iq_chunk_kernel<TYPE, NT><<<iq_blocks<matvec_iq_chunk_kernel<TYPE, NT>>(n_rows, iq_rows<NT>::value), 32 * IQ_WARPS, 0, stream>>>( \
                (const uint8_t*)w, xt, yt, k, n_rows, nt, (size_t)row_bytes)
#define IQ_STAGED(TYPE, NT) do { if (!stage) IQ_LAUNCH(TYPE, NT, false); \
                else if (chunk) IQ_CHUNK(TYPE, NT); else IQ_LAUNCH(TYPE, NT, true); } while (0)
#define IQ_TYPE(TYPE) case TYPE:                                                          \
                if (nt == 1) IQ_LAUNCH(TYPE, 1, false);                                  \
                else if (nt == 2) IQ_STAGED(TYPE, 2);                                    \
                else if (nt <= 4) IQ_STAGED(TYPE, 4);                                    \
                else IQ_LAUNCH(TYPE, 8, false); break;
            switch (type_id) {
                IQ_TYPE(AIRUN_TYPE_IQ2_S)
                IQ_TYPE(AIRUN_TYPE_IQ3_S)
                IQ_TYPE(AIRUN_TYPE_IQ3_XXS)
                default: return AIRUN_ERR_BAD_TYPE;
            }
#undef IQ_TYPE
#undef IQ_STAGED
#undef IQ_CHUNK
#undef IQ_LAUNCH
            continue;
        }
#define LAUNCH(TYPE)                                                                                  \
            if (nt == 1) matvec_q8_wide_kernel<TYPE, R><<<blocks, WIDE_THREADS, 0, stream>>>(         \
                (const uint8_t*)w, xt, yt, k, n_rows, (size_t)row_bytes);                             \
            else if (nt == 2) matvec_q8_dot_multi_kernel<TYPE, R, 2><<<blocks, WIDE_THREADS, 0, stream>>>( \
                (const uint8_t*)w, xt, yt, k, n_rows, nt, (size_t)row_bytes);                         \
            else if (nt <= 4) matvec_q8_dot_multi_kernel<TYPE, R, 4><<<blocks, WIDE_THREADS, 0, stream>>>( \
                (const uint8_t*)w, xt, yt, k, n_rows, nt, (size_t)row_bytes);                         \
            else matvec_q8_dot_multi_kernel<TYPE, R, 8><<<blocks, WIDE_THREADS, 0, stream>>>(         \
                (const uint8_t*)w, xt, yt, k, n_rows, nt, (size_t)row_bytes);
            switch (type_id) {
                AIRUN_FOR_EACH_Q8_DECODE_ONLY_TYPE(AIRUN_CASE)
                default: return AIRUN_ERR_BAD_TYPE;
            }
#undef LAUNCH
        }
        AIRUN_CHECK_LAUNCH();
    }

    // A graph being captured keeps the few-token kernels below 32 tokens (a
    // batched verify of several conversations): a small MMQ grid wants split-K,
    // whose partial buffer is reallocated as later launches grow it, and a
    // graph would keep the old address.
    if (airun_mmq_supported() &&
        (n_tokens >= MMQ_ALWAYS_TOKENS || (n_tokens >= MMQ_MIN_TOKENS && !stream_is_capturing(stream)))) {
#define LAUNCH(TYPE) launch_mmq<TYPE>(w, xq, y, k, n_rows, n_tokens, row_bytes, stream);

        switch (type_id) {
            AIRUN_FOR_EACH_Q8_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
    } else if (n_tokens == 1 && type_id == AIRUN_TYPE_NVFP4 && !q8_wide_disabled()) {
        constexpr int R = 2;
        matvec_q8_wide_kernel<AIRUN_TYPE_NVFP4, R><<<(n_rows + R - 1) / R, WIDE_THREADS, 0, stream>>>(
            (const uint8_t*)w, (const block_q8a*)xq, (float*)y, k, n_rows, (size_t)row_bytes);
    } else if (n_tokens <= 8 && type_id == AIRUN_TYPE_Q6_K && q6k_wide_ok(w, xq, k, n_rows, row_bytes)) {
        Q6kMats mats = {};
        mats.w[0] = (const uint8_t*)w;
        mats.y[0] = (float*)y;
        mats.rows[0] = n_rows;
        mats.count = 1;
        launch_q6k_wide(mats, xq, k, n_tokens, row_bytes, stream);
    } else if (n_tokens == 1 && !getenv("AIRUN_Q8_DECODE_MULTI")) {
        const int warps = (n_rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
        const dim3 grid((warps + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, 1);

#define LAUNCH(TYPE)                                                       \
    matvec_q8_kernel<TYPE><<<grid, block, 0, stream>>>(                    \
        (const uint8_t*)w, (const block_q8a*)xq, (float*)y,                \
        k, n_rows, (size_t)row_bytes);

        switch (type_id) {
            AIRUN_FOR_EACH_Q8_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
    } else if (n_tokens == 1 && getenv("AIRUN_Q8_DECODE_MULTI")) {
        const int warps = (n_rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
        const dim3 grid((warps + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, 1);
#define LAUNCH(TYPE) matvec_q8_multi_kernel<TYPE, 1><<<grid, block, 0, stream>>>(                        (const uint8_t*)w, (const block_q8a*)xq, (float*)y, k, n_rows, n_tokens, (size_t)row_bytes);
        switch (type_id) {
            AIRUN_FOR_EACH_Q8_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
    } else if (n_tokens <= 16 && type_id == AIRUN_TYPE_NVFP4 && !q8_wide_disabled()) {
        // 9..16 tokens (a batched verify of several conversations) as two
        // passes of up to 8: on the 27B's 17408 x 5120 FFN (5070 Ti) 16
        // tokens took ~175 us so, 204 in one 16-token pass (the activations
        // every block re-reads outgrow the weights), 734 on the tiled kernel.
        // MMQ (147) is not graph-safe: stream-K numbers its launches.
        constexpr int R = 2;
        const int blocks = (n_rows + R - 1) / R;
        const int groups = k / 32;
        for (int t0 = 0; t0 < n_tokens; t0 += 8) {
            const int nt = min(8, n_tokens - t0);
            const block_q8a* xt = (const block_q8a*)xq + (size_t)t0 * groups;
            float* yt = (float*)y + (size_t)t0 * n_rows;
            // 5-6 tokens (--draft 4 or 5) get their own width: in the 8-wide
            // kernel the accumulators cost occupancy, 74 us where 4 tokens
            // took 68 (17408 x 5120, 5070 Ti).
            if (nt <= 4) {
                matvec_q8_wide_multi_kernel<AIRUN_TYPE_NVFP4, R, 4><<<blocks, WIDE_THREADS, 0, stream>>>(
                    (const uint8_t*)w, xt, yt, k, n_rows, nt, (size_t)row_bytes);
            } else if (nt <= 6) {
                matvec_q8_wide_multi_kernel<AIRUN_TYPE_NVFP4, R, 6><<<blocks, WIDE_THREADS, 0, stream>>>(
                    (const uint8_t*)w, xt, yt, k, n_rows, nt, (size_t)row_bytes);
            } else {
                matvec_q8_wide_multi_kernel<AIRUN_TYPE_NVFP4, R, 8><<<blocks, WIDE_THREADS, 0, stream>>>(
                    (const uint8_t*)w, xt, yt, k, n_rows, nt, (size_t)row_bytes);
            }
        }
    } else if (n_tokens <= 8 && !q8_multi_disabled() && !narrow_disabled() && k <= 512) {
        // Few columns: the warp's lanes in teams of the row's groups.
        const int L = k / 32 <= 8 ? 8 : 16;
        const int rows_per_block = ROWS_PER_BLOCK * ROWS_PER_WARP * (32 / L);
        const dim3 grid((n_rows + rows_per_block - 1) / rows_per_block, 1);
#define SHORT(TYPE, NT) do {                                                                          \
            if (L == 8) matvec_q8_short_kernel<TYPE, NT, 8><<<grid, block, 0, stream>>>(               \
                (const uint8_t*)w, (const block_q8a*)xq, (float*)y, k, n_rows, n_tokens, (size_t)row_bytes); \
            else matvec_q8_short_kernel<TYPE, NT, 16><<<grid, block, 0, stream>>>(                     \
                (const uint8_t*)w, (const block_q8a*)xq, (float*)y, k, n_rows, n_tokens, (size_t)row_bytes); \
        } while (0)
#define LAUNCH(TYPE) if (n_tokens <= 2) SHORT(TYPE, 2); else if (n_tokens <= 4) SHORT(TYPE, 4); else SHORT(TYPE, 8);
        switch (type_id) {
            AIRUN_FOR_EACH_Q8_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
#undef SHORT
    } else if (n_tokens <= 8 && !q8_multi_disabled() && !narrow_disabled() && k / 32 >= 64
               && (n_rows + ROWS_PER_BLOCK * ROWS_PER_WARP - 1) / (ROWS_PER_BLOCK * ROWS_PER_WARP) < 2 * mmq_sm_count()) {
        // Too few rows to give every SM two of the warp kernel's blocks: a
        // block a row.
        const bool wide = k / 32 >= 128;
#define NARROW(TYPE, NT) do {                                                                         \
            if (wide) matvec_q8_narrow_kernel<TYPE, NT, 128><<<n_rows, 128, 0, stream>>>(              \
                (const uint8_t*)w, (const block_q8a*)xq, (float*)y, k, n_rows, n_tokens, (size_t)row_bytes); \
            else matvec_q8_narrow_kernel<TYPE, NT, 64><<<n_rows, 64, 0, stream>>>(                     \
                (const uint8_t*)w, (const block_q8a*)xq, (float*)y, k, n_rows, n_tokens, (size_t)row_bytes); \
        } while (0)
#define LAUNCH(TYPE) if (n_tokens <= 2) NARROW(TYPE, 2); else if (n_tokens <= 4) NARROW(TYPE, 4); else NARROW(TYPE, 8);
        switch (type_id) {
            AIRUN_FOR_EACH_Q8_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
#undef NARROW
    } else if (n_tokens <= 8 && !q8_multi_disabled()) {
        const int warps = (n_rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
        const dim3 grid((warps + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, 1);

#define LAUNCH(TYPE)                                                                        if (n_tokens <= 2) matvec_q8_multi_kernel<TYPE, 2><<<grid, block, 0, stream>>>(             (const uint8_t*)w, (const block_q8a*)xq, (float*)y, k, n_rows, n_tokens, (size_t)row_bytes);     else if (n_tokens <= 4) matvec_q8_multi_kernel<TYPE, 4><<<grid, block, 0, stream>>>(         (const uint8_t*)w, (const block_q8a*)xq, (float*)y, k, n_rows, n_tokens, (size_t)row_bytes);     else matvec_q8_multi_kernel<TYPE, 8><<<grid, block, 0, stream>>>(                           (const uint8_t*)w, (const block_q8a*)xq, (float*)y, k, n_rows, n_tokens, (size_t)row_bytes);

        switch (type_id) {
            AIRUN_FOR_EACH_Q8_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
    } else {
        const int warps = (n_rows + Q8_PREFILL_ROWS - 1) / Q8_PREFILL_ROWS;
        const dim3 grid((warps + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK,
                        (n_tokens + Q8_TOKENS_PER_BLOCK - 1) / Q8_TOKENS_PER_BLOCK);

#define LAUNCH(TYPE)                                                          \
    matvec_q8_tiled_kernel<TYPE, Q8_TOKENS_PER_BLOCK, Q8_PREFILL_ROWS>              \
        <<<grid, block, 0, stream>>>(                                         \
        (const uint8_t*)w, (const block_q8a*)xq, (float*)y,                   \
        k, n_rows, n_tokens, (size_t)row_bytes);

        switch (type_id) {
            AIRUN_FOR_EACH_Q8_TYPE(AIRUN_CASE)
            default: return AIRUN_ERR_BAD_TYPE;
        }
#undef LAUNCH
    }

    AIRUN_CHECK_LAUNCH();
}

airun_status airun_dequantize(
    int32_t type_id,
    const void* src,
    void* dst,
    int64_t n_elements,
    cudaStream_t stream) {

    if (n_elements % 32 != 0) return AIRUN_ERR_BAD_TYPE;
    const int64_t n_groups = n_elements / 32;
    if (n_groups == 0) return AIRUN_OK;

    const int threads = 256;
    const int64_t blocks = (n_groups + threads - 1) / threads;

#define LAUNCH(TYPE)                                                       \
    dequantize_kernel<TYPE><<<(unsigned)blocks, threads, 0, stream>>>(     \
        (const uint8_t*)src, (float*)dst, n_groups);

    switch (type_id) {
        AIRUN_FOR_EACH_TYPE(AIRUN_CASE)
        default: return AIRUN_ERR_BAD_TYPE;
    }
#undef LAUNCH

    AIRUN_CHECK_LAUNCH();
}

} // extern "C"

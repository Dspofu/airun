// Products of 1 to 8 tokens (decode, a speculative verify) whose blocks hold
// all they read of a matrix at once: they ask for it before they wait for the
// activations (AIRUN_PDL_WAIT), so in a captured graph a product's first bytes
// come in while the kernel before it still computes them.

#include "airun.cuh"
#include "vecdotq.cuh"
#include "wide.cuh"

// Q6_K decode and speculative verify (1..NT tokens) on the integer path.
//
// The per-group kernels of matmul.cu read a Q6_K group as ~21 loads for 26 bytes: its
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

template <int R, int NT, int TPR>
__global__ __launch_bounds__(Q6K_WIDE_THREADS) void matvec_q6k_wide_kernel(
    const Q6kMats mats,
    const block_q8a* __restrict__ xq,
    const int K,
    const int n_tokens,
    const size_t row_bytes) {
    static_assert(TPR >= 2 && TPR <= Q6K_WIDE_THREADS && (TPR & (TPR - 1)) == 0, "TPR: a power of 2 up to the block");
    // Which matrix this block reads: constant indices, so no local copy.
    const uint8_t* w = mats.w[0];
    float* y = mats.y[0];
    int n_rows = mats.rows[0], run = mats.run[0], first = 0, stride = mats.stride[0];
#pragma unroll
    for (int i = 1; i < Q6K_MATS; ++i) {
        if (i < mats.count && (int)blockIdx.x >= mats.first[i]) {
            w = mats.w[i];
            y = mats.y[i];
            n_rows = mats.rows[i];
            stride = mats.stride[i];
            run = mats.run[i];
            first = mats.first[i];
        }
    }
    constexpr int G = Q6K_WIDE_THREADS / TPR;
    const int sub = threadIdx.x % TPR;
    const int row0 = (((int)blockIdx.x - first) * G + threadIdx.x / TPR) * R;
    const int halves = K / 128;
    const int groups = K / 32;
    const uint8_t* at_row[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, n_rows - 1);
        at_row[r] = w + (size_t)(run ? row + row / run * run : row) * row_bytes;
    }
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;

    // A half's words of every row are requested before any is used (see
    // q8_0_load), and the first half's before the activations are ready.
    uint32_t rl[R][17], rh[R][9], rt[R][3], sh[R];
    uint16_t rd[R];
    const auto load = [&](const int hb) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* b = at_row[r] + (size_t)(hb >> 1) * 210;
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
            rd[r] = *(const uint16_t*)(b + 208);
        }
    };
    if (sub < halves) load(sub);
    AIRUN_PDL_WAIT();

    for (int hb = sub; hb < halves;) {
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
            for (int r = 0; r < R; ++r)
                acc[r][t] = fmaf(__half2float(__ushort_as_half(rd[r])), part[r], acc[r][t]);
        }
        hb += TPR;
        if (hb < halves) load(hb);
    }

    // Each value's sum over its lanes, and for a row wider than a warp's over
    // the two warps.
    if constexpr (TPR == Q6K_WIDE_THREADS) {
        __shared__ float red[2][R * NT];
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        const float s = lane_sums<R * NT, 32>(&acc[0][0]);
        if (lane < R * NT) red[warp][lane] = s;
        __syncthreads();
        const int r = lane / NT, t = lane % NT;
        if (warp == 0 && r < R && row0 + r < n_rows && t < n_tokens)
            y[(size_t)t * stride + row0 + r] = red[0][lane] + red[1][lane];
    } else if constexpr (R * NT <= TPR) {
        const float s = lane_sums<R * NT, TPR>(&acc[0][0]);
        const int r = sub / NT, t = sub % NT;
        if (r < R && row0 + r < n_rows && t < n_tokens) y[(size_t)t * stride + row0 + r] = s;
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t) {
#pragma unroll
                for (int off = TPR / 2; off > 0; off >>= 1)
                    acc[r][t] += __shfl_xor_sync(0xffffffff, acc[r][t], off);
                if (sub == 0 && row0 + r < n_rows && t < n_tokens) y[(size_t)t * stride + row0 + r] = acc[r][t];
            }
    }
}

void launch_q6k_wide(Q6kMats& mats, const void* xq, int k, int n_tokens, uint64_t row_bytes, cudaStream_t stream) {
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

// A BF16 matrix of a few hundred rows (a MoE router): R rows a block, whose T
// threads take eight columns each, K = 8 * T. matvec_half_kernel walks a row
// in K / 256 steps, each after the last one's loads: 10 us on an RTX 5060 Ti
// for a 512 x 2560 router whose bytes take 6.
template <int NT, int R, int T>
__global__ __launch_bounds__(T, 2) void matvec_bf16_wide_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, const int n_rows,
    const int n_tokens) {
    constexpr int K = 8 * T;
    const int row0 = blockIdx.x * R, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    uint4 q[R];
#pragma unroll
    for (int r = 0; r < R; ++r) q[r] = ((const uint4*)(w + (size_t)min(row0 + r, n_rows - 1) * K * 2))[threadIdx.x];
    AIRUN_PDL_WAIT();

    float acc[R * NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float xv[8] = {0};
        if (t < n_tokens) {
            const float4* xp = (const float4*)(x + (size_t)t * K) + 2 * threadIdx.x;
            const float4 a = xp[0], b = xp[1];
            xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
            xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t u[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s = fmaf(__uint_as_float(u[j] << 16), xv[2 * j], s);
                s = fmaf(__uint_as_float(u[j] & 0xFFFF0000u), xv[2 * j + 1], s);
            }
            acc[r * NT + t] = s;
        }
    }
    // At most 32 values at a time for the lanes to share out.
    constexpr int N = R * NT < 32 ? R * NT : 32, GROUPS = R * NT / N;
    __shared__ float red[GROUPS][T / 32][N];
#pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        const float s = lane_sums<N, 32>(acc + g * N);
        if (lane < N) red[g][warp][lane] = s;
    }
    __syncthreads();
    if (threadIdx.x < R * NT) {
        const int r = threadIdx.x / NT, t = threadIdx.x % NT;
        if (row0 + r < n_rows && t < n_tokens) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < T / 32; ++i) s += red[threadIdx.x / N][i][threadIdx.x % N];
            y[(size_t)t * n_rows + row0 + r] = s;
        }
    }
}

bool bf16_wide_ok(const void* w, const void* x, int k, int n_rows, int n_tokens, uint64_t row_bytes) {
    return (k == 2048 || k == 2560) && n_rows >= 128 && n_rows <= 2048 && n_tokens >= 1 && n_tokens <= 8
        && row_bytes == (uint64_t)k * 2 && (((uintptr_t)w | (uintptr_t)x) & 15) == 0;
}

void launch_bf16_wide(const void* w, const void* x, void* y, int k, int n_rows, int n_tokens, cudaStream_t stream) {
    constexpr int R = 8;
#define WIDE(NT, T) matvec_bf16_wide_kernel<NT, R, T><<<(n_rows + R - 1) / R, T, 0, stream>>>( \
        (const uint8_t*)w, (const float*)x, (float*)y, n_rows, n_tokens)
#define WIDE_T(NT) if (k == 2048) WIDE(NT, 256); else WIDE(NT, 320);
    if (n_tokens == 1) { WIDE_T(1) } else if (n_tokens == 2) { WIDE_T(2) } else if (n_tokens <= 4) { WIDE_T(4) } else { WIDE_T(8) }
#undef WIDE_T
#undef WIDE
}

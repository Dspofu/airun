// QSA sparse attention (qwen4exp).
//
// An attention layer with a compress ratio r scores whole blocks of r cached
// tokens and attends to the best of them plus the incomplete tail block:
// `width = top_k + r - 1` cells in all, every visible cell while the context is
// no longer than that. A block's key is the mean of its tokens' raw indexer
// keys, RMS-normalized and rotated at the block's first position; a query's
// score for it is the sum over the indexer heads of relu(q_h . key). The
// arithmetic follows llama.cpp's qwen4exp graph (build_qsa_top_k), and the
// selection Strata's qsa_select: the `width` best cells, the tail first, ties
// going to the lower block and a partly selected block keeping its first cells.
//
// The cache holds the pooled keys of complete blocks ([ctx / r][dim], f32) and
// the raw keys of the newest tokens in a ring ([ring][dim], f16 like
// llama.cpp's indexer cache), from which a block is pooled once its last token
// arrives. Positions in one call are consecutive.

#include "airun.cuh"

// ring[pos % ring_len] = k, rounded to f16.
__global__ void qsa_store_kernel(half* __restrict__ ring, const float* __restrict__ k,
                                 const int32_t* __restrict__ pos, const int dim, const int ring_len) {
    AIRUN_PDL_WAIT();
    const int t = blockIdx.x;
    half* dst = ring + (size_t)(pos[t] % ring_len) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = __float2half(k[(size_t)t * dim + i]);
}

// Pools every block the call completed: block b once position b*r + r-1 is in.
// One CUDA block of `dim` threads per candidate block.
__global__ void qsa_pool_kernel(float* __restrict__ pooled, const half* __restrict__ ring,
                                const float* __restrict__ norm, const int32_t* __restrict__ pos,
                                const int n, const int dim, const int ratio, const int ring_len,
                                const int max_blocks, const float eps, const int rope_dim,
                                const airun_rope_params rp) {
    AIRUN_PDL_WAIT();
    extern __shared__ float row[];
    __shared__ float red[32];
    __shared__ float inv;
    const int b = pos[0] / ratio + blockIdx.x;
    if (b >= (pos[n - 1] + 1) / ratio || b >= max_blocks) return;
    const int i = threadIdx.x;
    // The slices summed in order, then scaled: llama.cpp's pooling.
    float s = 0.0f;
    for (int j = 0; j < ratio; ++j) s += __half2float(ring[(size_t)((b * ratio + j) % ring_len) * dim + i]);
    s *= 1.0f / (float)ratio;
    const float ss = block_reduce_sum(s * s, red);
    if (i == 0) inv = rsqrtf(ss / (float)dim + eps);
    __syncthreads();
    row[i] = s * inv * norm[i];
    __syncthreads();
    float v = row[i];
    const int half_ = rope_dim / 2;
    if (i < rope_dim) {   // NeoX pairs (p, p + rope_dim/2), as the attention's own RoPE
        const int pair = i < half_ ? i : i - half_;
        float c, sn;
        rope_cos_sin(rp, pair, rope_dim, b * ratio, &c, &sn);
        const float x0 = row[pair], x1 = row[pair + half_];
        v = i < half_ ? x0 * c - x1 * sn : x0 * sn + x1 * c;
    }
    pooled[(size_t)b * dim + i] = v;
}

// scores[qi][b] = sum_h relu(q[t0 + qi][h] . pooled[b]) for the complete blocks a
// query sees, skipped for queries whose whole context fits the budget.
// grid (x, queries), 8 warps; a warp scores one block at a time.
#define QSA_SCORE_WARPS 8
__global__ void __launch_bounds__(QSA_SCORE_WARPS * 32) qsa_score_kernel(
    float* __restrict__ scores, const int stride, const float* __restrict__ q,
    const float* __restrict__ pooled, const int32_t* __restrict__ pos, const int t0,
    const int heads, const int dim, const int ratio, const int width) {
    AIRUN_PDL_WAIT();
    extern __shared__ float qs[];   // [heads][dim]
    const int qi = blockIdx.y;
    const int p = pos[t0 + qi];
    if (p + 1 <= width) return;
    const int nb = (p + 1) / ratio;
    for (int i = threadIdx.x; i < heads * dim; i += blockDim.x) qs[i] = q[(size_t)(t0 + qi) * heads * dim + i];
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int b = blockIdx.x * QSA_SCORE_WARPS + warp; b < nb; b += gridDim.x * QSA_SCORE_WARPS) {
        const float* kb = pooled + (size_t)b * dim;
        float s = 0.0f;
        for (int h = 0; h < heads; ++h) {
            float d = 0.0f;
            for (int i = lane; i < dim; i += 32) d = fmaf(qs[h * dim + i], kb[i], d);
            d = warp_reduce_sum(d);
            s += d > 0.0f ? d : 0.0f;
        }
        if (lane == 0) scores[(size_t)qi * stride + b] = s;
    }
}

// The prefill form of qsa_score_kernel: a CTA scores QSA_TQ queries against a
// tile of 8 * NB blocks (NB = 64 / HEADS), the query rows and the block keys
// staged in shared memory QSA_TD dimensions at a time, and a thread keeps one
// query's heads against NB blocks in registers, summing in dimension order.
// A warp per (query, block) with a shuffle reduction per head took ~18 ms a
// layer for a 2048-token chunk 50k tokens in on a 5060 Ti, several times its
// FMAs' time. The same sums but for their rounding order.
#define QSA_TQ 32
#define QSA_TD 32
template <int HEADS>
__global__ void __launch_bounds__(256, 2) qsa_score_tiled_kernel(
    float* __restrict__ scores, const int stride, const float* __restrict__ q,
    const float* __restrict__ pooled, const int32_t* __restrict__ pos, const int t0, const int n_queries,
    const int dim, const int ratio, const int width) {
    AIRUN_PDL_WAIT();
    constexpr int NB = 64 / HEADS;          // blocks a thread scores
    constexpr int TB = 8 * NB;              // blocks a tile
    constexpr int ROWS = QSA_TQ * HEADS;    // query rows a CTA
    __shared__ float sq[ROWS][QSA_TD + 1];
    __shared__ __align__(16) float sk[QSA_TD][TB + 4];
    const int q0 = blockIdx.y * QSA_TQ;
    const int nq = min(QSA_TQ, n_queries - q0);
    // Positions rise through a call: its last query sees the most blocks.
    const int p_last = pos[t0 + q0 + nq - 1];
    if (p_last + 1 <= width) return;
    const int nb_last = (p_last + 1) / ratio;
    const int tid = threadIdx.x;
    const int tq = tid / 8, tb = tid % 8;
    const int my_p = tq < nq ? pos[t0 + q0 + tq] : -1;
    const int my_nb = my_p + 1 > width ? (my_p + 1) / ratio : 0;
    const float* qrows = q + (size_t)(t0 + q0) * HEADS * dim;
    for (int b0 = blockIdx.x * TB; b0 < nb_last; b0 += gridDim.x * TB) {
        float acc[HEADS][NB];
#pragma unroll
        for (int h = 0; h < HEADS; ++h)
#pragma unroll
            for (int j = 0; j < NB; ++j) acc[h][j] = 0.0f;
        for (int d0 = 0; d0 < dim; d0 += QSA_TD) {
            __syncthreads();   // the previous slice has been read
            for (int i = tid; i < ROWS * QSA_TD; i += 256) {
                const int r = i / QSA_TD, c = i % QSA_TD;
                sq[r][c] = r < nq * HEADS ? qrows[(size_t)r * dim + d0 + c] : 0.0f;
            }
            for (int i = tid; i < TB * QSA_TD; i += 256) {
                const int b = i / QSA_TD, c = i % QSA_TD;
                sk[c][b] = b0 + b < nb_last ? pooled[(size_t)(b0 + b) * dim + d0 + c] : 0.0f;
            }
            __syncthreads();
#pragma unroll 4
            for (int c = 0; c < QSA_TD; ++c) {
                float qv[HEADS];
#pragma unroll
                for (int h = 0; h < HEADS; ++h) qv[h] = sq[tq * HEADS + h][c];
                // A thread's blocks are 32 * g + 4 * tb + e: the warp's eight
                // float4 of a group are one conflict-free 128-byte row.
#pragma unroll
                for (int g = 0; g < NB / 4; ++g) {
                    const float4 k4 = *(const float4*)&sk[c][32 * g + 4 * tb];
#pragma unroll
                    for (int h = 0; h < HEADS; ++h) {
                        acc[h][4 * g + 0] = fmaf(qv[h], k4.x, acc[h][4 * g + 0]);
                        acc[h][4 * g + 1] = fmaf(qv[h], k4.y, acc[h][4 * g + 1]);
                        acc[h][4 * g + 2] = fmaf(qv[h], k4.z, acc[h][4 * g + 2]);
                        acc[h][4 * g + 3] = fmaf(qv[h], k4.w, acc[h][4 * g + 3]);
                    }
                }
            }
        }
        if (tq < nq) {
#pragma unroll
            for (int j = 0; j < NB; ++j) {
                const int b = b0 + 32 * (j / 4) + 4 * tb + j % 4;
                if (b < my_nb) {
                    float s = 0.0f;
#pragma unroll
                    for (int h = 0; h < HEADS; ++h) s += acc[h][j] > 0.0f ? acc[h][j] : 0.0f;
                    scores[(size_t)(q0 + tq) * stride + b] = s;
                }
            }
        }
    }
}

// AIRUN_NO_QSA_TILED=1 keeps prefill on qsa_score_kernel.
static bool qsa_tiled_disabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("AIRUN_NO_QSA_TILED");
        v = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return v == 1;
}

static int qsa_sm_count() {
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

// A total order on floats as unsigned keys.
__device__ __forceinline__ uint32_t qsa_key(float s) {
    const uint32_t b = __float_as_uint(s + 0.0f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// The cells query t0 + qi attends to: the incomplete tail block, then the
// best-scored complete blocks up to `width` cells. Writes `list` ([0] = count - 1,
// then the cells in ascending order: the decode kernels' `positions` and row
// indices; row qi of `list_stride` ints when that is nonzero, as
// qsa_attention_kernel reads a batch's) and/or a row of `mask` (bit j of word
// j/32: the masked prefill kernels'). Only the words up to the query's
// position are written.
//
// One CUDA block per query. At long context a decode query is the whole grid
// (32k blocks to rank at 128k with r = 4): the histogram passes read the
// scores coalesced and add per warp (the scores share their high bytes, so
// per-thread shared atomics serialized on one bin), and the digit choice and
// the prefix sums run on warps, not one thread. With 256 threads, per-thread
// runs of blocks and serial scans, a 130k-token query took 90-150 us a layer.
#define QSA_T 1024
#define QSA_WARPS (QSA_T / 32)

// Exclusive prefix sum of v over the block, in thread order; *total gets the
// sum. `ws` holds QSA_WARPS ints.
__device__ __forceinline__ int qsa_block_scan(int v, int* ws, int* total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < QSA_WARPS ? ws[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        if (lane < QSA_WARPS) ws[lane] = w;   // inclusive, per warp
    }
    __syncthreads();
    const int before = (warp > 0 ? ws[warp - 1] : 0) + x - v;
    *total = ws[QSA_WARPS - 1];
    __syncthreads();
    return before;
}

__global__ void __launch_bounds__(QSA_T) qsa_select_kernel(
    const float* __restrict__ scores, const int stride, const int32_t* __restrict__ pos,
    const int t0, const int ratio, const int width, int32_t* __restrict__ list, const int list_stride,
    uint32_t* __restrict__ mask, const int words) {
    AIRUN_PDL_WAIT();
    __shared__ int hist[256];
    __shared__ int ws[QSA_WARPS];
    __shared__ int s_digit, s_above;
    const int qi = blockIdx.x, t = t0 + qi, tid = threadIdx.x, lane = tid & 31;
    const int p = pos[t];
    const int n_vis = p + 1;
    uint32_t* mrow = mask ? mask + (size_t)t * words : nullptr;
    if (list) list += (size_t)qi * list_stride;
    if (n_vis <= width) {   // everything is visible
        if (list) {
            if (tid == 0) list[0] = p;
            for (int j = tid; j < n_vis; j += QSA_T) list[1 + j] = j;
        }
        if (mrow) for (int w = tid; w <= (p >> 5); w += QSA_T) mrow[w] = 0xffffffffu;
        return;
    }
    const int tail_start = n_vis / ratio * ratio;
    const int nb = tail_start / ratio;
    const int budget = width - (n_vis - tail_start);
    const float* sc = scores + (size_t)qi * stride;

    // Radix select, 8 bits at a time: the key of the budget-th best cell.
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += QSA_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        // Whole warps walk the blocks (the shuffles need every lane).
        for (int b0 = tid - lane; b0 < nb; b0 += QSA_T) {
            const int b = b0 + lane;
            int bin = -1;
            if (b < nb) {
                const uint32_t k = qsa_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask)) bin = (k >> shift) & 255;
            }
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hist[bin], ratio * __popc(same));
        }
        __syncthreads();
        // The highest digit d >= 1 whose cells, with those above it, reach
        // the budget (else 0), and the cells above it: warp 0, eight bins a
        // lane, highest lane first.
        if (tid < 32) {
            int h[8], sum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) { h[i] = hist[tid * 8 + i]; sum += h[i]; }
            // Cells in the bins of the lanes above this one.
            int incl = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_down_sync(0xffffffffu, incl, o);
                if (tid + o < 32) incl += y;
            }
            int cum = above + incl - sum;
            int found = -1, found_above = 0;
#pragma unroll
            for (int i = 7; i >= 0; --i) {
                const int d = tid * 8 + i;
                if (found < 0 && d > 0 && cum + h[i] >= budget) { found = d; found_above = cum; }
                cum += h[i];
            }
            int best = found;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) best = max(best, __shfl_xor_sync(0xffffffffu, best, o));
            if (best < 0) {
                // No digit reaches it: bin 0, under every other bin.
                if (tid == 0) { s_digit = 0; s_above = cum - h[0]; }
            } else if (found == best) {
                s_digit = best;
                s_above = found_above;
            }
        }
        __syncthreads();
        prefix |= (uint32_t)s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;

    // Cells above the threshold all go; the ones at it fill what is left,
    // lowest block first: each thread a run of blocks, in block order.
    const int per = (nb + QSA_T - 1) / QSA_T;
    const int b0 = min(nb, tid * per), b1 = min(nb, b0 + per);
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = qsa_key(sc[b]);
        gt += k > thr ? ratio : 0;
        eq += k == thr ? ratio : 0;
    }
    int total;
    const int gt_before = qsa_block_scan(gt, ws, &total);
    const int eq_before = qsa_block_scan(eq, ws, &total);
    const int my_eq = max(0, min(budget - above - eq_before, eq));
    const int my_before_eq = max(0, min(budget - above, eq_before));

    if (mrow) {
        for (int w = tid; w <= (p >> 5); w += QSA_T) mrow[w] = 0u;
        __syncthreads();
    }
    int out = gt_before + my_before_eq;   // cells of lower blocks already placed
    int left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = qsa_key(sc[b]);
        int take = 0;
        if (k > thr) take = ratio;
        else if (k == thr) { take = min(ratio, left); left -= take; }
        for (int c = 0; c < take; ++c) {
            const int cell = b * ratio + c;
            if (list) list[1 + out] = cell;
            if (mrow) atomicOr(&mrow[cell >> 5], 1u << (cell & 31));
            ++out;
        }
    }
    for (int j = tail_start + tid; j < n_vis; j += QSA_T) {
        if (list) list[1 + budget + (j - tail_start)] = j;
        if (mrow) atomicOr(&mrow[j >> 5], 1u << (j & 31));
    }
    if (list && tid == 0) list[0] = width - 1;
}

extern "C" {

airun_status airun_qsa_store(void* ring, const void* k, const void* pos, int32_t n, int32_t dim,
                             int32_t ring_len, cudaStream_t stream) {
    if (n <= 0) return AIRUN_OK;
    if (dim <= 0 || ring_len <= 0) return 1;
    qsa_store_kernel<<<n, min(dim, 256), 0, stream>>>((half*)ring, (const float*)k, (const int32_t*)pos,
                                                      dim, ring_len);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_qsa_pool(void* pooled, const void* ring, const void* norm, const void* pos, int32_t n,
                            int32_t dim, int32_t ratio, int32_t ring_len, int32_t max_blocks, float eps,
                            int32_t rope_dim, airun_rope_params rp, cudaStream_t stream) {
    if (n <= 0) return AIRUN_OK;
    if (dim <= 0 || dim > 1024 || dim % 32 || ratio <= 0 || ring_len < n + ratio ||
        rope_dim < 0 || rope_dim > dim || rope_dim % 2) return 1;
    // A call of n consecutive positions completes at most n / ratio + 1 blocks.
    qsa_pool_kernel<<<n / ratio + 1, dim, dim * sizeof(float), stream>>>(
        (float*)pooled, (const half*)ring, (const float*)norm, (const int32_t*)pos, n, dim, ratio, ring_len,
        max_blocks, eps, rope_dim, rp);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_qsa_score(void* scores, int32_t stride, const void* q, const void* pooled, const void* pos,
                             int32_t t0, int32_t n_queries, int32_t heads, int32_t dim, int32_t ratio,
                             int32_t width, int32_t max_blocks, cudaStream_t stream) {
    if (n_queries <= 0) return AIRUN_OK;
    if (heads <= 0 || dim <= 0 || ratio <= 0 || stride < max_blocks) return 1;
    if (n_queries >= 16 && dim % QSA_TD == 0 && (heads == 2 || heads == 4 || heads == 8) && !qsa_tiled_disabled()) {
        // Tiles beyond the last query's blocks return at once; a grid of a few
        // CTAs an SM strides over the rest.
        const int tb = 8 * (64 / heads);
        const int gy = (n_queries + QSA_TQ - 1) / QSA_TQ;
        const int gx = max(1, min((max_blocks + tb - 1) / tb, 4 * qsa_sm_count()));
#define QSA_TILED(H) qsa_score_tiled_kernel<H><<<dim3(gx, gy), 256, 0, stream>>>((float*)scores, stride,                      (const float*)q, (const float*)pooled, (const int32_t*)pos, t0, n_queries, dim, ratio, width)
        if (heads == 2) QSA_TILED(2); else if (heads == 4) QSA_TILED(4); else QSA_TILED(8);
#undef QSA_TILED
        AIRUN_CHECK_LAUNCH();
    }
    const int gx = max(1, min(128, (max_blocks + QSA_SCORE_WARPS - 1) / QSA_SCORE_WARPS));
    qsa_score_kernel<<<dim3(gx, n_queries), QSA_SCORE_WARPS * 32, heads * dim * sizeof(float), stream>>>(
        (float*)scores, stride, (const float*)q, (const float*)pooled, (const int32_t*)pos, t0, heads, dim,
        ratio, width);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_qsa_select(const void* scores, int32_t stride, const void* pos, int32_t t0,
                              int32_t n_queries, int32_t ratio, int32_t width, void* list, int32_t list_stride,
                              void* mask, int32_t words, cudaStream_t stream) {
    if (n_queries <= 0) return AIRUN_OK;
    if (ratio <= 0 || width < ratio || (!list && !mask) || (list && n_queries != 1 && list_stride <= width)) return 1;
    qsa_select_kernel<<<n_queries, QSA_T, 0, stream>>>((const float*)scores, stride, (const int32_t*)pos, t0,
                                                       ratio, width, (int32_t*)list, list_stride, (uint32_t*)mask,
                                                       words);
    AIRUN_CHECK_LAUNCH();
}

}  // extern "C"

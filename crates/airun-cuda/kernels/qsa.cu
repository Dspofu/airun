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
// The cache holds the pooled keys of complete blocks and the raw keys of the
// newest tokens in a ring ([ring][dim]), from which a block is pooled once its
// last token arrives; both f16, like llama.cpp's indexer cache. Positions in
// one call are consecutive.
//
// The pooled keys lie in runs of blocks (qsa_keys.cuh). A row of scores ends
// with the best score of each run, which lets the selection look only at the
// runs that can hold a selected block.

#include "tensor.cuh"
#include "qsa_keys.cuh"

// Where the runs' best scores begin in a row of scores of `stride` floats
// (qsa::score_stride).
__host__ __device__ constexpr int qsa_peaks_at(int stride) { return stride / (QSA_RUN + 1) * QSA_RUN; }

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
__global__ void qsa_pool_kernel(half* __restrict__ pooled, const half* __restrict__ ring,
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
    *qsa_key_at(pooled, b, dim, i) = __float2half_rn(v);
}

// The scores: scores[qi][b] = sum_h relu(q[t0 + qi][h] . key[b]) for the
// complete blocks a query sees, and behind them the best of each run of blocks;
// nothing for a query whose whole context fits the budget. Positions rise
// through a call, so its last query sees the most blocks.
#define QSA_DIM 128                 // the key length the tensor-core kernels take
#define QSA_NC (QSA_DIM / 16)       // k16 steps of a product
#define QSA_LINES (2 * QSA_NC)      // 128-byte rows of a run

// Sixteen indexer-query rows of a warp as A fragments, those past the call's
// zeros; and for the lane's two rows their query and the blocks that one sees.
struct QsaRows {
    uint32_t a[QSA_NC][4];
    int qi[2], nb[2];
};

__device__ __forceinline__ void qsa_rows(QsaRows& r, const float* q, const int32_t* pos, int t0, int n_queries,
                                         int heads, int ratio, int width, int set) {
    const int gid = (threadIdx.x % 32) >> 2, tig = threadIdx.x & 3;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int row = 16 * set + gid + 8 * e;
        const bool here = row < n_queries * heads;
        const float* src = q + ((size_t)t0 * heads + (here ? row : 0)) * QSA_DIM + 2 * tig;
#pragma unroll
        for (int c = 0; c < QSA_NC; ++c) {
            const float2 lo = *(const float2*)(src + 16 * c), hi = *(const float2*)(src + 16 * c + 8);
            r.a[c][e] = here ? f2_pack(lo.x, lo.y) : 0u;
            r.a[c][2 + e] = here ? f2_pack(hi.x, hi.y) : 0u;
        }
        r.qi[e] = row / heads;
        const int p = here ? pos[t0 + r.qi[e]] : -1;
        r.nb[e] = p + 1 > width ? (p + 1) / ratio : 0;
    }
}

// Scores run `g`, whose keys are the B fragments `b`, for a warp's rows. The
// heads of a query (1, 2, 4 or 8) are neighbouring rows of one half of the
// fragment, so their sum takes the same steps wherever the query sits: a
// token scores the same alone, in a verify and in a prompt's batch.
__device__ __forceinline__ void qsa_score_run(const QsaRows& r, const uint32_t b[QSA_LINES], int g, int heads,
                                              float* scores, int stride) {
    const int lane = threadIdx.x % 32, gid = lane >> 2, tig = lane & 3;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int c = 0; c < QSA_NC; ++c) f2_mma(s, r.a[c], b[2 * c], b[2 * c + 1]);
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = fmaxf(s[i], 0.0f);
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
        if (o >= heads) break;
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] += __shfl_xor_sync(0xffffffffu, s[i], 4 * o);
    }
    const int b0 = g * QSA_RUN + 2 * tig;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const bool x = b0 < r.nb[e], y = b0 + 1 < r.nb[e];
        float peak = fmaxf(x ? s[2 * e] : 0.0f, y ? s[2 * e + 1] : 0.0f);
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
        if (gid % heads != 0 || g * QSA_RUN >= r.nb[e]) continue;
        float* row = scores + (size_t)r.qi[e] * stride;
        if (y) *(float2*)(row + b0) = make_float2(s[2 * e], s[2 * e + 1]);
        else if (x) row[b0] = s[2 * e];
        if (tig == 0) row[qsa_peaks_at(stride) + g] = peak;
    }
}

// A few queries (one token, a verify): SETS * 16 rows, which a warp keeps in
// registers while it walks the runs, so a key is read once for all of them.
// With a CTA a query the keys were read as often as there were queries, 30 MB
// (as f32) a token and layer 231k tokens in.
//
// `ahead`: on a GPU that waits for its queries (qsa_share.cu) the keys the last
// ones were scored against are read into the L2 cache until the queries are
// there. Not the last runs': the kernel before this one writes the new keys.
#define QSA_SCORE_WARPS 8
template <int SETS>
__global__ void __launch_bounds__(QSA_SCORE_WARPS * 32) qsa_score_kernel(
    float* __restrict__ scores, const int stride, const float* __restrict__ q,
    const half* __restrict__ pooled, const int32_t* __restrict__ pos, const int t0, const int n_queries,
    const int heads, const int ratio, const int width, const int ahead) {
    if (ahead) {
        const int known = min((__ldcv(pos + t0) + 1) / ratio, qsa_peaks_at(stride)) / QSA_RUN - 2;
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        for (int g = blockIdx.x * QSA_SCORE_WARPS + warp; g < known; g += gridDim.x * QSA_SCORE_WARPS) {
            const uint8_t* run = (const uint8_t*)(pooled + (size_t)g * QSA_RUN * QSA_DIM);
#pragma unroll
            for (int i = 0; i < 2; ++i) (void)*(const volatile uint32_t*)(run + (32 * i + lane) * 32);
        }
    }
    AIRUN_PDL_WAIT();
    const int p = pos[t0 + n_queries - 1];
    if (p + 1 <= width) return;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int runs = ((p + 1) / ratio + QSA_RUN - 1) / QSA_RUN;
    QsaRows r[SETS];
#pragma unroll
    for (int i = 0; i < SETS; ++i) qsa_rows(r[i], q, pos, t0, n_queries, heads, ratio, width, i);
    for (int g = blockIdx.x * QSA_SCORE_WARPS + warp; g < runs; g += gridDim.x * QSA_SCORE_WARPS) {
        const uint32_t* run = (const uint32_t*)(pooled + (size_t)g * QSA_RUN * QSA_DIM) + lane;
        uint32_t b[QSA_LINES];
#pragma unroll
        for (int i = 0; i < QSA_LINES; ++i) b[i] = run[32 * i];
#pragma unroll
        for (int i = 0; i < SETS; ++i) qsa_score_run(r[i], b, g, heads, scores, stride);
    }
}

// A prompt's group of queries: a CTA keeps 256 rows, 16 a warp, and stages the
// runs QSA_TILE at a time in shared memory, the next tile in flight.
#define QSA_TW 16
#define QSA_TILE 8
__global__ void __launch_bounds__(QSA_TW * 32) qsa_score_tiled_kernel(
    float* __restrict__ scores, const int stride, const float* __restrict__ q,
    const half* __restrict__ pooled, const int32_t* __restrict__ pos, const int t0, const int n_queries,
    const int heads, const int ratio, const int width) {
    AIRUN_PDL_WAIT();
#if __CUDA_ARCH__ >= 800   // cp.async; older cards take qsa_score_any_kernel
    __shared__ __align__(16) uint32_t keys[2][QSA_TILE][QSA_LINES][32];
    const int p = pos[t0 + n_queries - 1];
    if (p + 1 <= width) return;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int runs = ((p + 1) / ratio + QSA_RUN - 1) / QSA_RUN;
    const int tiles = (runs + QSA_TILE - 1) / QSA_TILE;
    const int set = blockIdx.y * QSA_TW + warp;
    QsaRows r;
    qsa_rows(r, q, pos, t0, n_queries, heads, ratio, width, set);
    auto stage = [&](int tile, int st) {
        constexpr int RUN = sizeof(keys[0][0]), UNITS = QSA_TILE * RUN / 16;
        for (int u = threadIdx.x; u < UNITS; u += QSA_TW * 32) {
            const int g = tile * QSA_TILE + u / (RUN / 16);
            f2_cp16((char*)keys[st] + 16 * u, (const char*)pooled + (g < runs ? (size_t)g * RUN : 0) + 16 * (u % (RUN / 16)),
                    g < runs);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    int st = 0;
    if (blockIdx.x < tiles) stage(blockIdx.x, 0);
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        if (tile + gridDim.x < tiles) {
            stage(tile + gridDim.x, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        if (16 * set < n_queries * heads) {
            for (int k = 0; k < QSA_TILE; ++k) {
                const int g = tile * QSA_TILE + k;
                if (g >= runs) break;
                uint32_t b[QSA_LINES];
#pragma unroll
                for (int i = 0; i < QSA_LINES; ++i) b[i] = keys[st][k][i][lane];
                qsa_score_run(r, b, g, heads, scores, stride);
            }
        }
        __syncthreads();   // the tile just read is refilled next
        st ^= 1;
    }
#endif
}

// Any head count and key length, on any card: a warp takes a query and a run.
__global__ void __launch_bounds__(QSA_SCORE_WARPS * 32) qsa_score_any_kernel(
    float* __restrict__ scores, const int stride, const float* __restrict__ q,
    const half* __restrict__ pooled, const int32_t* __restrict__ pos, const int t0,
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
    float* row = scores + (size_t)qi * stride;
    for (int g = blockIdx.x * QSA_SCORE_WARPS + warp; g * QSA_RUN < nb; g += gridDim.x * QSA_SCORE_WARPS) {
        float peak = 0.0f;
        for (int b = g * QSA_RUN; b < min(nb, (g + 1) * QSA_RUN); ++b) {
            float s = 0.0f;
            for (int h = 0; h < heads; ++h) {
                float d = 0.0f;
                for (int i = lane; i < dim; i += 32)
                    d = fmaf(qs[h * dim + i], __half2float(*qsa_key_at(pooled, b, dim, i)), d);
                d = warp_reduce_sum(d);
                s += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) row[b] = s;
            peak = fmaxf(peak, s);
        }
        if (lane == 0) row[qsa_peaks_at(stride) + g] = peak;
    }
}

// Whether the tensor-core kernels take these keys here.
static bool qsa_score_mma_ok(int heads, int dim) {
    static int off = -1, major[16] = {};
    if (off < 0) {
        const char* e = getenv("AIRUN_NO_QSA_MMA");
        off = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    if (major[dev] == 0) cudaDeviceGetAttribute(&major[dev], cudaDevAttrComputeCapabilityMajor, dev);
    return !off && major[dev] >= 8 && dim == QSA_DIM && (heads == 1 || heads == 2 || heads == 4 || heads == 8);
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
// (58k blocks to rank at 231k with r = 4), so it looks at the runs' best scores
// first: with K blocks to pick, the K best runs hold K blocks at least as good
// as the last of those, so no block of a worse run can be picked. That leaves
// the runs that reach the K-th best one, ties included, whose scores fit in
// shared memory; ranking every block took 30-100 us a layer there. Bulk ties
// can leave more runs than that; then the selection ranks every block.
#define QSA_T 1024
#define QSA_WARPS (QSA_T / 32)
#define QSA_RUNS 1024   // the runs whose scores a selection holds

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

// The key of the `want`-th best of n items, 0 when there are fewer; *over gets
// the number of items above it. Radix select, 8 bits at a time: the scores
// share their high bytes, so a warp adds its equal digits together
// (per-thread atomics serialized on one bin), and warp 0 picks the digit.
template <class F>
__device__ __forceinline__ uint32_t qsa_kth(const F& key_of, const int n, const int want, int* hist, int* s_digit,
                                            int* s_above, int* over) {
    const int tid = threadIdx.x, lane = tid & 31;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        // Whole warps walk the items (the shuffles need every lane).
        for (int i0 = tid - lane; i0 < n; i0 += QSA_T) {
            const int i = i0 + lane;
            int bin = -1;
            if (i < n) {
                const uint32_t k = key_of(i);
                if ((k & hi_mask) == (prefix & hi_mask)) bin = (k >> shift) & 255;
            }
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hist[bin], __popc(same));
        }
        __syncthreads();
        // The highest digit d >= 1 whose items, with those above it, reach
        // `want` (else 0), and the items above it: eight bins a lane, highest
        // lane first.
        if (tid < 32) {
            int h[8], sum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) { h[i] = hist[tid * 8 + i]; sum += h[i]; }
            // Items in the bins of the lanes above this one.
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
                if (found < 0 && d > 0 && cum + h[i] >= want) { found = d; found_above = cum; }
                cum += h[i];
            }
            int best = found;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) best = max(best, __shfl_xor_sync(0xffffffffu, best, o));
            if (best < 0) {
                // No digit reaches it: bin 0, under every other bin.
                if (tid == 0) { *s_digit = 0; *s_above = cum - h[0]; }
            } else if (found == best) {
                *s_digit = best;
                *s_above = found_above;
            }
        }
        __syncthreads();
        prefix |= (uint32_t)*s_digit << shift;
        above = *s_above;
        __syncthreads();
    }
    *over = above;
    return prefix;
}

#define QSA_BINS QSA_T      // of qsa_bin, one a thread
#define QSA_TIED 256        // blocks of the last pick's bin that are ranked among each other

// The bin of a score between `lo` and the best one: never a lower one for a
// higher score, however it rounds.
__device__ __forceinline__ int qsa_bin(const float s, const float lo, const float scale) {
    return max(0, min(QSA_BINS - 1, (int)((s - lo) * scale)));
}

// The best of every thread's `v`, in every thread.
__device__ __forceinline__ float qsa_best(float v, float* shared) {
    static_assert(QSA_WARPS == 32, "a lane a warp");
    v = warp_reduce_max(v);
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = v;
    __syncthreads();
    v = warp_reduce_max(shared[threadIdx.x % 32]);
    __syncthreads();
    return v;
}

// The highest bin that has `want` items together with those above it, and how
// many are above; -1 when there are fewer.
__device__ __forceinline__ int qsa_last_bin(const int* hist, const int want, int* ws, int* s_digit, int* s_above, int* over) {
    const int bin = QSA_BINS - 1 - (int)threadIdx.x, h = hist[bin];
    int total;
    if (threadIdx.x == 0) { *s_digit = -1; *s_above = 0; }
    const int before = qsa_block_scan(h, ws, &total);
    if (before < want && before + h >= want) { *s_digit = bin; *s_above = before; }
    __syncthreads();
    const int found = *s_digit;
    *over = *s_above;
    __syncthreads();
    return found;
}

// The blocks a query picks, in two counts instead of the eight a radix select
// takes: the scores are spread over a range, so equal steps between a lower
// bound and the best one part them well, and the few in the last pick's bin are
// ranked one against the other. Leaves the `want` best blocks of `nb` in
// `chosen`, ascending, ties to the lower block, and where among them the last
// pick is. False, without a choice, where the scores tie in bulk.
__device__ __forceinline__ bool qsa_pick(const float* __restrict__ sc, const float* __restrict__ peaks, const int nb,
                                         const int want, int* hist, int* ws, int* s_digit, int* s_above, int* run_of,
                                         float* tied, int* chosen, int* last) {
    const int tid = threadIdx.x, runs = (nb + QSA_RUN - 1) / QSA_RUN;
    const int per = (runs + QSA_T - 1) / QSA_T, g0 = min(runs, tid * per), g1 = min(runs, g0 + per);
    // A thread's runs, QSA_RUN at a time: all loads under way before the first
    // is needed. Below 262k tokens at 4 a block that is all of them, once.
    float p[QSA_RUN];
    const auto load = [&](const int g) {
#pragma unroll
        for (int j = 0; j < QSA_RUN; ++j) p[j] = g + j < g1 ? peaks[g + j] : -1.0f;
    };
    float top = 0.0f;
    load(g0);
    for (int g = g0; ; load(g)) {
#pragma unroll
        for (int j = 0; j < QSA_RUN; ++j) top = fmaxf(top, p[j]);
        if ((g += QSA_RUN) >= g1) break;
    }
    top = qsa_best(top, (float*)ws);
    float lo = 0.0f, scale = (float)QSA_BINS / top;
    if (!(top > 0.0f) || !(scale < 1e30f) || !(scale > 1e-30f) || nb < want) return false;
    int n = nb, total, over;
    const bool some = runs > QSA_RUNS;
    if (some) {
        // Only the runs that can hold a pick, as told above.
        hist[tid] = 0;
        __syncthreads();
        const bool once = per <= QSA_RUN;
        if (!once) load(g0);
        for (int g = g0; ; load(g)) {
#pragma unroll
            for (int j = 0; j < QSA_RUN; ++j) if (p[j] >= 0.0f) atomicAdd(&hist[qsa_bin(p[j], lo, scale)], 1);
            if ((g += QSA_RUN) >= g1) break;
        }
        __syncthreads();
        const int bin = qsa_last_bin(hist, want, ws, s_digit, s_above, &over);
        if (bin <= 0) return false;
        int mine = 0;
        if (!once) load(g0);
        for (int g = g0; ; load(g)) {
#pragma unroll
            for (int j = 0; j < QSA_RUN; ++j) mine += p[j] >= 0.0f && qsa_bin(p[j], lo, scale) >= bin;
            if ((g += QSA_RUN) >= g1) break;
        }
        int at = qsa_block_scan(mine, ws, &total);
        if (total > QSA_RUNS) return false;
        if (!once) load(g0);
        for (int g = g0; ; load(g)) {
#pragma unroll
            for (int j = 0; j < QSA_RUN; ++j) if (p[j] >= 0.0f && qsa_bin(p[j], lo, scale) >= bin) run_of[at++] = g + j;
            if ((g += QSA_RUN) >= g1) break;
        }
        __syncthreads();
        // Only the last run may be short.
        n = (total - 1) * QSA_RUN + min(QSA_RUN, nb - run_of[total - 1] * QSA_RUN);
        // The last pick is no worse than the worst of these runs' best ones.
        lo = (float)(bin - 1) / scale;
        scale = (float)QSA_BINS / (top - lo);
        if (!(scale < 1e30f)) return false;
    }
    // n <= QSA_RUNS * QSA_RUN: no thread has more than a run's worth.
    const int each = (n + QSA_T - 1) / QSA_T, i0 = min(n, tid * each), i1 = min(n, i0 + each);
    const auto block_of = [&](const int i) { return some ? run_of[i / QSA_RUN] * QSA_RUN + i % QSA_RUN : i; };
    float v[QSA_RUN];
    int bins[QSA_RUN];
    hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < QSA_RUN; ++j) v[j] = i0 + j < i1 ? sc[block_of(i0 + j)] : 0.0f;
#pragma unroll
    for (int j = 0; j < QSA_RUN; ++j) {
        bins[j] = i0 + j < i1 ? qsa_bin(v[j], lo, scale) : 0;
        // The lowest bin takes what lies below, too: nobody counts there.
        if (bins[j] > 0) atomicAdd(&hist[bins[j]], 1);
    }
    __syncthreads();
    const int bin = qsa_last_bin(hist, want, ws, s_digit, s_above, &over);
    if (bin <= 0) return false;
    int mine = 0;
#pragma unroll
    for (int j = 0; j < QSA_RUN; ++j) mine += bins[j] == bin;
    const int first = qsa_block_scan(mine, ws, &total);
    if (total > QSA_TIED) return false;
    int at = first;
#pragma unroll
    for (int j = 0; j < QSA_RUN; ++j) if (bins[j] == bin) tied[at++] = v[j];
    __syncthreads();
    // Its place among them, into hist.
    if (tid < total) {
        int rank = 0;
        for (int j = 0; j < total; ++j) rank += tied[j] > tied[tid] || (tied[j] == tied[tid] && j < tid);
        hist[tid] = rank;
    }
    __syncthreads();
    const int need = want - over;
    unsigned take = 0, end = 0;
    at = first;
#pragma unroll
    for (int j = 0; j < QSA_RUN; ++j) {
        if (bins[j] < bin) continue;
        const int rank = bins[j] == bin ? hist[at++] : -1;
        take |= (rank < need) << j;
        end |= (rank == need - 1) << j;
    }
    at = qsa_block_scan(__popc(take), ws, &total);
#pragma unroll
    for (int j = 0; j < QSA_RUN; ++j) {
        if (!(take >> j & 1)) continue;
        if (end >> j & 1) *last = at;
        chosen[at++] = block_of(i0 + j);
    }
    __syncthreads();
    return true;
}

__global__ void __launch_bounds__(QSA_T) qsa_select_kernel(
    const float* __restrict__ scores, const int stride, const int32_t* __restrict__ pos,
    const int t0, const int ratio, const int width, int32_t* __restrict__ list, const int list_stride,
    uint32_t* __restrict__ mask, const int words) {
    AIRUN_PDL_WAIT();
    __shared__ int hist[QSA_BINS];
    __shared__ int ws[QSA_WARPS];
    __shared__ int s_digit, s_above;
    __shared__ uint32_t held[QSA_RUNS * QSA_RUN];
    __shared__ int run_of[QSA_RUNS];
    const int qi = blockIdx.x, t = t0 + qi, tid = threadIdx.x;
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
    const int want = (budget + ratio - 1) / ratio;   // blocks, the last maybe in part
    const float* sc = scores + (size_t)qi * stride;
    const float* peaks = sc + qsa_peaks_at(stride);

    if (want <= QSA_RUNS && qsa_pick(sc, peaks, nb, want, hist, ws, &s_digit, &s_above, run_of, (float*)held,
                                     (int*)held + QSA_TIED, &s_above)) {
        const int* chosen = (const int*)held + QSA_TIED;
        const int last = s_above, part = budget - (want - 1) * ratio;
        if (mrow) {
            for (int w = tid; w <= (p >> 5); w += QSA_T) mrow[w] = 0u;
            __syncthreads();
        }
        for (int k = tid; k < want; k += QSA_T) {
            const int first = chosen[k] * ratio, at = k * ratio - (k > last ? ratio - part : 0);
            for (int c = 0; c < (k == last ? part : ratio); ++c) {
                if (list) list[1 + at + c] = first + c;
                if (mrow) atomicOr(&mrow[(first + c) >> 5], 1u << ((first + c) & 31));
            }
        }
        for (int j = tail_start + tid; j < n_vis; j += QSA_T) {
            if (list) list[1 + budget + (j - tail_start)] = j;
            if (mrow) atomicOr(&mrow[j >> 5], 1u << (j & 31));
        }
        if (list && tid == 0) list[0] = width - 1;
        return;
    }

    // The runs to look at, in block order: all of them, or those whose best
    // score reaches the `want`-th best one.
    const int runs = (nb + QSA_RUN - 1) / QSA_RUN;
    bool some = false;      // run_of lists them
    int n = nb;             // blocks to rank
    int total;
    if (runs > QSA_RUNS) {
        const bool fits = runs <= QSA_RUNS * QSA_RUN;
        if (fits) {
#pragma unroll
            for (int j = 0; j < QSA_RUN; ++j) if (j * QSA_T + tid < runs) held[j * QSA_T + tid] = qsa_key(peaks[j * QSA_T + tid]);
            __syncthreads();
        }
        const auto peak_of = [&](int g) { return fits ? held[g] : qsa_key(peaks[g]); };
        int over;
        const uint32_t least = qsa_kth(peak_of, runs, want, hist, &s_digit, &s_above, &over);
        const int per = (runs + QSA_T - 1) / QSA_T;
        const int g0 = min(runs, tid * per), g1 = min(runs, g0 + per);
        int mine = 0;
        for (int g = g0; g < g1; ++g) mine += peak_of(g) >= least;
        int at = qsa_block_scan(mine, ws, &total);
        if (total <= QSA_RUNS) {
            for (int g = g0; g < g1; ++g) if (peak_of(g) >= least) run_of[at++] = g;
            __syncthreads();
            some = true;
            // Only the last run may be short.
            n = (total - 1) * QSA_RUN + min(QSA_RUN, nb - run_of[total - 1] * QSA_RUN);
        }
    }
    const auto block_of = [&](int i) { return some ? run_of[i / QSA_RUN] * QSA_RUN + i % QSA_RUN : i; };
    const bool in_held = n <= QSA_RUNS * QSA_RUN;
    if (in_held) {
#pragma unroll
        for (int j = 0; j < QSA_RUN; ++j) if (j * QSA_T + tid < n) held[j * QSA_T + tid] = qsa_key(sc[block_of(j * QSA_T + tid)]);
        __syncthreads();
    }
    const auto key_of = [&](int i) { return in_held ? held[i] : qsa_key(sc[i]); };
    int above;
    const uint32_t thr = qsa_kth(key_of, n, want, hist, &s_digit, &s_above, &above);
    above *= ratio;   // cells

    // Cells above the threshold all go; the ones at it fill what is left,
    // lowest block first: each thread a run of blocks, in block order.
    const int per = (n + QSA_T - 1) / QSA_T;
    const int i0 = min(n, tid * per), i1 = min(n, i0 + per);
    int gt = 0, eq = 0;
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = key_of(i);
        gt += k > thr ? ratio : 0;
        eq += k == thr ? ratio : 0;
    }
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
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = key_of(i);
        int take = 0;
        if (k > thr) take = ratio;
        else if (k == thr) { take = min(ratio, left); left -= take; }
        const int first = block_of(i) * ratio;
        for (int c = 0; c < take; ++c) {
            const int cell = first + c;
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
        (half*)pooled, (const half*)ring, (const float*)norm, (const int32_t*)pos, n, dim, ratio, ring_len,
        max_blocks, eps, rope_dim, rp);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_qsa_score(void* scores, int32_t stride, const void* q, const void* pooled, const void* pos,
                             int32_t t0, int32_t n_queries, int32_t heads, int32_t dim, int32_t ratio,
                             int32_t width, int32_t max_blocks, int32_t ahead, cudaStream_t stream) {
    if (n_queries <= 0) return AIRUN_OK;
    if (heads <= 0 || dim <= 0 || dim % 32 || ratio <= 0 || stride % (8 * (QSA_RUN + 1)) ||
        qsa_peaks_at(stride) < max_blocks) return 1;
    // Runs beyond the last query's blocks return at once; a grid of a few CTAs
    // an SM strides over the rest.
    const int runs = max(1, (max_blocks + QSA_RUN - 1) / QSA_RUN), sms = airun_sm_count();
    const int gx = min(4 * sms, (runs + QSA_SCORE_WARPS - 1) / QSA_SCORE_WARPS);
    if (!qsa_score_mma_ok(heads, dim)) {
        qsa_score_any_kernel<<<dim3(gx, n_queries), QSA_SCORE_WARPS * 32, heads * dim * sizeof(float), stream>>>(
            (float*)scores, stride, (const float*)q, (const half*)pooled, (const int32_t*)pos, t0, heads, dim, ratio,
            width);
        AIRUN_CHECK_LAUNCH();
    }
    const int rows = n_queries * heads;
    if (rows > 64) {
        const dim3 grid(min(2 * sms, (runs + QSA_TILE - 1) / QSA_TILE), (rows + 16 * QSA_TW - 1) / (16 * QSA_TW));
        qsa_score_tiled_kernel<<<grid, QSA_TW * 32, 0, stream>>>((float*)scores, stride, (const float*)q,
            (const half*)pooled, (const int32_t*)pos, t0, n_queries, heads, ratio, width);
        AIRUN_CHECK_LAUNCH();
    }
#define QSA_FEW(S) qsa_score_kernel<S><<<gx, QSA_SCORE_WARPS * 32, 0, stream>>>((float*)scores, stride, \
        (const float*)q, (const half*)pooled, (const int32_t*)pos, t0, n_queries, heads, ratio, width, ahead)
    if (rows <= 16) QSA_FEW(1); else if (rows <= 32) QSA_FEW(2); else QSA_FEW(4);
#undef QSA_FEW
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_qsa_select(const void* scores, int32_t stride, const void* pos, int32_t t0,
                              int32_t n_queries, int32_t ratio, int32_t width, void* list, int32_t list_stride,
                              void* mask, int32_t words, cudaStream_t stream) {
    if (n_queries <= 0) return AIRUN_OK;
    if (ratio <= 0 || width < ratio || stride % (QSA_RUN + 1) || (!list && !mask) ||
        (list && n_queries != 1 && list_stride <= width)) return 1;
    qsa_select_kernel<<<n_queries, QSA_T, 0, stream>>>((const float*)scores, stride, (const int32_t*)pos, t0,
                                                       ratio, width, (int32_t*)list, list_stride, (uint32_t*)mask,
                                                       words);
    AIRUN_CHECK_LAUNCH();
}

}  // extern "C"

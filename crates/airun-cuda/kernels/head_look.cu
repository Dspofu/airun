// The best tokens of an output head without reading all of it.
//
// A verify wants the best 64 of each row's 248,320 logits, and the Q6_K matrix
// they come from is the largest read of a step (497 MiB in Qwen4 Flash-Next).
// Its rows lie here in two parts: the two high bits of every weight with the
// scales (39% of the bytes), and the four low bits. A first look at the high
// part bounds every logit: with the low bits at their middle the error is a
// sum of thousands of independent terms, whose deviation the look computes as
// well. Then the exact logits of 256 tokens the look puts highest: the 64th of
// them is one that the best 64 all reach. Then the exact ones of every token
// whose bound reaches that, a few in a hundred; the rest get -inf. (Out of the
// highest *bounds* the floor was useless: the tokens with the longest rows have
// them, whatever their logits, and 9 of 10 rows were read.)
//
// The exact products are matvec_q6k_wide_kernel's to the bit: the same codes,
// the same sums in the same order. What is not certain is that no token of the
// best 64 stays above its bound: at LOOK_SIGMAS deviations that is one row's
// in some 10^11 (10 million products of the real matrix kept close to the
// normal distribution, the worst of them 5.95 deviations off).

#include "airun.cuh"
#include "vecdotq.cuh"

#define LOOK_SIGMAS 7.0f
#define LOOK_TOP 64          // the best logits that must be right
#define LOOK_PARTS 4         // parts of the vocabulary whose LOOK_TOP best estimates give the floor
#define LOOK_FIRST (LOOK_TOP * LOOK_PARTS)
#define LOOK_ROWS 4          // rows a warp looks at
#define LOOK_THREADS 128
#define EXACT_ROWS 256       // tokens a block picks its rows from
#define EXACT_THREADS 256

// A row's parts. High, padded to 16 bytes: 64 bytes of high bits for each 256
// weights, as Q6_K has them; then 16 scales for each; then a half for each.
// Low: 128 bytes for each.
struct LookRows {
    const uint8_t* hi;
    const uint8_t* lo;
    int k, hi_bytes;
    __device__ __forceinline__ const uint8_t* high(const size_t row) const { return hi + row * hi_bytes; }
    // Of 128 weights, half `h` of the row.
    __device__ __forceinline__ const uint4* bits(const uint8_t* r, const int h) const { return (const uint4*)(r + 32 * h); }
    __device__ __forceinline__ uint2 scales(const uint8_t* r, const int h) const {
        return *(const uint2*)(r + k / 4 + 8 * h);
    }
    __device__ __forceinline__ float d(const uint8_t* r, const int h) const {
        return __half2float(__ushort_as_half(*(const uint16_t*)(r + k / 4 + k / 16 + 2 * (h >> 1))));
    }
    __device__ __forceinline__ const uint4* low(const size_t row, const int h) const {
        return (const uint4*)(lo + row * (k / 2) + 64 * h);
    }
};

__device__ __forceinline__ int look_scale(const uint2 s, const int g) {
    return (int)(int8_t)((g < 4 ? s.x : s.y) >> (8 * (g & 3)));
}

// Four activation blocks of 32: 144 bytes, 16-byte aligned.
__device__ __forceinline__ void look_input(const block_q8a* xq, const int t, const int groups, const int h, int* xw) {
    const uint4* xp = (const uint4*)(xq + (size_t)t * groups + (size_t)h * 4);
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const uint4 v = xp[i];
        xw[4 * i + 0] = (int)v.x;
        xw[4 * i + 1] = (int)v.y;
        xw[4 * i + 2] = (int)v.z;
        xw[4 * i + 3] = (int)v.w;
    }
}
__device__ __forceinline__ float look_dx(const int* xw, const int j) {
    return __half2float(__ushort_as_half((unsigned short)(xw[j * 9 + 8] & 0xFFFF)));
}

// about[t][row]: row `row`'s logit against token t with the low bits at their
// middle; upper[t][row]: what it does not exceed. A warp has LOOK_ROWS rows, a
// lane 128 of their weights.
template <int NT>
__global__ __launch_bounds__(LOOK_THREADS) void head_look_kernel(
    const LookRows w, const block_q8a* __restrict__ xq, const int n_rows, const int n_tokens, float* __restrict__ about,
    float* __restrict__ upper) {
    constexpr int R = NT > 4 ? LOOK_ROWS / 2 : LOOK_ROWS, WARPS = LOOK_THREADS / 32;
    const int lane = threadIdx.x % 32, halves = w.k / 128;
    const int row0 = (blockIdx.x * WARPS + threadIdx.x / 32) * R;
    uint4 q[R][2];
    uint2 s[R];
    float d[R];
    const bool on = lane < halves;
    if (on) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* at = w.high(min(row0 + r, n_rows - 1));
            q[r][0] = w.bits(at, lane)[0];
            q[r][1] = w.bits(at, lane)[1];
            s[r] = w.scales(at, lane);
            d[r] = w.d(at, lane);
        }
    }
    AIRUN_PDL_WAIT();

    // [row][token][the logit, its error's variance]
    float v[R * NT * 2];
#pragma unroll
    for (int i = 0; i < R * NT * 2; ++i) v[i] = 0.0f;
    if (on) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tokens) continue;
            int xw[36];
            look_input(xq, t, w.k / 32, lane, xw);
            // A weight is (16 h + l - 32) of its scale, l in 0..15 about 7.5:
            // 16 of them give 16 h.x - 24.5 sum(x), off by sum((l - 7.5) x),
            // of variance 255 / 12 sum(x^2).
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int j = g >> 1, at = j * 9 + (g & 1) * 4;
                const float dx = look_dx(xw, j);
                int sum = 0, square = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum = __dp4a(xw[at + i], 0x01010101, sum);
                    square = __dp4a(xw[at + i], xw[at + i], square);
                }
                const float dev = dx * dx * (float)square;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint4 h = q[r][g & 1];
                    int dot = __dp4a((int)((h.x >> (2 * j)) & 0x03030303u), xw[at], 0);
                    dot = __dp4a((int)((h.y >> (2 * j)) & 0x03030303u), xw[at + 1], dot);
                    dot = __dp4a((int)((h.z >> (2 * j)) & 0x03030303u), xw[at + 2], dot);
                    dot = __dp4a((int)((h.w >> (2 * j)) & 0x03030303u), xw[at + 3], dot);
                    const int c = look_scale(s[r], g);
                    float* o = v + (r * NT + t) * 2;
                    o[0] = fmaf(dx, (float)(c * (32 * dot - 49 * sum)), o[0]);
                    o[1] = fmaf(dev, (float)(c * c), o[1]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float* o = v + (r * NT + t) * 2;
                o[0] *= 0.5f * d[r];
                o[1] *= d[r] * d[r] * (255.0f / 12.0f);
            }
    }
    const float mine = lane_sums<R * NT * 2, 32>(v), other = __shfl_xor_sync(0xffffffffu, mine, 1);
    const int r = lane / (2 * NT), t = lane / 2 % NT;
    if ((lane & 1) == 0 && r < R && row0 + r < n_rows && t < n_tokens) {
        const size_t at = (size_t)t * n_rows + row0 + r;
        about[at] = mine;
        upper[at] = mine + LOOK_SIGMAS * sqrtf(other);
    }
}

// Row `row` against every token, a warp, as matvec_q6k_wide_kernel<2, NT, _>
// has them: each lane 128 of the weights, then the lanes in its order.
template <int NT>
__device__ __forceinline__ void look_exact(const LookRows& w, const block_q8a* __restrict__ xq, const int row,
                                           const int n_tokens, float (&acc)[NT]) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (lane < w.k / 128) {
        const uint8_t* at = w.high(row);
        const uint4 h[2] = {w.bits(at, lane)[0], w.bits(at, lane)[1]};
        const uint4* lp = w.low(row, lane);
        const uint4 l[4] = {lp[0], lp[1], lp[2], lp[3]};
        const uint2 s = w.scales(at, lane);
        const float d = w.d(at, lane);
        uint32_t q[4][8];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 lv = l[(j & 1) * 2 + (i >> 2)], hv = h[i >> 2];
                const uint32_t wl = (i & 3) == 0 ? lv.x : (i & 3) == 1 ? lv.y : (i & 3) == 2 ? lv.z : lv.w;
                const uint32_t wh = (i & 3) == 0 ? hv.x : (i & 3) == 1 ? hv.y : (i & 3) == 2 ? hv.z : hv.w;
                const uint32_t lo = (wl >> (j >= 2 ? 4 : 0)) & 0x0F0F0F0Fu, hi = ((wh >> (2 * j)) & 0x03030303u) << 4;
                q[j][i] = __vsub4(lo | hi, 0x20202020u);
            }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tokens) continue;
            int xw[36];
            look_input(xq, t, w.k / 32, lane, xw);
            float part = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d0 = 0, d1 = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) d0 = __dp4a((int)q[j][i], xw[j * 9 + i], d0);
#pragma unroll
                for (int i = 4; i < 8; ++i) d1 = __dp4a((int)q[j][i], xw[j * 9 + i], d1);
                part = fmaf(look_dx(xw, j), (float)(look_scale(s, 2 * j) * d0 + look_scale(s, 2 * j + 1) * d1), part);
            }
            acc[t] = fmaf(d, part, acc[t]);
        }
    }
    // Two rows' values a warp there (lane_sums<2 NT, _>).
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int o = NT; o > 0; o >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
#pragma unroll
        for (int o = 16; o >= 2 * NT; o >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
    }
}

// first[t][j]: the exact logits of LOOK_FIRST rows for token t, out of what
// topk_rows left in `top` for `about` in LOOK_PARTS rows a token. A warp each.
template <int NT>
__global__ void head_floor_kernel(const LookRows w, const block_q8a* __restrict__ xq, const float* __restrict__ top,
                                  const int n_rows, const int n_tokens, float* __restrict__ first) {
    AIRUN_PDL_WAIT();
    const int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, part = n_rows / LOOK_PARTS;
    if (i >= n_tokens * LOOK_FIRST) return;
    const int in = ((const int*)(top + n_tokens * LOOK_FIRST))[i], row = i % LOOK_FIRST / LOOK_TOP * part + in;
    float acc[NT];
    look_exact<NT>(w, xq, min(row, n_rows - 1), n_tokens, acc);
    float v = 0.0f;
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t == i / LOOK_FIRST) v = acc[t];
    if (threadIdx.x % 32 == 0) first[i] = in < part ? v : -INFINITY;
}

// low[t]: the LOOK_TOP-th best of first[t]. A block a token.
__global__ void head_low_kernel(const float* __restrict__ first, float* __restrict__ low) {
    AIRUN_PDL_WAIT();
    __shared__ float v[LOOK_FIRST];
    const int i = threadIdx.x;
    v[i] = first[blockIdx.x * LOOK_FIRST + i];
    __syncthreads();
    int before = 0;
    for (int j = 0; j < LOOK_FIRST; ++j) before += v[j] > v[i] || (v[j] == v[i] && j < i);
    if (before == LOOK_TOP - 1) low[blockIdx.x] = v[i];
}

// out[t][row]: the exact logits of the rows whose bound against some token
// reaches its floor, -inf for the rest; upper null: of all rows.
template <int NT>
__global__ __launch_bounds__(EXACT_THREADS) void head_exact_kernel(
    const LookRows w, const block_q8a* __restrict__ xq, const float* __restrict__ upper, const float* __restrict__ low,
    const int n_rows, const int n_tokens, float* __restrict__ out) {
    AIRUN_PDL_WAIT();
    __shared__ uint16_t rows[EXACT_ROWS];
    __shared__ int count;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row0 = blockIdx.x * EXACT_ROWS;
    if (threadIdx.x == 0) count = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < EXACT_ROWS && row0 + i < n_rows; i += EXACT_THREADS) {
        bool in = !upper;
        for (int t = 0; t < n_tokens && !in; ++t) in = !(upper[(size_t)t * n_rows + row0 + i] < low[t]);
        if (in) rows[atomicAdd(&count, 1)] = (uint16_t)i;
        else
            for (int t = 0; t < n_tokens; ++t) out[(size_t)t * n_rows + row0 + i] = -INFINITY;
    }
    __syncthreads();
    const int n = count;
    for (int i = warp; i < n; i += EXACT_THREADS / 32) {
        const int row = row0 + rows[i];
        float acc[NT];
        look_exact<NT>(w, xq, row, n_tokens, acc);
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == t && t < n_tokens) out[(size_t)t * n_rows + row] = acc[t];
    }
}

// Rows of a Q6_K matrix as the two parts of LookRows: row from[j] as row to[j],
// or without a list the first ones in their order. A block a row.
#define SPLIT_ROWS 32
struct SplitRows {
    int32_t to[SPLIT_ROWS], from[SPLIT_ROWS];
};
__global__ void head_split_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ hi, uint8_t* __restrict__ lo,
                                  const int k, const int hi_bytes, const int listed, const SplitRows list) {
    AIRUN_PDL_WAIT();
    const int blocks = k / 256, row = blockIdx.x;
    const size_t to = listed ? list.to[row] : row, from = listed ? list.from[row] : row;
    // Halves of a superblock: 64 of low bits, 32 of high ones, 8 of scales, d.
    const uint16_t* src = (const uint16_t*)(w + from * blocks * 210);
    uint16_t* h = (uint16_t*)(hi + to * hi_bytes);
    uint16_t* l = (uint16_t*)(lo + to * (k / 2));
    for (int i = threadIdx.x; i < blocks * 105; i += blockDim.x) {
        const int b = i / 105, j = i % 105;
        uint16_t* o = j < 64 ? l + 64 * b + j : j < 96 ? h + 32 * b + j - 64
            : j < 104 ? h + 32 * blocks + 8 * b + j - 96 : h + 40 * blocks + b;
        *o = src[i];
    }
    for (int i = 41 * blocks + threadIdx.x; i < hi_bytes / 2; i += blockDim.x) h[i] = 0;
}

static int64_t look_hi_bytes(const int32_t k) { return (k / 256 * 82 + 15) / 16 * 16; }
static bool look_takes(const int32_t k, const int32_t n_tokens) {
    return k % 256 == 0 && k >= 256 && k <= 4096 && n_tokens >= 1 && n_tokens <= 8;
}
#define LOOK_NT(CALL) if (n_tokens == 1) { CALL(1); } else if (n_tokens == 2) { CALL(2); } \
    else if (n_tokens <= 4) { CALL(4); } else { CALL(8); }

extern "C" {

// Bytes of a row's high part (the low one's: k / 2), 0 for a width that the
// kernels here do not take.
int64_t airun_head_look_bytes(int32_t k) { return look_takes(k, 1) ? look_hi_bytes(k) : 0; }

// See head_split_kernel. to and from: `count` rows of each (at most 32), or
// null for the first `count`.
airun_status airun_head_split(const void* w, void* hi, void* lo, int32_t k, const int32_t* to, const int32_t* from,
                              int32_t count, cudaStream_t stream) {
    if (count <= 0) return AIRUN_OK;
    if (!look_takes(k, 1) || (((uintptr_t)hi | (uintptr_t)lo) & 15) != 0 || ((uintptr_t)w & 1) != 0 || !to != !from
        || (to && count > SPLIT_ROWS)) return (airun_status)cudaErrorInvalidValue;
    SplitRows list = {};
    for (int j = 0; to && j < count; ++j) { list.to[j] = to[j]; list.from[j] = from[j]; }
    head_split_kernel<<<count, 256, 0, stream>>>((const uint8_t*)w, (uint8_t*)hi, (uint8_t*)lo, k, (int)look_hi_bytes(k),
                                                 to != nullptr, list);
    AIRUN_CHECK_LAUNCH();
}

// See head_look_kernel: about and upper hold [n_tokens][n_rows] floats.
airun_status airun_head_look(const void* hi, const void* lo, const void* xq, int32_t k, int32_t n_rows, int32_t n_tokens,
                             void* about, void* upper, cudaStream_t stream) {
    if (!look_takes(k, n_tokens) || n_rows <= 0 || (((uintptr_t)hi | (uintptr_t)lo | (uintptr_t)xq) & 15) != 0)
        return (airun_status)cudaErrorInvalidValue;
    const LookRows w = {(const uint8_t*)hi, (const uint8_t*)lo, k, (int)look_hi_bytes(k)};
#define LOOK(NT) const int rows = LOOK_THREADS / 32 * (NT > 4 ? LOOK_ROWS / 2 : LOOK_ROWS); \
    head_look_kernel<NT><<<(n_rows + rows - 1) / rows, LOOK_THREADS, 0, stream>>>( \
        w, (const block_q8a*)xq, n_rows, n_tokens, (float*)about, (float*)upper)
    LOOK_NT(LOOK)
#undef LOOK
    AIRUN_CHECK_LAUNCH();
}

// See head_floor_kernel and head_exact_kernel: top as airun_topk_rows leaves
// it for `about` as 4 * n_tokens rows of n_rows / 4 (at least 64) and k = 64;
// floor n_tokens * 257 floats, out [n_tokens][n_rows], which may be `about`.
// upper null: every logit, top and floor unused.
airun_status airun_head_exact(const void* hi, const void* lo, const void* xq, int32_t k, int32_t n_rows, int32_t n_tokens,
                              const void* upper, const void* top, void* floor, void* out, cudaStream_t stream) {
    if (!look_takes(k, n_tokens) || n_rows <= 0 || (((uintptr_t)hi | (uintptr_t)lo | (uintptr_t)xq) & 15) != 0
        || (upper && (!top || !floor || n_rows < LOOK_FIRST))) return (airun_status)cudaErrorInvalidValue;
    const LookRows w = {(const uint8_t*)hi, (const uint8_t*)lo, k, (int)look_hi_bytes(k)};
    float* low = (float*)floor + n_tokens * LOOK_FIRST;
#define FLOOR(NT) head_floor_kernel<NT><<<n_tokens * LOOK_FIRST / 4, 128, 0, stream>>>( \
        w, (const block_q8a*)xq, (const float*)top, n_rows, n_tokens, (float*)floor)
#define EXACT(NT) head_exact_kernel<NT><<<(n_rows + EXACT_ROWS - 1) / EXACT_ROWS, EXACT_THREADS, 0, stream>>>( \
        w, (const block_q8a*)xq, (const float*)upper, low, n_rows, n_tokens, (float*)out)
    if (upper) {
        LOOK_NT(FLOOR)
        head_low_kernel<<<n_tokens, LOOK_FIRST, 0, stream>>>((const float*)floor, low);
    }
    LOOK_NT(EXACT)
#undef FLOOR
#undef EXACT
    AIRUN_CHECK_LAUNCH();
}

} // extern "C"

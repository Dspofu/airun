// A hyper-connection mix of a few tokens (decode, a speculative verify) in
// three launches: the combine that ends the block before it, the mix itself
// and the quantized input of the block after it. In launches of their own
// (hc.cu) these were seven, and the two low-rank matrices, which nothing
// computes, were read only when the kernel before each had finished: a mix
// took 29 us on an RTX 5060 Ti where its 7 MB take 16.
//
// Each kernel here reads its matrix first and waits for its input after
// (AIRUN_PDL_HOLD). The matrices are Q8_0, the streams four.

#include "airun.cuh"
#include "dequant.cuh"
#include "vecdotq.cuh"

#define MIX_STREAMS 4

__device__ __forceinline__ float mix_bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float mix_bf16_hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }

// A Q8_0 block as nine aligned words, whichever way its 34 bytes fall on them,
// and its codes out of those (mmq_decode's in mmq.cuh).
struct MixBlock { uint32_t w[9]; uint32_t sh; };
__device__ __forceinline__ void mix_load(const uint8_t* row, const int g, MixBlock& r) {
    const uintptr_t qs = (uintptr_t)row + (size_t)g * sizeof(block_q8_0) + 2;
    const uintptr_t base = (qs - 2) & ~(uintptr_t)3;
#pragma unroll
    for (int i = 0; i < 9; ++i) r.w[i] = ((const uint32_t*)base)[i];
    r.sh = 8u * (uint32_t)(qs - base);   // 16 or 32
}
__device__ __forceinline__ float mix_scale(const MixBlock& r) {
    return __half2float(__ushort_as_half((unsigned short)(r.w[0] >> (r.sh - 16))));
}
__device__ __forceinline__ uint32_t mix_codes(const MixBlock& r, const int i) {
    return __funnelshift_rc(r.w[i], r.w[i + 1], r.sh);
}

// 32 consecutive values, a lane each, as a Q8 activation block: the arithmetic
// of quantize_q8a_kernel. The scale as the block keeps it, a half.
__device__ __forceinline__ int mix_quantize(const float v, float& dq, int& sum) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    dq = amax / 127.0f;
    const float id = dq > 0.0f ? 1.0f / dq : 0.0f;
    const int q = __float2int_rn(v * id);
    sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return q;
}

// The same for 32 values that eight lanes hold, four each: a lane's codes, and
// the block's scale and sum, the same in all of them.
__device__ __forceinline__ void mix_quantize8(const float4 v, uint32_t& qs, half2& ds) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int k = 1; k < 8; k <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, k));
    const float dq = amax / 127.0f, id = dq > 0.0f ? 1.0f / dq : 0.0f;
    const int q0 = __float2int_rn(v.x * id), q1 = __float2int_rn(v.y * id);
    const int q2 = __float2int_rn(v.z * id), q3 = __float2int_rn(v.w * id);
    int sum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int k = 1; k < 8; k <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
    qs = (uint32_t)(q0 & 0xff) | ((uint32_t)(q1 & 0xff) << 8) | ((uint32_t)(q2 & 0xff) << 16) | ((uint32_t)(q3 & 0xff) << 24);
    ds = __floats2half2_rn(dq, dq * (float)sum);
}

// 1: x[t][c] += (b + more)[t] * 2 sigmoid(inject[t][c] / 4), the inject given
// as parts a stream (hc_post_parts_kernel), unless b is null; then this mix's
// norm of each stream's row, its Q8 blocks for the down projection and its
// share of the next inject (rmsnorm_grouped_fused_kernel). A block a row of
// T threads, V float4 each.
template <int V, int T>
__global__ __launch_bounds__(T) void hc_mix_norm_kernel(
    float* __restrict__ x, const float* __restrict__ b, const float* b0, const float* b1, const float* b2,
    const float* __restrict__ was, float* __restrict__ xn, block_q8a* __restrict__ q8, float* __restrict__ parts,
    const float* __restrict__ gamma, const uint16_t* __restrict__ inject, const int d, const float eps) {
    __shared__ float red[32];
    __shared__ float inv;
    __shared__ float pred[T / 32][MIX_STREAMS];
    const int row = blockIdx.x, t = row / MIX_STREAMS, c = row % MIX_STREAMS;
    float4 g[V];
    uint2 in[V][MIX_STREAMS];
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const size_t e = (size_t)c * d + 4 * (threadIdx.x + j * T);
        g[j] = *(const float4*)(gamma + e);
#pragma unroll
        for (int r = 0; r < MIX_STREAMS; ++r)
            in[j][r] = parts ? *(const uint2*)(inject + (size_t)r * MIX_STREAMS * d + e) : make_uint2(0, 0);
    }
    AIRUN_PDL_WAIT();   // not before: the products after it read ahead

    float4* xr = (float4*)(x + (size_t)row * d);
    float4 v[V];
#pragma unroll
    for (int j = 0; j < V; ++j) v[j] = xr[threadIdx.x + j * T];
    if (b) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < MIX_STREAMS; ++k) s += was[(size_t)(t * MIX_STREAMS + k) * MIX_STREAMS + c];
        const float w = 2.0f / (1.0f + __expf(-s / (float)MIX_STREAMS));
#pragma unroll
        for (int j = 0; j < V; ++j) {
            const size_t at = (size_t)t * d + 4 * (threadIdx.x + j * T);
            float4 a = *(const float4*)(b + at);
            const float* const more[3] = {b0, b1, b2};
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                if (!more[m]) continue;
                const float4 u = *(const float4*)(more[m] + at);
                a.x += u.x; a.y += u.y; a.z += u.z; a.w += u.w;
            }
            v[j].x += a.x * w; v[j].y += a.y * w; v[j].z += a.z * w; v[j].w += a.w * w;
            xr[threadIdx.x + j * T] = v[j];
        }
    }

    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < V; ++j) {
        ss = fmaf(v[j].x, v[j].x, ss);
        ss = fmaf(v[j].y, v[j].y, ss);
        ss = fmaf(v[j].z, v[j].z, ss);
        ss = fmaf(v[j].w, v[j].w, ss);
    }
    ss = block_reduce_sum(ss, red);
    if (threadIdx.x == 0) inv = rsqrtf(ss / (float)d + eps);
    __syncthreads();
    const float s = inv;
    float4* o = (float4*)(xn + (size_t)row * d);
#pragma unroll
    for (int j = 0; j < V; ++j) {
        v[j] = make_float4(v[j].x * s * g[j].x, v[j].y * s * g[j].y, v[j].z * s * g[j].z, v[j].w * s * g[j].w);
        o[threadIdx.x + j * T] = v[j];
        // Eight lanes hold the 32 values of a block.
        block_q8a* blk = q8 + ((size_t)row * d + 4 * (threadIdx.x + j * T)) / 32;
        uint32_t qs;
        half2 ds;
        mix_quantize8(v[j], qs, ds);
        ((uint32_t*)blk->qs)[threadIdx.x & 7] = qs;
        if ((threadIdx.x & 7) == 0) blk->ds = ds;
    }
    if (parts) {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int r = 0; r < MIX_STREAMS; ++r) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < V; ++j) {
                acc = fmaf(mix_bf16_lo(in[j][r].x), v[j].x, acc);
                acc = fmaf(mix_bf16_hi(in[j][r].x), v[j].y, acc);
                acc = fmaf(mix_bf16_lo(in[j][r].y), v[j].z, acc);
                acc = fmaf(mix_bf16_hi(in[j][r].y), v[j].w, acc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) pred[warp][r] = acc;
        }
        __syncthreads();
        if (threadIdx.x < MIX_STREAMS) {
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < T / 32; ++k) a += pred[k][threadIdx.x];
            parts[(size_t)row * MIX_STREAMS + threadIdx.x] = a;
        }
    }
}

// 2: the down projection, R rows a block, a thread a group of 32 columns.
template <int NT, int T, int R>
__global__ __launch_bounds__(T, 2) void hc_mix_down_kernel(
    float* __restrict__ lo, const block_q8a* __restrict__ xq, const uint8_t* __restrict__ w, const size_t row_bytes,
    const int n_rows, const int n_tokens) {
    AIRUN_PDL_LAUNCH_NEXT();
    const int g = threadIdx.x, row0 = blockIdx.x * R;
    MixBlock raw[R];
#pragma unroll
    for (int r = 0; r < R; ++r) mix_load(w + (size_t)min(row0 + r, n_rows - 1) * row_bytes, g, raw[r]);
    AIRUN_PDL_HOLD();

    __shared__ float red[R][NT][T / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= n_tokens) continue;
        const block_q8a* a = xq + (size_t)t * T + g;
        int aw[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) aw[i] = ((const int*)a->qs)[i];
        const float ds = __half22float2(a->ds).x;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int dot = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = __dp4a((int)mix_codes(raw[r], i), aw[i], dot);
            const float s = warp_reduce_sum(mix_scale(raw[r]) * ds * (float)dot);
            if (lane == 0) red[r][t][warp] = s;
        }
    }
    __syncthreads();
    if (threadIdx.x < R * NT) {
        const int r = threadIdx.x / NT, t = threadIdx.x % NT;
        if (row0 + r < n_rows && t < n_tokens) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < T / 32; ++i) s += red[r][t][i];
            lo[(size_t)t * n_rows + row0 + r] = s;
        }
    }
}

// 3: the low-rank rows' activation, the up projection, the gated mean of the
// streams and its Q8 blocks. A block has 32 of the output's channels, a warp
// four, eight lanes a channel: two a stream, M groups of its row each.
template <int NT, int M>
__global__ __launch_bounds__(256, 3) void hc_mix_up_kernel(
    float* __restrict__ out, block_q8a* __restrict__ outq, const float* __restrict__ xn, const float* __restrict__ lo,
    const uint8_t* __restrict__ w, const size_t row_bytes, const int n_tokens, const int d) {
    constexpr int GR = 2 * M;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, who = lane & 7;
    const int i = blockIdx.x * 32 + warp * 4 + (lane >> 3), c = who >> 1, g0 = (who & 1) * M;
    const uint8_t* row = w + (size_t)(c * d + i) * row_bytes;
    MixBlock raw[M];
#pragma unroll
    for (int m = 0; m < M; ++m) mix_load(row, g0 + m, raw[m]);
    AIRUN_PDL_WAIT();   // not before, as in 1

    __shared__ uint32_t lq[NT][GR][8];
    __shared__ float ls[NT][GR];
    __shared__ float xs[NT][32];
    for (int k = warp; k < n_tokens * GR; k += 8) {
        const int t = k / GR, g = k % GR;
        float v = lo[(size_t)k * 32 + lane] * (1.0f / (float)MIX_STREAMS);
        v = v / (1.0f + __expf(-v));
        float dq;
        int sum;
        ((int8_t*)lq[t][g])[lane] = (int8_t)mix_quantize(v, dq, sum);
        if (lane == 0) ls[t][g] = __half2float(__float2half_rn(dq));
    }
    __syncthreads();

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float s0 = mix_scale(raw[m]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tokens) continue;
            int dot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = __dp4a((int)mix_codes(raw[m], j), (int)lq[t][g0 + m][j], dot);
            acc[t] += s0 * ls[t][g0 + m] * (float)dot;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= n_tokens) continue;
        const float gate = acc[t] + __shfl_xor_sync(0xffffffffu, acc[t], 1);
        const float v = xn[(size_t)(t * MIX_STREAMS + c) * d + i] * (1.0f / (1.0f + __expf(-gate)));
        // In the streams' order, as hc_pre_kernel adds them.
        const float v1 = __shfl_down_sync(0xffffffffu, v, 2), v2 = __shfl_down_sync(0xffffffffu, v, 4);
        const float v3 = __shfl_down_sync(0xffffffffu, v, 6);
        if (who == 0) xs[t][warp * 4 + (lane >> 3)] = (((v + v1) + v2) + v3) * (1.0f / (float)MIX_STREAMS);
    }
    __syncthreads();
    if (warp < n_tokens) {
        const float v = xs[warp][lane];
        out[(size_t)warp * d + blockIdx.x * 32 + lane] = v;
        float dq;
        int sum;
        block_q8a* o = outq + (size_t)warp * (d / 32) + blockIdx.x;
        o->qs[lane] = (int8_t)mix_quantize(v, dq, sum);
        if (lane == 0) o->ds = __floats2half2_rn(dq, dq * (float)sum);
    }
}

// The MTP head's input as its projection's Q8 blocks, a row a stream s of
// token t: [enorm(e_t) | hnorm(h_t,s)]. rmsnorm_grouped_kernel for the streams
// (`whole`: one RMS over all of a token's, rmsnorm_kernel's), rmsnorm_kernel
// for the embeddings, the halves put side by side and quantize_q8a_kernel:
// five launches in one. A block a row, the embeddings' first; those go to
// each of the token's streams.
template <int V, int T>
__global__ __launch_bounds__(T) void head_input_kernel(
    block_q8a* __restrict__ q8, const float* __restrict__ e, const float* __restrict__ enorm,
    const float* __restrict__ h, const float* __restrict__ hnorm, const int n_tokens, const int d, const float eps,
    const int whole) {
    AIRUN_PDL_WAIT();
    __shared__ float red[32];
    __shared__ float inv;
    const bool emb = (int)blockIdx.x < n_tokens;
    const int row = emb ? blockIdx.x : blockIdx.x - n_tokens, c = row % MIX_STREAMS;
    const float4* xr = (const float4*)((emb ? e : h) + (size_t)row * d);
    const float4* g = (const float4*)(emb ? enorm : hnorm + (size_t)c * d);
    float4 v[V];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < V; ++j) {
        v[j] = xr[threadIdx.x + j * T];
        ss = fmaf(v[j].x, v[j].x, ss);
        ss = fmaf(v[j].y, v[j].y, ss);
        ss = fmaf(v[j].z, v[j].z, ss);
        ss = fmaf(v[j].w, v[j].w, ss);
    }
    const bool all = whole && !emb;
    if (all) {
        ss = 0.0f;
        const float4* first = (const float4*)(h + (size_t)(row - c) * d);
        for (int j = 0; j < V * MIX_STREAMS; ++j) {
            const float4 u = first[threadIdx.x + j * T];
            ss = fmaf(u.x, u.x, ss);
            ss = fmaf(u.y, u.y, ss);
            ss = fmaf(u.z, u.z, ss);
            ss = fmaf(u.w, u.w, ss);
        }
    }
    ss = block_reduce_sum(ss, red);
    if (threadIdx.x == 0) inv = rsqrtf(ss / (float)(all ? d * MIX_STREAMS : d) + eps);
    __syncthreads();
    const float s = inv;
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const float4 w = g[threadIdx.x + j * T];
        const float4 u = make_float4(v[j].x * s * w.x, v[j].y * s * w.y, v[j].z * s * w.z, v[j].w * s * w.w);
        uint32_t qs;
        half2 ds;
        mix_quantize8(u, qs, ds);
        const int at = threadIdx.x + j * T, lane = at & 7;
        // [token][stream][half][d / 32]
        const int streams = emb ? MIX_STREAMS : 1;
        block_q8a* o = q8 + (size_t)(emb ? row * MIX_STREAMS : row) * (2 * d / 32) + (emb ? 0 : d / 32) + at / 8;
        for (int k = 0; k < streams; ++k, o += 2 * d / 32) {
            ((uint32_t*)o->qs)[lane] = qs;
            if (lane == 0) o->ds = ds;
        }
    }
}

static int gpu_sms() {
    static thread_local int of = -1, sms = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev != of
        && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) of = dev;
    return sms > 0 ? sms : 1;
}

// Rows of the down projection a block: as few as leave every block a place on
// the GPU at once, two an SM.
static int down_rows(int rank) {
    const int most = 2 * gpu_sms();
    return rank <= 4 * most ? 4 : rank <= 5 * most ? 5 : 8;
}

extern "C" {

int32_t airun_hc_mix_takes(int32_t d, int32_t rank, int32_t n_tokens) {
    return (d == 2048 || d == 2560) && (rank == 256 || rank == 320) && n_tokens >= 1 && n_tokens <= 8;
}

// See head_input_kernel: d as airun_hc_mix_takes has it, everything 16-byte
// aligned; q8 holds [n_tokens][4][2 * d] values' blocks.
airun_status airun_head_input(void* q8, const void* e, const void* enorm, const void* h, const void* hnorm,
                              int32_t n_tokens, int32_t d, float eps, int32_t whole, cudaStream_t stream) {
    if (n_tokens <= 0) return AIRUN_OK;
    if (((uintptr_t)e | (uintptr_t)enorm | (uintptr_t)h | (uintptr_t)hnorm) & 15 || (d != 2048 && d != 2560))
        return (airun_status)cudaErrorInvalidValue;
    const int blocks = n_tokens * (1 + MIX_STREAMS);
#define INPUT(T) head_input_kernel<2, T><<<blocks, T, 0, stream>>>((block_q8a*)q8, (const float*)e, (const float*)enorm, \
        (const float*)h, (const float*)hnorm, n_tokens, d, eps, whole)
    if (d == 2048) INPUT(256); else INPUT(320);
#undef INPUT
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_hc_mix(void* x, const void* b, const void* const* more, const void* was, void* parts, void* xn,
                          void* q8, void* lo, void* out, const void* gamma, const void* inject, const void* down,
                          const void* up, int32_t d, int32_t rank, int32_t n_tokens, float eps, cudaStream_t stream) {
    if (!airun_hc_mix_takes(d, rank, n_tokens)) return (airun_status)cudaErrorInvalidValue;
    const uintptr_t al = (uintptr_t)x | (uintptr_t)b | (uintptr_t)more[0] | (uintptr_t)more[1] | (uintptr_t)more[2]
        | (uintptr_t)xn | (uintptr_t)gamma | (uintptr_t)inject;
    if ((al & 15) != 0 || (b && was == parts)) return (airun_status)cudaErrorInvalidValue;
#define NORM(T) hc_mix_norm_kernel<2, T><<<n_tokens * MIX_STREAMS, T, 0, stream>>>( \
        (float*)x, (const float*)b, (const float*)more[0], (const float*)more[1], (const float*)more[2], \
        (const float*)was, (float*)xn, (block_q8a*)q8, (float*)parts, (const float*)gamma, (const uint16_t*)inject, d, eps)
    if (d == 2048) NORM(256); else NORM(320);
#undef NORM
    const size_t down_bytes = (size_t)d * MIX_STREAMS / 32 * sizeof(block_q8_0), up_bytes = (size_t)rank / 32 * sizeof(block_q8_0);
    const int rows = down_rows(rank), nt = n_tokens == 1 ? 1 : n_tokens == 2 ? 2 : n_tokens <= 4 ? 4 : 8;
#define DOWN(NT, T, R) hc_mix_down_kernel<NT, T, R><<<(rank + R - 1) / R, T, 0, stream>>>((float*)lo, \
        (const block_q8a*)q8, (const uint8_t*)down, down_bytes, rank, n_tokens)
#define DOWN_R(NT, T) if (rows == 4) DOWN(NT, T, 4); else if (rows == 5) DOWN(NT, T, 5); else DOWN(NT, T, 8);
#define DOWN_T(T) if (nt == 1) { DOWN_R(1, T) } else if (nt == 2) { DOWN_R(2, T) } else if (nt == 4) { DOWN_R(4, T) } else { DOWN_R(8, T) }
    if (d == 2048) { DOWN_T(256) } else { DOWN_T(320) }
#undef DOWN_T
#undef DOWN_R
#undef DOWN
#define UP(NT, M) hc_mix_up_kernel<NT, M><<<d / 32, 256, 0, stream>>>((float*)out, (block_q8a*)q8, (const float*)xn, \
        (const float*)lo, (const uint8_t*)up, up_bytes, n_tokens, d)
#define UP_M(NT) if (rank == 256) UP(NT, 4); else UP(NT, 5);
    if (nt == 1) { UP_M(1) } else if (nt == 2) { UP_M(2) } else if (nt == 4) { UP_M(4) } else { UP_M(8) }
#undef UP_M
#undef UP
    AIRUN_CHECK_LAUNCH();
}

} // extern "C"

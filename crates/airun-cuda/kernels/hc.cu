// Hyper-connections and per-layer n-gram embeddings (qwen4exp).
//
// The residual is `hc` parallel streams of width d, laid out [token][stream][d].
// A mix reads them through a grouped RMSNorm (one norm per stream, one gamma per
// stream) and averages them under a sigmoid gate into the block's input; a
// combine adds the block's output back into every stream under a per-stream
// weight. The arithmetic follows llama.cpp's qwen4exp graph
// (build_hc_mix / build_hc_combine / build_ple), op for op.

#include "airun.cuh"
#include "vecdotq.cuh"

// RMSNorm of every d-wide row; row r scales by gamma (r % group) of `w`.
__global__ void rmsnorm_grouped_kernel(
    float* __restrict__ out, const float* __restrict__ x, const float* __restrict__ w,
    const int d, const int group, const float eps) {
    AIRUN_PDL_WAIT();
    __shared__ float red[32];
    __shared__ float inv;
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * d;
    float* o = out + (size_t)row * d;
    const float* g = w + (size_t)(row % group) * d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) ss = fmaf(xr[i], xr[i], ss);
    ss = block_reduce_sum(ss, red);
    if (threadIdx.x == 0) inv = rsqrtf(ss / (float)d + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += blockDim.x) o[i] = xr[i] * inv * g[i];
}

// rmsnorm_grouped_kernel for rows of V * T float4 on 16-byte boundaries, in
// blocks of T threads (whole warps):
// a thread keeps its V float4 in registers from the sum of squares to the
// scaling, so the row is read once, in wide loads. A decode step has only
// `group` rows (a block each), so the loads' latency is the kernel: the
// scalar one took ~4.4 us for Qwen4's 4 x 2048 on a 5060 Ti, twice a layer.
// `out` may be `x`.
template <int V, int T>
__global__ __launch_bounds__(T) void rmsnorm_grouped_vec_kernel(
    float* out, const float* x, const float* __restrict__ w, const int d, const int group, const float eps) {
    AIRUN_PDL_WAIT();
    __shared__ float red[32];
    __shared__ float inv;
    const int row = blockIdx.x;
    const float4* xr = (const float4*)(x + (size_t)row * d);
    float4* o = (float4*)(out + (size_t)row * d);
    const float4* g = (const float4*)(w + (size_t)(row % group) * d);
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
    ss = block_reduce_sum(ss, red);
    if (threadIdx.x == 0) inv = rsqrtf(ss / (float)d + eps);
    __syncthreads();
    const float s = inv;
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const float4 gg = g[threadIdx.x + j * T];
        o[threadIdx.x + j * T] = make_float4(v[j].x * s * gg.x, v[j].y * s * gg.y, v[j].z * s * gg.z,
                                               v[j].w * s * gg.w);
    }
}

// out[t][i] = mean over streams of xn * sigmoid(gate).
__global__ void hc_pre_kernel(
    float* __restrict__ out, const float* __restrict__ xn, const float* __restrict__ gate,
    const int n_tokens, const int hc, const int d) {
    AIRUN_PDL_WAIT();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * d) return;
    const int t = idx / d, i = idx % d;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t at = ((size_t)t * hc + c) * d + i;
        acc += xn[at] * (1.0f / (1.0f + __expf(-gate[at])));
    }
    out[idx] = acc * (1.0f / (float)hc);
}

__global__ void silu_scale_kernel(float* __restrict__ x, const int n, const float scale) {
    AIRUN_PDL_WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i] * scale;
    x[i] = v / (1.0f + __expf(-v));
}

// x[t][c][i] += b[t][i] * 2 sigmoid(inject[t][c] / hc): a zero injection is a
// plain residual add into every stream.
__global__ void hc_post_kernel(
    float* __restrict__ x, const float* __restrict__ b, const float* __restrict__ inject,
    const int n_tokens, const int hc, const int d) {
    AIRUN_PDL_WAIT();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_tokens * hc * d) return;
    const int i = idx % d;
    const size_t tc = idx / d;
    const int t = (int)(tc / hc);
    const float w = 2.0f / (1.0f + __expf(-inject[tc] / (float)hc));
    x[idx] += b[(size_t)t * d + i] * w;
}

// The same with the block's output in halves, each row of them over its scale
// (pool_pack_kernel in pool.cu).
__global__ void hc_post_half_kernel(
    float* __restrict__ x, const half* __restrict__ b, const float* __restrict__ scales,
    const float* __restrict__ inject, const int n_tokens, const int hc, const int d) {
    AIRUN_PDL_WAIT();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_tokens * hc * d) return;
    const int i = idx % d;
    const size_t tc = idx / d;
    const int t = (int)(tc / hc);
    const float w = 2.0f / (1.0f + __expf(-inject[tc] / (float)hc));
    x[idx] += __half2float(b[(size_t)t * d + i]) * scales[t] * w;
}

// One block per (token, stream): s = <key, query> / sqrt(d), the gate is
// sigmoid(sign(s) sqrt(max(|s|, 1e-6))), and the stream's row of `gated` is
// the token's value times it.
__global__ void ple_gate_kernel(
    float* __restrict__ gated, const float* __restrict__ key, const float* __restrict__ query,
    const float* __restrict__ value, const int hc, const int d) {
    AIRUN_PDL_WAIT();
    __shared__ float red[32];
    __shared__ float g_sh;
    const int tc = blockIdx.x;
    const int t = tc / hc;
    const float* k = key + (size_t)tc * d;
    const float* q = query + (size_t)tc * d;
    float s = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) s = fmaf(k[i], q[i], s);
    s = block_reduce_sum(s, red);
    if (threadIdx.x == 0) {
        s *= rsqrtf((float)d);
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sg = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        g_sh = 1.0f / (1.0f + __expf(-sg * mag));
    }
    __syncthreads();
    const float g = g_sh;
    const float* v = value + (size_t)t * d;
    float* o = gated + (size_t)tc * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) o[i] = v[i] * g;
}

// The PLE's depthwise causal convolution, dilated: tap k of channel c reads
// (K-1-k)*dil tokens back, reaching into `hist` (the last (K-1)*dil normalized
// rows of earlier batches) before the batch starts. x += gated + silu(conv).
__device__ __forceinline__ float ple_at(const float* xn, const float* hist, int j, int c, int ch, int H) {
    return j >= 0 ? xn[(size_t)j * ch + c] : hist[(size_t)(H + j) * ch + c];
}

__global__ void ple_conv_kernel(
    float* __restrict__ x, const float* __restrict__ gated, const float* __restrict__ xn,
    const float* __restrict__ hist, const float* __restrict__ w,
    const int n_tokens, const int ch, const int K, const int dil) {
    AIRUN_PDL_WAIT();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_tokens * ch) return;
    const int c = idx % ch;
    const int t = (int)(idx / ch);
    const int H = (K - 1) * dil;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += ple_at(xn, hist, t - (K - 1 - k) * dil, c, ch, H) * w[(size_t)c * K + k];
    x[idx] += gated[idx] + acc / (1.0f + __expf(-acc));
}

// The history after the batch: rows n-H .. n-1 of [hist | xn].
__global__ void ple_hist_kernel(
    float* __restrict__ out, const float* __restrict__ xn, const float* __restrict__ hist,
    const int n_tokens, const int ch, const int H) {
    AIRUN_PDL_WAIT();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)H * ch) return;
    const int c = idx % ch;
    const int r = (int)(idx / ch);
    out[idx] = ple_at(xn, hist, n_tokens - H + r, c, ch, H);
}

// The residual starts as hc copies of the embedding.
__global__ void hc_expand_kernel(float* __restrict__ x, const float* __restrict__ e, const int n_tokens,
                                 const int hc, const int d) {
    AIRUN_PDL_WAIT();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_tokens * hc * d) return;
    x[idx] = e[(idx / ((size_t)hc * d)) * d + idx % d];
}

// ---------------------------------------------------------------------------
// A mix of a few tokens (decode, MTP verify) in fewer launches. Every one of
// the ~2000 kernels of a Qwen4-35B-A3B verify costs its launch and the wait
// for the kernel before it, about a microsecond on top of its work, and a mix
// ran eight: the norm, a quantize, the low-rank down, the four-row inject
// matvec over K = hc * d, the SwiGLU-like scale, a second quantize, the up
// and hc_pre. The fused forms below leave five: the norm (with the first
// quantize and the inject), the down, the scale (with the second quantize),
// the up and hc_pre.
// ---------------------------------------------------------------------------

// Q8 activation blocks of 8 consecutive lanes' float4 (32 values), with
// quantize_q8a_kernel's arithmetic: the matvec reads the same blocks either
// way. All 32 lanes of the warp must call it.
__device__ __forceinline__ void q8a_store_float4(block_q8a* blk, const float4 v) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float dq = amax / 127.0f;
    const float id = dq > 0.0f ? 1.0f / dq : 0.0f;
    const int q0 = __float2int_rn(v.x * id), q1 = __float2int_rn(v.y * id);
    const int q2 = __float2int_rn(v.z * id), q3 = __float2int_rn(v.w * id);
    int sum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const int lane8 = threadIdx.x & 7;
    ((uint32_t*)blk->qs)[lane8] = (uint32_t)(q0 & 0xff) | ((uint32_t)(q1 & 0xff) << 8)
        | ((uint32_t)(q2 & 0xff) << 16) | ((uint32_t)(q3 & 0xff) << 24);
    if (lane8 == 0) blk->ds = __floats2half2_rn(dq, dq * (float)sum);
}

__device__ __forceinline__ float bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }

// rmsnorm_grouped_vec_kernel and what a mix does next with its rows, in one
// launch. q8 (or null): the normalized rows as Q8 activation blocks for the
// down projection. parts (or null): this stream's share of the inject matvec,
// parts[row][j] = sum over the row's d columns of inject[j][c * d + i] * xn[i]
// (inject BF16, [group][group * d], c = row % group), which hc_post_parts_kernel
// adds over the streams in a fixed order. group <= 4.
template <int V, int T>
__global__ __launch_bounds__(T) void rmsnorm_grouped_fused_kernel(
    float* __restrict__ out, block_q8a* __restrict__ q8, float* __restrict__ parts,
    const float* __restrict__ x, const float* __restrict__ w, const uint16_t* __restrict__ inject,
    const int d, const int group, const float eps) {
    AIRUN_PDL_WAIT();
    __shared__ float red[32];
    __shared__ float inv;
    __shared__ float pred[T / 32][4];
    const int row = blockIdx.x;
    const int c = row % group;
    const float4* xr = (const float4*)(x + (size_t)row * d);
    float4* o = (float4*)(out + (size_t)row * d);
    const float4* g = (const float4*)(w + (size_t)c * d);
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
    ss = block_reduce_sum(ss, red);
    if (threadIdx.x == 0) inv = rsqrtf(ss / (float)d + eps);
    __syncthreads();
    const float s = inv;
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const float4 gg = g[threadIdx.x + j * T];
        v[j] = make_float4(v[j].x * s * gg.x, v[j].y * s * gg.y, v[j].z * s * gg.z, v[j].w * s * gg.w);
        o[threadIdx.x + j * T] = v[j];
    }
    if (q8 != nullptr) {
#pragma unroll
        for (int j = 0; j < V; ++j)
            q8a_store_float4(q8 + ((size_t)row * d + 4 * (threadIdx.x + j * T)) / 32, v[j]);
    }
    if (parts != nullptr) {
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const size_t kw = (size_t)group * d;
#pragma unroll
        for (int j = 0; j < V; ++j) {
            const size_t e = (size_t)c * d + 4 * (threadIdx.x + j * T);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r >= group) break;
                const uint2 u = *(const uint2*)(inject + r * kw + e);
                acc[r] = fmaf(bf16_lo(u.x), v[j].x, acc[r]);
                acc[r] = fmaf(bf16_hi(u.x), v[j].y, acc[r]);
                acc[r] = fmaf(bf16_lo(u.y), v[j].z, acc[r]);
                acc[r] = fmaf(bf16_hi(u.y), v[j].w, acc[r]);
            }
        }
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float t = warp_reduce_sum(acc[r]);
            if (lane == 0) pred[warp][r] = t;
        }
        __syncthreads();
        if (threadIdx.x < group) {
            float t = 0.0f;
#pragma unroll
            for (int k = 0; k < T / 32; ++k) t += pred[k][threadIdx.x];
            parts[(size_t)row * group + threadIdx.x] = t;
        }
    }
}

// silu_scale_kernel and, into q8 (or null), quantize_q8a_kernel of its output,
// one warp per 32-value group.
__global__ void silu_scale_q8_kernel(float* __restrict__ x, block_q8a* __restrict__ q8, const int64_t n_groups,
                                     const float scale) {
    AIRUN_PDL_WAIT();
    const int64_t g = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= n_groups) return;   // g is warp-uniform
    float v = x[g * 32 + lane] * scale;
    v = v / (1.0f + __expf(-v));
    x[g * 32 + lane] = v;
    if (q8 == nullptr) return;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float dq = amax / 127.0f;
    const float id = dq > 0.0f ? 1.0f / dq : 0.0f;
    const int qi = __float2int_rn(v * id);
    int sum = qi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    q8[g].qs[lane] = (int8_t)qi;
    if (lane == 0) q8[g].ds = __floats2half2_rn(dq, dq * (float)sum);
}

// hc_post_kernel with the inject logits as rmsnorm_grouped_fused_kernel's
// parts: inject[t][j] = sum over the streams c of parts[t][c][j]. b0 to b2 (or
// null): more of the block's output, added to b.
__global__ void hc_post_parts_kernel(
    float* __restrict__ x, const float* __restrict__ b, const float* __restrict__ parts,
    const int n_tokens, const int hc, const int d, const float* b0, const float* b1, const float* b2) {
    AIRUN_PDL_WAIT();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_tokens * hc * d) return;
    const int i = idx % d;
    const size_t tc = idx / d;
    const int t = (int)(tc / hc), j = (int)(tc % hc);
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += parts[((size_t)t * hc + c) * hc + j];
    const float w = 2.0f / (1.0f + __expf(-s / (float)hc));
    const size_t at = (size_t)t * d + i;
    float v = b[at];
    if (b0) v += b0[at];
    if (b1) v += b1[at];
    if (b2) v += b2[at];
    x[idx] += v * w;
}

static int blocks_for(size_t n, int threads) { return (int)((n + threads - 1) / threads); }

extern "C" {

// The vector norms' block for rows of d floats: V * T float4, T threads. 256
// threads for multiples of 1024, 320 for those of 1280 (Flash-Next's 2560,
// which went without: a mix of eight launches instead of five).
#define FOR_EACH_NORM_SHAPE(X) \
    X(1, 1, 256) X(2, 2, 256) X(3, 3, 256) X(4, 4, 256) X(5, 5, 256) X(6, 6, 256) X(8, 8, 256) \
    X(101, 1, 320) X(102, 2, 320) X(103, 3, 320)
static int norm_shape(int d) { return d % 1024 == 0 ? d / 1024 : d % 1280 == 0 ? 100 + d / 1280 : 0; }

// See rmsnorm_grouped_fused_kernel: rows FOR_EACH_NORM_SHAPE has, 16-byte
// aligned, group <= 4; inject and parts both given or both null.
airun_status airun_rmsnorm_grouped_fused(void* out, void* q8, void* parts, const void* x, const void* w,
                                         const void* inject, int32_t d, int32_t n_rows, int32_t group, float eps,
                                         cudaStream_t stream) {
    if (n_rows <= 0) return AIRUN_OK;
    const uintptr_t al = (uintptr_t)out | (uintptr_t)x | (uintptr_t)w | (uintptr_t)inject;
    if ((al & 15) != 0 || group < 1 || group > 4 || (inject == nullptr) != (parts == nullptr))
        return (airun_status)cudaErrorInvalidValue;
    switch (norm_shape(d)) {
#define FUSED(C, V, T) case C: rmsnorm_grouped_fused_kernel<V, T><<<n_rows, T, 0, stream>>>( \
            (float*)out, (block_q8a*)q8, (float*)parts, (const float*)x, (const float*)w, \
            (const uint16_t*)inject, d, group, eps); break;
        FOR_EACH_NORM_SHAPE(FUSED)
#undef FUSED
        default: return (airun_status)cudaErrorInvalidValue;
    }
    AIRUN_CHECK_LAUNCH();
}

// q8 null: silu_scale. Otherwise n a multiple of 32.
airun_status airun_silu_scale_q8(void* x, void* q8, int32_t n, float scale, cudaStream_t stream) {
    if (n <= 0) return AIRUN_OK;
    if (q8 != nullptr && n % 32 != 0) return (airun_status)cudaErrorInvalidValue;
    if (q8 == nullptr) {
        silu_scale_kernel<<<blocks_for(n, 256), 256, 0, stream>>>((float*)x, n, scale);
    } else {
        silu_scale_q8_kernel<<<blocks_for((size_t)n, 256), 256, 0, stream>>>(
            (float*)x, (block_q8a*)q8, (int64_t)n / 32, scale);
    }
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_hc_post_parts(void* x, const void* b, const void* parts, int32_t n_tokens, int32_t hc,
                                 int32_t d, const void* const* more, cudaStream_t stream) {
    if (n_tokens <= 0) return AIRUN_OK;
    hc_post_parts_kernel<<<blocks_for((size_t)n_tokens * hc * d, 256), 256, 0, stream>>>(
        (float*)x, (const float*)b, (const float*)parts, n_tokens, hc, d, (const float*)more[0],
        (const float*)more[1], (const float*)more[2]);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_rmsnorm_grouped(void* out, const void* x, const void* w, int32_t d, int32_t n_rows,
                                   int32_t group, float eps, cudaStream_t stream) {
    if (n_rows <= 0) return AIRUN_OK;
    const bool vec = ((uintptr_t)out & 15) == 0 && ((uintptr_t)x & 15) == 0 && ((uintptr_t)w & 15) == 0;
    switch (vec ? norm_shape(d) : 0) {
#define VEC(C, V, T) case C: rmsnorm_grouped_vec_kernel<V, T><<<n_rows, T, 0, stream>>>( \
            (float*)out, (const float*)x, (const float*)w, d, group, eps); break;
        FOR_EACH_NORM_SHAPE(VEC)
#undef VEC
        default: {
            // A decode step's few rows the vector kernel does not take get
            // wide blocks: at 256 threads each thread walked a 2560-wide row
            // in 10 steps twice, one load latency after another, 5.4 us a norm
            // where the bytes take well under 1.
            const int threads = n_rows <= 64 ? 1024 : 256;
            rmsnorm_grouped_kernel<<<n_rows, threads, 0, stream>>>((float*)out, (const float*)x, (const float*)w, d,
                                                                   group, eps);
        }
    }
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_hc_pre(void* out, const void* xn, const void* gate, int32_t n_tokens, int32_t hc, int32_t d,
                          cudaStream_t stream) {
    if (n_tokens <= 0) return AIRUN_OK;
    hc_pre_kernel<<<blocks_for((size_t)n_tokens * d, 256), 256, 0, stream>>>(
        (float*)out, (const float*)xn, (const float*)gate, n_tokens, hc, d);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_hc_expand(void* x, const void* e, int32_t n_tokens, int32_t hc, int32_t d,
                             cudaStream_t stream) {
    if (n_tokens <= 0) return AIRUN_OK;
    hc_expand_kernel<<<blocks_for((size_t)n_tokens * hc * d, 256), 256, 0, stream>>>(
        (float*)x, (const float*)e, n_tokens, hc, d);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_silu_scale(void* x, int32_t n, float scale, cudaStream_t stream) {
    if (n <= 0) return AIRUN_OK;
    silu_scale_kernel<<<blocks_for(n, 256), 256, 0, stream>>>((float*)x, n, scale);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_hc_post_half(void* x, const void* b, const void* scales, const void* inject, int32_t n_tokens,
                                int32_t hc, int32_t d, cudaStream_t stream) {
    if (n_tokens <= 0) return AIRUN_OK;
    hc_post_half_kernel<<<blocks_for((size_t)n_tokens * hc * d, 256), 256, 0, stream>>>(
        (float*)x, (const half*)b, (const float*)scales, (const float*)inject, n_tokens, hc, d);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_hc_post(void* x, const void* b, const void* inject, int32_t n_tokens, int32_t hc, int32_t d,
                           cudaStream_t stream) {
    if (n_tokens <= 0) return AIRUN_OK;
    hc_post_kernel<<<blocks_for((size_t)n_tokens * hc * d, 256), 256, 0, stream>>>(
        (float*)x, (const float*)b, (const float*)inject, n_tokens, hc, d);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_ple_gate(void* gated, const void* key, const void* query, const void* value,
                            int32_t n_tokens, int32_t hc, int32_t d, cudaStream_t stream) {
    if (n_tokens <= 0) return AIRUN_OK;
    ple_gate_kernel<<<n_tokens * hc, 256, 0, stream>>>(
        (float*)gated, (const float*)key, (const float*)query, (const float*)value, hc, d);
    AIRUN_CHECK_LAUNCH();
}

// `hist` is updated in place through `scratch` (H * ch floats).
// advance == 0 leaves hist as it was (a speculative verify: the commit
// advances it over the accepted rows alone, airun_ple_hist_advance).
airun_status airun_ple_conv(void* x, const void* gated, const void* xn, void* hist, void* scratch, const void* w,
                            int32_t n_tokens, int32_t ch, int32_t kernel, int32_t dil, int32_t advance,
                            cudaStream_t stream) {
    if (n_tokens <= 0) return AIRUN_OK;
    const int H = (kernel - 1) * dil;
    ple_conv_kernel<<<blocks_for((size_t)n_tokens * ch, 256), 256, 0, stream>>>(
        (float*)x, (const float*)gated, (const float*)xn, (const float*)hist, (const float*)w,
        n_tokens, ch, kernel, dil);
    if (H > 0 && advance) {
        ple_hist_kernel<<<blocks_for((size_t)H * ch, 256), 256, 0, stream>>>(
            (float*)scratch, (const float*)xn, (const float*)hist, n_tokens, ch, H);
        cudaMemcpyAsync(hist, scratch, (size_t)H * ch * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }
    AIRUN_CHECK_LAUNCH();
}

// hist = the last (kernel-1)*dil rows of [hist | xn[0..n_tokens)].
airun_status airun_ple_hist_advance(const void* xn, void* hist, void* scratch, int32_t n_tokens, int32_t ch,
                                    int32_t kernel, int32_t dil, cudaStream_t stream) {
    const int H = (kernel - 1) * dil;
    if (n_tokens <= 0 || H <= 0) return AIRUN_OK;
    ple_hist_kernel<<<blocks_for((size_t)H * ch, 256), 256, 0, stream>>>(
        (float*)scratch, (const float*)xn, (const float*)hist, n_tokens, ch, H);
    cudaMemcpyAsync(hist, scratch, (size_t)H * ch * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    AIRUN_CHECK_LAUNCH();
}

} // extern "C"

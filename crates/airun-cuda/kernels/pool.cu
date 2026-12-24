// A pool of experts on another GPU (airun-core/src/expert_pool.rs).
//
// One GPU, the home, runs every layer. Another holds some of every layer's
// experts and computes the pairs a pass routes to them while the home computes
// the rest; the home adds the two up. Prompt batches trade their rows by
// asynchronous copies through pinned memory. A pass of a few tokens talks
// through a mailbox in mapped host memory instead: the pool's whole pass is
// queued at once, and each layer's kernels wait there for the home's rows, as
// the home's do for the answer, so a layer costs a few microseconds of waiting
// and no round trip to the host.

#include "dequant.cuh"
#include "vecdotq.cuh"
#include "lines.cuh"
#include "moe_few.cuh"

#ifndef AIRUN_ERR_BAD_ARG
#define AIRUN_ERR_BAD_ARG 1   // cudaErrorInvalidValue
#endif

// Pool, beside a pass's other kernels: keeps the link to host memory in use
// until pool_done_kernel. One that is idle for some microseconds goes to sleep
// (PCIe's L0s and L1) and takes about ten to wake up, with the first lines of
// an answer waiting: every layer's experts are computed that long. One thread,
// nearly always waiting for a read: of the request whose rows are there, which
// it passes on. pass: passes begun, passes done, that request.
//
// Only the time it gives itself ends it if the pass cannot start beside it,
// which nothing promises.
#define AWAKE_NS 50000000ull
__global__ void pool_awake_kernel(volatile unsigned int* pass, const volatile uint8_t* mbox) {
    AIRUN_PDL_WAIT();
    const unsigned long long t0 = now_ns();
    const unsigned int mine = pass[0] + 1;
    pass[0] = mine;
    unsigned int seen = 0;
    for (int i = 1; pass[1] != mine; ++i) {
        const unsigned int rowed = *(const volatile unsigned int*)(mbox + POOL_ROWED);
        if (rowed != seen) pass[2] = seen = rowed;
        if (i % 64 == 0 && (*(const volatile unsigned int*)(mbox + POOL_STOP) & POOL_LOST || now_ns() - t0 > AWAKE_NS)) break;
    }
}

__global__ void pool_done_kernel(volatile unsigned int* pass) {
    AIRUN_PDL_WAIT();
    pass[1] = pass[1] + 1;
}

// Home: a layer's routed ids, their weights and the rows (quantized as the
// expert kernels read them) into the mailbox. One block.
__global__ void pool_post_kernel(const int32_t* __restrict__ ids, const float* __restrict__ weights,
                                 const block_q8a* __restrict__ rows, const int pairs, const size_t row_bytes,
                                 unsigned int* __restrict__ seq, uint8_t* __restrict__ mbox) {
    AIRUN_PDL_WAIT();
    int32_t* oi = (int32_t*)(mbox + POOL_IDS);
    float* ow = (float*)(mbox + POOL_WEIGHTS);
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) { oi[i] = ids[i]; ow[i] = weights[i]; }
    const uint4* r = (const uint4*)rows;
    uint4* o = (uint4*)(mbox + POOL_ROWS);
    for (size_t i = threadIdx.x; i < row_bytes / 16; i += blockDim.x) o[i] = r[i];
    // Every thread's stores reach host memory before the number does.
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int s = *seq + 1;
        seq[0] = seq[1] = s;   // moe_few.cu sends rows and ids apart
        *(volatile unsigned int*)(mbox + POOL_SEQ) = s;
    }
}

// Pool: waits for the next request and takes it into VRAM; `sidx` marks the
// pairs whose expert is held here (-1: compute, -2: skip), all of them skipped
// when no request came. One block.
__global__ void pool_take_kernel(unsigned int* __restrict__ seq, uint8_t* __restrict__ mbox,
                                 const uint8_t* __restrict__ resident, int32_t* __restrict__ ids,
                                 float* __restrict__ weights, int32_t* __restrict__ sidx, block_q8a* __restrict__ rows,
                                 const int pairs, const size_t row_bytes) {
    AIRUN_PDL_WAIT();
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const unsigned int s = *seq + 1;
        *seq = s;
        ok = pool_wait(mbox, POOL_SEQ, s, POOL_NO_ROWS);
        __threadfence_system();
    }
    __syncthreads();
    // __ldcv: fetched again, never a cached line of an earlier request.
    const int32_t* ii = (const int32_t*)(mbox + POOL_IDS);
    const float* iw = (const float*)(mbox + POOL_WEIGHTS);
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        const int e = ok ? __ldcv(ii + i) : 0;
        ids[i] = e;
        weights[i] = ok ? __ldcv(iw + i) : 0.0f;
        sidx[i] = ok && resident[e] == 1 ? -1 : -2;
    }
    if (!ok) return;
    const uint4* r = (const uint4*)(mbox + POOL_ROWS);
    uint4* o = (uint4*)rows;
    const size_t n = row_bytes / 16, step = blockDim.x;
    for (size_t i = threadIdx.x; i < n; i += 4 * step) {
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) if (i + u * step < n) v[u] = __ldcv(r + i + u * step);
#pragma unroll
        for (int u = 0; u < 4; ++u) if (i + u * step < n) o[i + u * step] = v[u];
    }
}

// Pool: the sums `y` into the mailbox as halves, each row scaled to use their
// range, and zeroes them for the next layer. One block, whole warps.
__global__ void pool_put_kernel(float* __restrict__ y, const int n_tokens, const int n_embd,
                                const unsigned int* __restrict__ seq, uint8_t* __restrict__ mbox, const size_t row_bytes) {
    AIRUN_PDL_WAIT();
    __shared__ float top[POOL_TOKENS][32];   // per warp
    __shared__ float scale[POOL_TOKENS];
    const int warps = blockDim.x / 32, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int t = 0; t < n_tokens; ++t) {
        float m = 0.0f;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) m = fmaxf(m, fabsf(y[(size_t)t * n_embd + i]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) top[t][warp] = m;
    }
    __syncthreads();
    if (threadIdx.x < n_tokens) {
        float m = 0.0f;
        for (int w = 0; w < warps; ++w) m = fmaxf(m, top[threadIdx.x][w]);
        const float s = m > 0.0f ? m / 32768.0f : 1.0f;
        scale[threadIdx.x] = s;
        ((volatile float*)(mbox + POOL_SCALES))[threadIdx.x] = s;
    }
    __syncthreads();
    // Eight halves a store.
    uint4* out = (uint4*)(mbox + POOL_ROWS + row_bytes);
    const int per = n_embd / 8;
    for (int i = threadIdx.x; i < n_tokens * per; i += blockDim.x) {
        const float is = 1.0f / scale[i / per];
        float* v = y + (size_t)i * 8;
        half h[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { h[j] = __float2half_rn(v[j] * is); v[j] = 0.0f; }
        out[i] = *(const uint4*)h;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned int*)(mbox + POOL_DONE) = *seq;
}

// Home: waits for the answer to the last request and adds it to `y`. One block.
__global__ void pool_add_kernel(float* __restrict__ y, const int n_tokens, const int n_embd,
                                const unsigned int* __restrict__ seq, uint8_t* __restrict__ mbox, const size_t row_bytes) {
    AIRUN_PDL_WAIT();
    __shared__ int ok;
    __shared__ float scale[POOL_TOKENS];
    if (threadIdx.x == 0) {
        ok = pool_wait(mbox, POOL_DONE, *seq, POOL_NO_ANSWER);
        __threadfence_system();
    }
    __syncthreads();
    if (!ok) return;
    if (threadIdx.x < n_tokens) scale[threadIdx.x] = __ldcv((const float*)(mbox + POOL_SCALES) + threadIdx.x);
    __syncthreads();
    const uint4* in = (const uint4*)(mbox + POOL_ROWS + row_bytes);
    const int per = n_embd / 8, n = n_tokens * per, step = blockDim.x;
    for (int i = threadIdx.x; i < n; i += 4 * step) {
        uint4 r[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) if (i + u * step < n) r[u] = __ldcv(in + i + u * step);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c = i + u * step;
            if (c >= n) continue;
            const float s = scale[c / per];
            const half* h = (const half*)&r[u];
            float* v = y + (size_t)c * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] += __half2float(h[j]) * s;
        }
    }
}

// Prompt batches. A pair computed on the other GPU (its expert's residency is
// `away`) weighs nothing in the sums of this one.
__global__ void pool_mask_kernel(const int32_t* __restrict__ ids, float* __restrict__ weights,
                                 const uint8_t* __restrict__ resident, const int away, const int n) {
    AIRUN_PDL_WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && resident[ids[i]] == away) weights[i] = 0.0f;
}

// One row a block: halves scaled to their range, and back.
__global__ void pool_pack_kernel(const float* __restrict__ y, half* __restrict__ out, float* __restrict__ scales,
                                 const int n_embd) {
    AIRUN_PDL_WAIT();
    __shared__ float top[8];
    const float* row = y + (size_t)blockIdx.x * n_embd;
    float m = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) m = fmaxf(m, fabsf(row[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (threadIdx.x % 32 == 0) top[threadIdx.x / 32] = m;
    __syncthreads();
    m = 0.0f;
    for (int w = 0; w < (int)blockDim.x / 32; ++w) m = fmaxf(m, top[w]);
    const float s = m > 0.0f ? m / 32768.0f : 1.0f, is = 1.0f / s;
    if (threadIdx.x == 0) scales[blockIdx.x] = s;
    half* o = out + (size_t)blockIdx.x * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) o[i] = __float2half_rn(row[i] * is);
}

__global__ void pool_unpack_kernel(float* __restrict__ y, const half* __restrict__ in, const float* __restrict__ scales,
                                   const int n_embd) {
    AIRUN_PDL_WAIT();
    const float s = scales[blockIdx.x];
    float* row = y + (size_t)blockIdx.x * n_embd;
    const half* h = in + (size_t)blockIdx.x * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) row[i] += __half2float(h[i]) * s;
}

extern "C" {

static bool pool_shape_ok(int32_t n_tokens, int32_t top_k, int32_t n_embd) {
    return n_tokens > 0 && n_tokens <= POOL_TOKENS && n_tokens * top_k <= POOL_PAIRS && n_embd % 32 == 0;
}

// Bytes of a pass's quantized rows in the mailbox, a multiple of 16 and at
// least what they take: the rows' buffers are that long on both sides.
static size_t pool_row_bytes(int32_t n_tokens, int32_t n_embd) {
    return ((size_t)n_tokens * n_embd / 32 * sizeof(block_q8a) + 15) & ~(size_t)15;
}

uint64_t airun_pool_mailbox_bytes(int32_t n_embd) {
    return pool_lines_from(n_embd) + line_area(MOE_FEW_TOKENS + 1, n_embd);
}

airun_status airun_pool_awake(void* pass, const void* mbox, cudaStream_t stream) {
    pool_awake_kernel<<<1, 1, 0, stream>>>((unsigned int*)pass, (const uint8_t*)mbox);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_pool_done(void* pass, cudaStream_t stream) {
    pool_done_kernel<<<1, 1, 0, stream>>>((unsigned int*)pass);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_pool_post(const void* ids, const void* weights, const void* rows, int32_t n_tokens, int32_t top_k,
                             int32_t n_embd, void* seq, void* mbox, cudaStream_t stream) {
    if (!pool_shape_ok(n_tokens, top_k, n_embd)) return AIRUN_ERR_BAD_ARG;
    pool_post_kernel<<<1, 256, 0, stream>>>((const int32_t*)ids, (const float*)weights, (const block_q8a*)rows,
        n_tokens * top_k, pool_row_bytes(n_tokens, n_embd), (unsigned int*)seq, (uint8_t*)mbox);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_pool_take(void* seq, void* mbox, const void* resident, void* ids, void* weights, void* sidx,
                             void* rows, int32_t n_tokens, int32_t top_k, int32_t n_embd, cudaStream_t stream) {
    if (!pool_shape_ok(n_tokens, top_k, n_embd)) return AIRUN_ERR_BAD_ARG;
    pool_take_kernel<<<1, 256, 0, stream>>>((unsigned int*)seq, (uint8_t*)mbox, (const uint8_t*)resident,
        (int32_t*)ids, (float*)weights, (int32_t*)sidx, (block_q8a*)rows, n_tokens * top_k,
        pool_row_bytes(n_tokens, n_embd));
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_pool_put(void* y, int32_t n_tokens, int32_t n_embd, const void* seq, void* mbox,
                            cudaStream_t stream) {
    if (!pool_shape_ok(n_tokens, 1, n_embd)) return AIRUN_ERR_BAD_ARG;
    pool_put_kernel<<<1, 512, 0, stream>>>((float*)y, n_tokens, n_embd, (const unsigned int*)seq, (uint8_t*)mbox,
                                           pool_row_bytes(n_tokens, n_embd));
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_pool_add(void* y, int32_t n_tokens, int32_t n_embd, const void* seq, void* mbox,
                            cudaStream_t stream) {
    if (!pool_shape_ok(n_tokens, 1, n_embd)) return AIRUN_ERR_BAD_ARG;
    pool_add_kernel<<<1, 512, 0, stream>>>((float*)y, n_tokens, n_embd, (const unsigned int*)seq, (uint8_t*)mbox,
                                           pool_row_bytes(n_tokens, n_embd));
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_pool_mask(const void* ids, void* weights, const void* resident, int32_t away, int32_t n,
                             cudaStream_t stream) {
    if (n <= 0) return AIRUN_OK;
    pool_mask_kernel<<<(n + 255) / 256, 256, 0, stream>>>((const int32_t*)ids, (float*)weights,
                                                          (const uint8_t*)resident, away, n);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_pool_pack(const void* y, void* out, void* scales, int32_t n_tokens, int32_t n_embd,
                             cudaStream_t stream) {
    if (n_tokens <= 0) return AIRUN_OK;
    pool_pack_kernel<<<n_tokens, 256, 0, stream>>>((const float*)y, (half*)out, (float*)scales, n_embd);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_pool_unpack(void* y, const void* in, const void* scales, int32_t n_tokens, int32_t n_embd,
                               cudaStream_t stream) {
    if (n_tokens <= 0) return AIRUN_OK;
    pool_unpack_kernel<<<n_tokens, 256, 0, stream>>>((float*)y, (const half*)in, (const float*)scales, n_embd);
    AIRUN_CHECK_LAUNCH();
}

}  // extern "C"

// A verify's last rows on their way from the GPU that runs the layers to the
// one that drafts (airun-core/src/head_share.rs), and the n-gram block's rows
// and products to and from that one (ple_share.rs), through mapped host memory.
//
// Each part ends with a mark, its verify's number, which the receiver's kernel
// waits for, queued long before: an event between two GPUs goes through the
// driver, and took 20-40 us of a verify's end to be noticed.

#include "mailbox.cuh"

// Waits until `word` is `want`, a number of `what`. False when a side gave up,
// or this one just did.
__device__ inline bool relay_wait(const volatile unsigned int* word, const unsigned int want, volatile unsigned int* stop,
                                  const unsigned int what) {
    const unsigned long long t0 = now_ns();
    for (int i = 0; *word != want; ++i) if ((i & 63) == 63 && !pool_hopes(stop, t0, POOL_NO(what, want))) return false;
    return true;
}

// Sender: `n` 16-byte units as they are, then the mark. One block.
__global__ void relay_post_kernel(uint4* __restrict__ host, const uint4* __restrict__ rows, const int n,
                                  unsigned int* __restrict__ seq, unsigned int* __restrict__ mark) {
    AIRUN_PDL_WAIT();
    for (int i = threadIdx.x; i < n; i += blockDim.x) host[i] = rows[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned int*)mark = ++*seq;
}

// `n` units of host memory, by a block. __ldcv: fetched again, never a cached
// line of an earlier verify.
__device__ __forceinline__ void relay_read(uint4* __restrict__ rows, const uint4* __restrict__ host, const int n) {
    const int step = blockDim.x;
    for (int i = threadIdx.x; i < n; i += 4 * step) {
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) if (i + u * step < n) v[u] = __ldcv(host + i + u * step);
#pragma unroll
        for (int u = 0; u < 4; ++u) if (i + u * step < n) rows[i + u * step] = v[u];
    }
}

// Receiver: waits for the mark, the number in host memory at `number` or, if
// that is null, one more than its last, and takes the units. One block.
__global__ void relay_take_kernel(uint4* __restrict__ rows, const uint4* __restrict__ host, const int n,
                                  unsigned int* __restrict__ seq, const unsigned int* __restrict__ number,
                                  const unsigned int* __restrict__ mark, unsigned int* __restrict__ stop) {
    AIRUN_PDL_WAIT();
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const unsigned int s = number ? *(const volatile unsigned int*)number : ++*seq;
        ok = relay_wait(mark, s, stop, POOL_NO_RELAY);
        __threadfence_system();
    }
    __syncthreads();
    if (ok) relay_read(rows, host, n);
}

// Rows the host writes while this waits: those numbered `number`, once `ready`
// says so too. The next mark of relay_pack_kernel with `seq` is that number.
// One block.
__global__ void relay_fetch_kernel(uint4* __restrict__ rows, const uint4* __restrict__ host, const int n,
                                   unsigned int* __restrict__ seq, const unsigned int* __restrict__ number,
                                   const unsigned int* __restrict__ ready, unsigned int* __restrict__ stop) {
    AIRUN_PDL_WAIT();
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const unsigned int s = *(const volatile unsigned int*)number;
        ok = relay_wait(ready, s, stop, POOL_NO_HOST);
        *seq = s - 1u;
        __threadfence_system();
    }
    __syncthreads();
    if (ok) relay_read(rows, host, n);
}

// Rows of `d` floats as halves scaled to use their range, a scale a row at
// RELAY_SCALES(rows): half the bytes, and finer than what the drafting head's
// quantized products make of its input. A block a row; the last one done marks.
__global__ void relay_pack_kernel(half* __restrict__ host, const float* __restrict__ x, const int d, float* __restrict__ scales,
                                  unsigned int* __restrict__ seq, unsigned int* __restrict__ mark) {
    AIRUN_PDL_WAIT();
    __shared__ float top[32];
    const float* row = x + (size_t)blockIdx.x * d;
    float m = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) m = fmaxf(m, fabsf(row[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (threadIdx.x % 32 == 0) top[threadIdx.x / 32] = m;
    __syncthreads();
    m = 0.0f;
    for (int w = 0; w < (int)blockDim.x / 32; ++w) m = fmaxf(m, top[w]);
    const float s = m > 0.0f ? m / 32768.0f : 1.0f, is = 1.0f / s;
    if (threadIdx.x == 0) scales[blockIdx.x] = s;
    uint4* o = (uint4*)(host + (size_t)blockIdx.x * d);
    for (int i = threadIdx.x; i < d / 8; i += blockDim.x) {
        half h[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) h[j] = __float2half_rn(row[8 * i + j] * is);
        o[i] = *(const uint4*)h;
    }
    __threadfence_system();
    __syncthreads();
    // seq: verifies marked, blocks done.
    if (threadIdx.x == 0 && atomicAdd(seq + 1, 1u) == gridDim.x - 1) {
        seq[1] = 0;
        __threadfence_system();
        *(volatile unsigned int*)mark = ++*seq;
    }
}

__global__ void relay_unpack_kernel(float* __restrict__ x, const half* __restrict__ in, const float* __restrict__ scales,
                                    const int d) {
    AIRUN_PDL_WAIT();
    const float s = scales[blockIdx.x];
    const uint4* h = (const uint4*)(in + (size_t)blockIdx.x * d);
    float* row = x + (size_t)blockIdx.x * d;
    for (int i = threadIdx.x; i < d / 8; i += blockDim.x) {
        const uint4 v = h[i];
#pragma unroll
        for (int j = 0; j < 8; ++j) row[8 * i + j] = __half2float(((const half*)&v)[j]) * s;
    }
}

extern "C" {

// `bytes`: a multiple of 16. seq: a u32 on this GPU, 0 before the first of these; mark: a u32 in mapped host memory.
airun_status airun_relay_post(void* host, const void* rows, uint64_t bytes, void* seq, void* mark, cudaStream_t stream) {
    if (bytes == 0 || bytes % 16 != 0) return (airun_status)cudaErrorInvalidValue;
    relay_post_kernel<<<1, 256, 0, stream>>>((uint4*)host, (const uint4*)rows, (int)(bytes / 16), (unsigned int*)seq,
                                             (unsigned int*)mark);
    AIRUN_CHECK_LAUNCH();
}

// The other side of airun_relay_post and airun_relay_pack; stop: a u32 in mapped host memory, 1 once a side gave up.
airun_status airun_relay_take(void* rows, const void* host, uint64_t bytes, void* seq, const void* mark, void* stop,
                              cudaStream_t stream) {
    if (bytes == 0 || bytes % 16 != 0) return (airun_status)cudaErrorInvalidValue;
    relay_take_kernel<<<1, 256, 0, stream>>>((uint4*)rows, (const uint4*)host, (int)(bytes / 16), (unsigned int*)seq,
                                             nullptr, (const unsigned int*)mark, (unsigned int*)stop);
    AIRUN_CHECK_LAUNCH();
}

// airun_relay_take of the mark that host memory names: number, a u32 there.
airun_status airun_relay_take_numbered(void* rows, const void* host, uint64_t bytes, const void* number, const void* mark,
                                       void* stop, cudaStream_t stream) {
    if (bytes == 0 || bytes % 16 != 0 || !number) return (airun_status)cudaErrorInvalidValue;
    relay_take_kernel<<<1, 256, 0, stream>>>((uint4*)rows, (const uint4*)host, (int)(bytes / 16), nullptr,
                                             (const unsigned int*)number, (const unsigned int*)mark, (unsigned int*)stop);
    AIRUN_CHECK_LAUNCH();
}

// `bytes`: a multiple of 16. seq: airun_relay_pack's, whose next mark is the number.
airun_status airun_relay_fetch(void* rows, const void* host, uint64_t bytes, void* seq, const void* number, const void* ready,
                               void* stop, cudaStream_t stream) {
    if (bytes == 0 || bytes % 16 != 0) return (airun_status)cudaErrorInvalidValue;
    relay_fetch_kernel<<<1, 256, 0, stream>>>((uint4*)rows, (const uint4*)host, (int)(bytes / 16), (unsigned int*)seq,
                                              (const unsigned int*)number, (const unsigned int*)ready, (unsigned int*)stop);
    AIRUN_CHECK_LAUNCH();
}

// `rows` rows of d floats (a multiple of 8) into halves [rows][d], then f32 [rows] scales. seq: two u32 on this GPU.
airun_status airun_relay_pack(void* host, const void* x, int32_t rows, int32_t d, void* seq, void* mark, cudaStream_t stream) {
    if (rows <= 0 || d <= 0 || d % 8 != 0) return (airun_status)cudaErrorInvalidValue;
    half* h = (half*)host;
    relay_pack_kernel<<<rows, 256, 0, stream>>>(h, (const float*)x, d, (float*)(h + (size_t)rows * d), (unsigned int*)seq,
                                                (unsigned int*)mark);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_relay_unpack(void* x, const void* in, int32_t rows, int32_t d, cudaStream_t stream) {
    if (rows <= 0 || d <= 0 || d % 8 != 0) return (airun_status)cudaErrorInvalidValue;
    const half* h = (const half*)in;
    relay_unpack_kernel<<<rows, 256, 0, stream>>>((float*)x, h, (const float*)(h + (size_t)rows * d), d);
    AIRUN_CHECK_LAUNCH();
}

}  // extern "C"

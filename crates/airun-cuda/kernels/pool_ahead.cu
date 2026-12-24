// Experts the GPU with the pool of them reads before it is asked for them
// (airun-core/src/pool_ahead.rs).
//
// Between its answer to one layer and the request of the next that GPU waits
// longer than it computes. The rows it was sent, scored by the next layer's
// router, name most of the experts the next request will: those are read into
// the L2 cache meanwhile, and their products take a fifth less when it comes.
// Nothing is computed from a guess, so what is guessed changes no result.

#include "mailbox.cuh"
#include "moe_few.cuh"

#ifndef AIRUN_ERR_BAD_ARG
#define AIRUN_ERR_BAD_ARG 1   // cudaErrorInvalidValue
#endif

#define GUESS_THREADS 512
#define GUESS_EXPERTS 1024    // most a layer has
#define GUESS_READ 64         // most read ahead

// How many experts a router scores above each, per token: rank[token][expert].
// `codes`: the router's rows as int8, each with a scale, near enough to guess
// by. A block a token.
__global__ void __launch_bounds__(GUESS_THREADS) guess_rank_kernel(
    const block_q8a* __restrict__ rows, const int8_t* __restrict__ codes, const float* __restrict__ scale,
    const int groups, const int n_experts, uint16_t* __restrict__ rank) {
    AIRUN_PDL_WAIT();
    extern __shared__ float mem[];   // a score an expert, the token's scales, its codes
    float* score = mem;
    float* ds = mem + n_experts;
    int* x = (int*)(ds + groups);
    const int i = threadIdx.x, lane = i % 32;
    rows += (size_t)blockIdx.x * groups;
    for (int w = i; w < 8 * groups; w += blockDim.x) x[w] = ((const int*)rows[w / 8].qs)[w % 8];
    for (int g = i; g < groups; g += blockDim.x) ds[g] = __half2float(rows[g].ds.x);
    __syncthreads();
    for (int e = i / 32; e < n_experts; e += blockDim.x / 32) {
        const int2* row = (const int2*)(codes + (size_t)e * groups * 32);
        float s = 0.0f;
        for (int j = lane; j < 4 * groups; j += 32) {
            const int2 c = row[j];
            s += ds[j / 4] * (float)__dp4a(c.x, x[2 * j], __dp4a(c.y, x[2 * j + 1], 0));
        }
        s = warp_reduce_sum(s);
        if (lane == 0) score[e] = s * scale[e];
    }
    __syncthreads();
    for (int e = i; e < n_experts; e += blockDim.x) {
        const float mine = score[e];
        int above = 0;
        for (int j = 0; j < n_experts; ++j) above += score[j] > mine;
        rank[(size_t)blockIdx.x * n_experts + e] = (uint16_t)above;
    }
}

struct GuessFrom {
    const unsigned long long* tab[3];   // where every expert's gate, up and down are
    uint64_t bytes[3];
};

// Reads the `cap` best ranked experts held here (`resident` 1), of those with a
// rank below `ranks` for some token, until the rows of the next request are
// there: `rowed` says whose were seen last (pool_awake_kernel), `seq` is the
// last request taken. Every block makes the same list and reads its part of it.
__global__ void __launch_bounds__(GUESS_THREADS) guess_read_kernel(
    const uint16_t* __restrict__ rank, const uint8_t* __restrict__ resident, const GuessFrom from, const int n_tokens,
    const int n_experts, const int ranks, const int cap, const unsigned int* __restrict__ seq,
    const volatile unsigned int* __restrict__ rowed) {
    AIRUN_PDL_WAIT();
    __shared__ uint32_t key[GUESS_EXPERTS];
    __shared__ unsigned long long at[3][GUESS_READ];
    __shared__ int n, over;
    const int i = threadIdx.x;
    if (i == 0) n = 0;
    for (int e = i; e < n_experts; e += blockDim.x) {
        int best = ranks;
        for (int t = 0; t < n_tokens; ++t) best = min(best, (int)rank[(size_t)t * n_experts + e]);
        key[e] = best < ranks && resident[e] == 1 ? (uint32_t)(best * n_experts + e) : ~0u;
    }
    __syncthreads();
    for (int e = i; e < n_experts; e += blockDim.x) {
        const uint32_t mine = key[e];
        if (mine == ~0u) continue;
        int before = 0;
        for (int j = 0; j < n_experts; ++j) before += key[j] < mine;
        if (before >= cap) continue;
#pragma unroll
        for (int k = 0; k < 3; ++k) at[k][before] = from.tab[k][e];
        atomicAdd(&n, 1);
    }
    __syncthreads();
    // A turn: 32 bytes a thread, a sector each.
    const size_t turn = (size_t)blockDim.x * 32;
    int turns[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) turns[k] = (int)((from.bytes[k] + turn - 1) / turn);
    const int per = turns[0] + turns[1] + turns[2], all = n * per;
    int since = 0;
    for (int c = blockIdx.x; c < all; c += gridDim.x) {
        if (since++ % 4 == 0) {
            __syncthreads();
            if (i == 0) over = *rowed == *seq + 1;
            __syncthreads();
            if (over) return;
        }
        int j = c % per, k = 0;
        while (j >= turns[k]) j -= turns[k++];
        const size_t off = j * turn + (size_t)i * 32;
        if (off < from.bytes[k]) (void)*(const volatile uint32_t*)((at[k][c / per] & ~3ull) + off);
    }
}

extern "C" {

airun_status airun_pool_guess(const void* rows, const void* codes, const void* scale, int32_t n_embd, int32_t n_experts,
                              int32_t n_tokens, void* rank, const void* resident, const void* gate_tab,
                              const void* up_tab, const void* down_tab, uint64_t gate_bytes, uint64_t down_bytes,
                              int32_t ranks, int32_t cap, const void* seq, const void* rowed, cudaStream_t stream) {
    if (n_embd <= 0 || n_embd % 256 || n_experts <= 0 || n_experts > GUESS_EXPERTS || n_tokens < 1
        || n_tokens > MOE_FEW_TOKENS || cap < 1 || cap > GUESS_READ || !gate_bytes || !down_bytes) return AIRUN_ERR_BAD_ARG;
    const int groups = n_embd / 32;
    guess_rank_kernel<<<n_tokens, GUESS_THREADS, (n_experts + 9 * groups) * sizeof(float), stream>>>((const block_q8a*)rows,
        (const int8_t*)codes, (const float*)scale, groups, n_experts, (uint16_t*)rank);
    const GuessFrom from = {{(const unsigned long long*)gate_tab, (const unsigned long long*)up_tab,
                             (const unsigned long long*)down_tab}, {gate_bytes, gate_bytes, down_bytes}};
    guess_read_kernel<<<2 * airun_sm_count(), GUESS_THREADS, 0, stream>>>((const uint16_t*)rank, (const uint8_t*)resident,
        from, n_tokens, n_experts, min(ranks, n_experts), cap, (const unsigned int*)seq, (const unsigned int*)rowed);
    AIRUN_CHECK_LAUNCH();
}

}  // extern "C"

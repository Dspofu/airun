// The MoE step of a pass of a few tokens with experts in several places (see
// moe_few.cuh): this GPU computes the routed experts it holds, the CPU those
// in RAM, another GPU those of its own (pool.cu), all at once.
//
//   beside the router's product   quantize_rows, ahead: the rows go to the
//                                 other two before the ids are known
//   route                         the ids, the requests to the other two and
//                                 the list of the experts held here
//   gate_up, quantize, down       those and the shared expert (another GPU runs
//                                 the same after pool_take_few)
//   beside them                   answers: the sums of the other two as they
//                                 come in; what the CPU does not answer in time
//                                 it computes
//
// The sums meet in whatever adds the feed-forward to the residual
// (hc_post_parts_kernel), or in moe_sum_kernel.

#include "dequant.cuh"
#include "moe_few.cuh"
#include "mailbox.cuh"
#include "lines.cuh"

#ifndef AIRUN_ERR_BAD_ARG
#define AIRUN_ERR_BAD_ARG 1   // cudaErrorInvalidValue
#endif

#define ROUTE_PER_LANE 16      // experts a lane of route_token keeps
#define ROUTE_NEAR (32 * ROUTE_PER_LANE)

// In cpu_seq, beside moe_cpu_post_kernel's: the passes whose rows were sent and
// those whose experts were chosen. Apart, as one may overtake the other; the
// two of the other GPU are in pool_seq, the choice's first.
#define CPU_SENT 6
#define CPU_CHOSEN 7

// Mirrored in airun-cuda/src/hybrid.rs, as MoeAsk below. Null when there
// is none: the pool's counter and mailbox, moves, counts, gse.
struct MoePost {
    const int32_t* ids;            // [n_tokens][top_k]
    const float* weights;
    const uint8_t* resident;       // per expert: 1 here, 0 in RAM, 3 on the other GPU
    const unsigned long long* tab[3];
    MoeMoveLayer* moves;
    unsigned int* counts;
    const float* gse;              // the gate's scale per expert
    MoeWork* here;                 // what this GPU computes
    unsigned int* cpu_seq;         // as moe_cpu_post_kernel's
    uint8_t* cpu_mbox;
    unsigned int* pool_seq;
    uint8_t* pool_mbox;
    int32_t layer, n_tokens, top_k, pad;
};

struct MoeAsk {
    MoePost p;
    // One answer after the other, [2][n_tokens][n_embd]: the CPU's, then the
    // other GPU's when there is one. Zeros where nothing was asked.
    float* far;
    // For the experts of a CPU that is late:
    const block_q8a* xq;           // the rows
    uint64_t row_bytes, down_bytes;
    float sg, su;                  // scales of gate and up
    int32_t n_embd, ff, type, down_type;
};

static __host__ __device__ size_t few_row_bytes(int32_t n_tokens, int32_t n_embd) {   // as pool_row_bytes (pool.cu)
    return ((size_t)n_tokens * n_embd / 32 * sizeof(block_q8a) + 15) & ~(size_t)15;
}

// What a pass can do before its experts are known: its rows go out, floats to
// the CPU and quantized to the other GPU, which starts reading them across its
// slow link. One block.
__global__ void moe_ahead_kernel(const MoePost p, const float* __restrict__ x, const block_q8a* __restrict__ q8,
                                 const int n_embd, const size_t row_bytes) {
    AIRUN_PDL_WAIT();
    const int tid = threadIdx.x;
    const unsigned int sent = p.cpu_seq[CPU_SENT] + 1, pool_sent = p.pool_mbox ? p.pool_seq[1] + 1 : 0;
    // The other GPU's first: it takes longer to fetch them than the router
    // here to say what they are for.
    if (p.pool_mbox) {
        const uint4* r = (const uint4*)q8;
        uint4* o = (uint4*)(p.pool_mbox + POOL_ROWS);
        for (size_t i = tid; i < row_bytes / 16; i += blockDim.x) o[i] = r[i];
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            *(volatile unsigned int*)(p.pool_mbox + POOL_ROWED) = pool_sent;
            p.pool_seq[1] = pool_sent;
        }
    }
    const float4* x4 = (const float4*)x;
    float4* o = (float4*)(p.cpu_mbox + MBOX_X);
    for (int i = tid; i < p.n_tokens * n_embd / 4; i += blockDim.x) o[i] = x4[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile unsigned int*)(p.cpu_mbox + MBOX_ROWED) = sent;
        p.cpu_seq[CPU_SENT] = sent;
    }
}

// Waits for pair `i` of request `seq`. False when either side gave up, or
// this one just did (as pool_wait).
__device__ __forceinline__ bool pool_pair(uint8_t* mbox, const int i, const unsigned int seq, PoolPair& got) {
    const unsigned long long t0 = now_ns();
    for (int k = 0; ; ++k) {
        const uint4 v = __ldcv((const uint4*)(mbox + POOL_IDS) + i);
        if (v.w == pair_mark(seq)) {
            got = *(const PoolPair*)&v;
            return true;
        }
        if ((k & 63) == 63 && !pool_hopes((volatile unsigned int*)(mbox + POOL_STOP), t0, POOL_NO(POOL_NO_IDS, seq))) return false;
    }
}

// A token's top `top_k` experts and their weights (as moe_router_warp_kernel in
// moe.cu), by one warp, into the slots `first` and on. `some`: a place of the
// warp's own for top_k * ROUTE_PER_LANE of them.
//
// The lanes with the top_k greatest maxima hold the top_k greatest of all, none
// of which is less than the least of those maxima: that leaves a dozen or two,
// each ranked by counting the greater ones. Taking the best of all, top_k
// times, was 2 us longer.
struct RouteSome {
    float v;
    int e;
};
__device__ __forceinline__ void route_token(const float* __restrict__ row, const int n_experts, const int top_k,
                                            const int normalize, int32_t* ids, float* weights, const int first,
                                            RouteSome* some) {
    const int lane = threadIdx.x % 32;
    // Scores that are no numbers leave slots without an expert: any, at no weight.
    if (lane < top_k) { ids[first + lane] = lane; weights[first + lane] = 0.0f; }
    float v[ROUTE_PER_LANE], top = -INFINITY;
#pragma unroll
    for (int i = 0; i < ROUTE_PER_LANE; ++i) {
        v[i] = i * 32 + lane < n_experts ? row[i * 32 + lane] : -INFINITY;
        top = fmaxf(top, v[i]);
    }
    int above = 0;
#pragma unroll
    for (int o = 1; o < 32; ++o) {
        const float t = __shfl_xor_sync(0xffffffffu, top, o);
        above += t > top || (t == top && (lane ^ o) < lane);
    }
    const float best = __shfl_sync(0xffffffffu, top, __ffs(__ballot_sync(0xffffffffu, above == 0)) - 1);
    const float least = __shfl_sync(0xffffffffu, top, __ffs(__ballot_sync(0xffffffffu, above == top_k - 1)) - 1);
    unsigned int mine = 0;
#pragma unroll
    for (int i = 0; i < ROUTE_PER_LANE; ++i)
        mine |= (unsigned int)(above < top_k && v[i] >= least && i * 32 + lane < n_experts) << i;
    int end = __popc(mine);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, end, o);
        if (lane >= o) end += t;
    }
    const int n = __shfl_sync(0xffffffffu, end, 31);
    int at = end - __popc(mine);
#pragma unroll
    for (int i = 0; i < ROUTE_PER_LANE; ++i)
        if ((mine >> i) & 1u) some[at++] = {v[i], i * 32 + lane};
    __syncwarp();
    for (int c = lane; c < ((n + 31) & ~31); c += 32) {
        if (c >= n) break;
        const RouteSome s = some[c];
        int rank = 0;
        for (int j = 0; j < n; ++j) rank += some[j].v > s.v || (some[j].v == s.v && some[j].e < s.e);
        if (rank < top_k) { ids[first + rank] = s.e; weights[first + rank] = __expf(s.v - best); }
    }
    __syncwarp();
    // The softmax over all of them; what the ones left out add to its sum
    // goes away when the picked ones' weights are to add up to 1.
    float sum = lane < top_k ? weights[first + lane] : 0.0f;
    if (!normalize) {
        sum = 0.0f;
#pragma unroll
        for (int i = 0; i < ROUTE_PER_LANE; ++i) sum += __expf(v[i] - best);
    }
    sum = warp_reduce_sum(sum);
    if (lane < top_k && sum > 0.0f) weights[first + lane] *= 1.0f / sum;
}

// Each slot's expert, who computes it (1 this GPU, 0 the CPU, 3 the other GPU)
// and the requests to the other two. With `logits` ([n_tokens][n_experts]) the
// ids and weights are chosen here, else they are there already. Then lists the
// experts this GPU computes and counts the routed ids (as in
// moe_stage_plan_kernel). One block of at least MOE_FEW_SLOTS threads.
//
// All three wait for this. What it needs beside the scores it fetches while the
// router's product still computes them, and nothing it sends waits for a fence.
__global__ void moe_route_few_kernel(const MoePost p, const float* __restrict__ logits, const int n_experts,
                                     const int normalize) {
    __shared__ int32_t expert[MOE_FEW_SLOTS];
    __shared__ float weight[MOE_FEW_SLOTS];
    __shared__ RouteSome some[MOE_FEW_SLOTS * ROUTE_PER_LANE];
    __shared__ unsigned long long near_tab[3][ROUTE_NEAR];
    __shared__ uint32_t near_res[ROUTE_NEAR / 4];
    __shared__ MoeBits leads, asks;
    __shared__ int behind;
    const int slots = p.n_tokens * p.top_k, i = threadIdx.x, step = blockDim.x;
    const unsigned int pool_s = p.pool_mbox ? p.pool_seq[0] + 1 : 0, chosen = p.cpu_seq[CPU_CHOSEN] + 1;
    const unsigned int cpu_s = *(volatile unsigned int*)&p.cpu_seq[0];
    const bool near = n_experts <= ROUTE_NEAR;
    if (near) {
        for (int j = i; j < n_experts; j += step)
            for (int k = 0; k < 3; ++k) near_tab[k][j] = p.tab[k][j];
        for (int j = i; j < (n_experts + 3) / 4; j += step) near_res[j] = ((const uint32_t*)p.resident)[j];
    }
    // The moves that landed, for the tables (as in moe_stage_plan_kernel).
    MoeMoveRec move;
    bool landed = false;
    if (p.moves && i < MOE_MOVE_RECS) {
        volatile MoeMoveRec* r = &p.moves->rec[i];
        move.ready = r->ready;
        if (move.ready != r->applied) {
            __threadfence();   // the record's fields were stored before its number
            move.hot = r->hot;
            move.cold = r->cold;
            for (int k = 0; k < 3; ++k) { move.vram[k] = r->vram[k]; move.host[k] = r->host[k]; }
            landed = true;
        }
    }
    // Whether the CPU is still on a request the GPU gave up on, or resting after
    // one: its experts are then read from RAM here (moe_cpu_post_kernel).
    if (i == MOE_MOVE_RECS) {
        behind = p.cpu_seq[2] > 0 || *(const volatile unsigned int*)(p.cpu_mbox + MBOX_DONE) != cpu_s;
        if (p.cpu_seq[2] > 0) p.cpu_seq[2] -= 1;
        if (behind) *(volatile unsigned int*)(p.cpu_mbox + MBOX_LATE) += 1u;   // one writer: kernels of one stream
    }
    __syncthreads();
    if (landed) {
        uint8_t* nr = (uint8_t*)near_res;
        for (int k = 0; k < 3; ++k) {
            unsigned long long* tab = (unsigned long long*)p.moves->tab[k];
            uint8_t* res = (uint8_t*)p.moves->res[k];
            if (move.hot >= 0) { tab[move.hot] = move.vram[k]; res[move.hot] = 1; if (near) near_tab[k][move.hot] = move.vram[k]; }
            if (move.cold >= 0) { tab[move.cold] = move.host[k]; res[move.cold] = 0; if (near) near_tab[k][move.cold] = move.host[k]; }
        }
        if (near && move.hot >= 0) nr[move.hot] = 1;
        if (near && move.cold >= 0) nr[move.cold] = 0;
        // The host reuses what a move left once it reads this.
        __threadfence();
        p.moves->rec[i].applied = move.ready;
        ((volatile unsigned int*)p.moves->done)[i] = move.ready;
    }
    AIRUN_PDL_WAIT();
    if (logits) {
        const int token = i / 32;
        if (token < p.n_tokens)
            route_token(logits + (size_t)token * n_experts, n_experts, p.top_k, normalize, expert, weight,
                        token * p.top_k, some + token * p.top_k * ROUTE_PER_LANE);
        __syncthreads();
        if (i < slots) { ((int32_t*)p.ids)[i] = expert[i]; ((float*)p.weights)[i] = weight[i]; }
    } else {
        if (i < slots) { expert[i] = p.ids[i]; weight[i] = p.weights[i]; }
        __syncthreads();
    }
    // The other GPU's: it has the longest way to go. A pair is one store, so
    // the mark in it needs no fence.
    if (p.pool_mbox && i < (slots + 1) / 2) {
        PoolPair pair = {};
        for (int j = 0; j < 2 && 2 * i + j < slots; ++j) {
            pair.weight[j] = weight[2 * i + j];
            pair.id[j] = (uint16_t)expert[2 * i + j];
        }
        pair.mark = pair_mark(pool_s);
        ((uint4*)(p.pool_mbox + POOL_IDS))[i] = *(const uint4*)&pair;
    }
    const uint8_t* resident = near ? (const uint8_t*)near_res : p.resident;
    const unsigned long long* const tab[3] = {near ? near_tab[0] : p.tab[0], near ? near_tab[1] : p.tab[1],
                                              near ? near_tab[2] : p.tab[2]};
    const int e = i < slots ? expert[i] : 0;
    const int where = i < slots ? resident[e] : 3;
    const bool cpus = where == 0 && !behind, mine = where == 1 || (where == 0 && behind);
    if (i < slots) {
        const CpuSlot s = {weight[i], pair_mark(chosen), cpus ? tab[0][e] | (unsigned long long)e << 48 : 0ull};
        ((uint4*)(p.cpu_mbox + MBOX_ADDR))[i] = *(const uint4*)&s;
    }
    const MoeSame same = moe_same(expert, slots);
    moe_vote(leads, moe_leads(same, mine));
    moe_vote(asks, cpus && same.rank == 0);
    __syncthreads();
    if (i == 0) {
        const int asked = moe_votes(asks);
        if (asked > 0) {
            const unsigned int s = cpu_s + 1;
            *(uint4*)(p.cpu_mbox + MBOX_SEQ) = make_uint4(s, (unsigned int)p.layer, chosen,
                2u | (unsigned int)p.n_tokens << 8 | (unsigned int)p.top_k << 16);
            p.cpu_seq[0] = s;
            p.cpu_seq[1] = 0;
        }
        p.cpu_seq[CPU_CHOSEN] = chosen;
        if (p.pool_mbox) {
            p.pool_seq[0] = pool_s;
            *(volatile unsigned int*)(p.pool_mbox + POOL_SEQ) = pool_s;   // for whoever counts them
        }
        p.here->n = moe_votes(leads);
        p.here->asked = asked;
        p.here->arrived = 0;
    }
    if (mine) moe_enlist(p.here, leads, same, e, weight[i], tab);
    if (i < slots && p.counts) atomicAdd(p.counts + e, 1u);
}

// The other GPU's side: takes the rows as soon as they are there, then the ids,
// and lists the slots whose expert it holds (`resident` 1). A request that
// never comes lists nothing. One block.
__global__ void pool_take_few_kernel(unsigned int* __restrict__ seq, uint8_t* __restrict__ mbox,
                                     const uint8_t* __restrict__ resident, const unsigned long long* gate_tab,
                                     const unsigned long long* up_tab, const unsigned long long* down_tab,
                                     MoeWork* __restrict__ work, block_q8a* __restrict__ rows, const int slots,
                                     const size_t row_bytes, float* __restrict__ weights) {
    AIRUN_PDL_WAIT();
    __shared__ int ok;
    __shared__ unsigned int s;
    const int i = threadIdx.x;
    if (i == 0) {
        s = *seq + 1;
        *seq = s;
        ok = pool_wait(mbox, POOL_ROWED, s, POOL_NO_ROWS);
        __threadfence_system();
    }
    __syncthreads();
    if (ok) {
        // __ldcv: fetched again, never a cached line of an earlier request.
        const uint4* r = (const uint4*)(mbox + POOL_ROWS);
        uint4* o = (uint4*)rows;
        const size_t n = row_bytes / 16, step = blockDim.x;
        for (size_t j = i; j < n; j += 4 * step) {
            uint4 v[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) if (j + u * step < n) v[u] = __ldcv(r + j + u * step);
#pragma unroll
            for (int u = 0; u < 4; ++u) if (j + u * step < n) o[j + u * step] = v[u];
        }
    }
    __shared__ int32_t expert[MOE_FEW_SLOTS];
    __shared__ uint8_t held[MOE_FEW_SLOTS];
    __shared__ MoeBits leads;
    __shared__ int lost;
    if (i == 0) lost = 0;
    __syncthreads();
    if (i < (slots + 1) / 2) {
        PoolPair p = {};
        const bool there = ok && pool_pair(mbox, i, s, p);
        if (!there) lost = 1;
        for (int j = 0; j < 2 && 2 * i + j < slots; ++j) {
            weights[2 * i + j] = p.weight[j];
            expert[2 * i + j] = p.id[j];
            held[2 * i + j] = there && resident[p.id[j]] == 1 ? 1 : 0;
        }
    }
    __syncthreads();
    const bool mine = i < slots && !lost && held[i];
    const MoeSame same = moe_same(expert, slots);
    moe_vote(leads, moe_leads(same, mine));
    __syncthreads();
    const unsigned long long* const tab[3] = {gate_tab, up_tab, down_tab};
    if (mine) moe_enlist(work, leads, same, expert[i], weights[i], tab);
    if (i == 0) { work->n = moe_votes(leads); work->sent = 0; work->next = 0; }
}

// ---------------------------------------------------------------------------
// The experts of a list
// ---------------------------------------------------------------------------

#define FEW_WARPS 4       // per block
#define FEW_ROWS 2        // output rows a warp takes at once
#define FEW_GATE_PER_SM 27 // most blocks of gate and up an SM is given: empty ones take time too

// The shared expert of a layer, which every token takes, of types of its own
// (mirrored in airun-cuda/src/hybrid.rs). at[0] null: none here. Launched apart
// from the routed ones, its half a dozen small kernels ended after theirs.
struct MoeShared {
    const uint8_t* at[3];       // gate, up, down
    uint64_t row_bytes[3];
    const void* router;         // a row: its product with a token says how much of it counts
    int32_t type[3];
    int32_t router_bf16;        // else f32
};

// The calling lane's part of the products of a row with up to four tokens'
// activations, `x` and on, `groups` groups each.
template <int TYPE>
__device__ __noinline__ float4 shared_row(const uint8_t* wr, const block_q8a* x, const int groups, const int n_tokens) {
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = threadIdx.x; g < groups; g += 32) {
        moe_codes c;
        moe_decode<TYPE>::run(wr, g, c);
#pragma unroll
        for (int t = 0; t < 4; ++t) if (t < n_tokens) s[t] += moe_dot<TYPE>(c, x + (size_t)t * groups + g);
    }
    return make_float4(s[0], s[1], s[2], s[3]);
}
__device__ static float4 shared_product(const int type, const uint8_t* wr, const block_q8a* x, const int groups,
                                        const int n_tokens) {
    switch (type) {
#define SHARED_CASE(TYPE) case TYPE: return shared_row<TYPE>(wr, x, groups, n_tokens);
        AIRUN_FOR_EACH_MOE_Q8_TYPE(SHARED_CASE)
#undef SHARED_CASE
        default: return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
__device__ __forceinline__ float4 warp_reduce_sum4(const float4 v) {
    return make_float4(warp_reduce_sum(v.x), warp_reduce_sum(v.y), warp_reduce_sum(v.z), warp_reduce_sum(v.w));
}

// The shared expert's h of rows row0 and on, by one warp: after the slots'.
__device__ __forceinline__ void shared_gate_up(const MoeShared& e, const block_q8a* __restrict__ xq,
                                               float* __restrict__ h, const int groups, const int ff,
                                               const int n_tokens, const int row0) {
    for (int r = row0; r < min(row0 + FEW_ROWS, ff); ++r) {
        for (int t0 = 0; t0 < n_tokens; t0 += 4) {
            const block_q8a* x = xq + (size_t)t0 * groups;
            const float4 g4 = warp_reduce_sum4(shared_product(e.type[0], e.at[0] + r * e.row_bytes[0], x, groups, n_tokens - t0));
            const float4 u4 = warp_reduce_sum4(shared_product(e.type[1], e.at[1] + r * e.row_bytes[1], x, groups, n_tokens - t0));
            const float g[4] = {g4.x, g4.y, g4.z, g4.w}, u[4] = {u4.x, u4.y, u4.z, u4.w};
            const int t = threadIdx.x;
            if (t < min(4, n_tokens - t0)) h[(size_t)(t0 + t) * ff + r] = g[t] / (1.0f + __expf(-g[t])) * u[t];
        }
    }
}

// How much of it each token takes: sigmoid(router . x), by one block.
__device__ __forceinline__ void shared_weights(const MoeShared& e, const float* __restrict__ x, float* __restrict__ out,
                                               const int k, const int n_tokens) {
    const int lanes = 32 * blockDim.y, tid = threadIdx.y * 32 + threadIdx.x;
    __shared__ float part[FEW_WARPS];
    for (int t = 0; t < n_tokens; ++t) {
        float s = 0.0f;
        for (int i = tid; i < k; i += lanes) {
            const float w = e.router_bf16 ? __uint_as_float((unsigned int)((const uint16_t*)e.router)[i] << 16)
                                          : ((const float*)e.router)[i];
            s += w * x[(size_t)t * k + i];
        }
        s = warp_reduce_sum(s);
        if (threadIdx.x == 0) part[threadIdx.y] = s;
        __syncthreads();
        if (tid == 0) {
            s = 0.0f;
            for (int w = 0; w < (int)blockDim.y; ++w) s += part[w];
            out[t] = 1.0f / (1.0f + __expf(-s));
        }
        __syncthreads();
    }
}

// How many blocks of gate and up an SM should hold: with more of them at once
// the lattice types read faster than the registers they then spill cost,
// except the one with the most to decode.
template <int TYPE> constexpr int few_gate_blocks() { return TYPE == 22 ? 4 : 6; }

template <int TYPE, int U>
__device__ __forceinline__ void few_gate_up_item(const MoeItem* it, const block_q8a* __restrict__ xq,
                                                 float* __restrict__ h, const int groups, const int ff,
                                                 const int top_k, const int row0, const size_t row_bytes,
                                                 const float sg, const float su) {
    const uint8_t* gw = (const uint8_t*)it->at[0] + (size_t)row0 * row_bytes;
    const uint8_t* uw = (const uint8_t*)it->at[1] + (size_t)row0 * row_bytes;
    int slot[U];
    const block_q8a* a[U];
    float ag[FEW_ROWS][U], au[FEW_ROWS][U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        slot[u] = it->slot[u];
        a[u] = xq + (size_t)(slot[u] / top_k) * groups;
#pragma unroll
        for (int r = 0; r < FEW_ROWS; ++r) { ag[r][u] = 0.0f; au[r][u] = 0.0f; }
    }
    for (int g = threadIdx.x; g < groups; g += 32) {
#pragma unroll
        for (int r = 0; r < FEW_ROWS; ++r) {
            const size_t off = row0 + r < ff ? (size_t)r * row_bytes : 0;
            moe_codes cg, cu;
            moe_decode<TYPE>::run(gw + off, g, cg);
            moe_decode<TYPE>::run(uw + off, g, cu);
#pragma unroll
            for (int u = 0; u < U; ++u) {
                ag[r][u] += moe_dot<TYPE>(cg, a[u] + g);
                au[r][u] += moe_dot<TYPE>(cu, a[u] + g);
            }
        }
    }
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
        for (int r = 0; r < FEW_ROWS; ++r) {
            const float gs = warp_reduce_sum(ag[r][u]) * sg, us = warp_reduce_sum(au[r][u]) * su;
            if (threadIdx.x == 0 && row0 + r < ff) h[(size_t)slot[u] * ff + row0 + r] = gs / (1.0f + __expf(-gs)) * us;
        }
}

// h[slot][row] = silu(gate[row] . x) * (up[row] . x) for every slot of the
// list, and for every token of the shared expert behind the last slot. The
// blocks share out (row block, item) units, the items of a row block side by
// side; blocks past the list's units have nothing to do.
template <int TYPE>
__global__ __launch_bounds__(32 * FEW_WARPS, few_gate_blocks<TYPE>()) void moe_gate_up_few_kernel(
    MoeWork* __restrict__ work, const block_q8a* __restrict__ xq, float* __restrict__ h, const int groups,
    const int ff, const int n_tokens, const int top_k, const size_t row_bytes, const float sg, const float su,
    const float* __restrict__ gse, const MoeShared shared, const float* __restrict__ x) {
    AIRUN_PDL_WAIT();
    const int n = work->n, per = FEW_WARPS * FEW_ROWS, row_blocks = (ff + per - 1) / per;
    // The shared expert's units come first, then its weights.
    const int before = shared.at[0] ? row_blocks + 1 : 0, units = n * row_blocks;
    for (int b = (int)blockIdx.x - before; b < units; b += gridDim.x) {
        if (b < 0) {
            if (b == -1) shared_weights(shared, x, work->shared, groups * 32, n_tokens);
            else shared_gate_up(shared, xq, h + (size_t)n_tokens * top_k * ff, groups, ff, n_tokens,
                                ((b + before) * FEW_WARPS + threadIdx.y) * FEW_ROWS);
            continue;
        }
        const MoeItem* it = work->item + b % n;
        const int row0 = (b / n * FEW_WARPS + threadIdx.y) * FEW_ROWS;
        if (row0 >= ff) continue;
        const float gs = gse ? sg * gse[it->expert] : sg;
        switch (it->users) {
            case 1: few_gate_up_item<TYPE, 1>(it, xq, h, groups, ff, top_k, row0, row_bytes, gs, su); break;
            case 2: few_gate_up_item<TYPE, 2>(it, xq, h, groups, ff, top_k, row0, row_bytes, gs, su); break;
            case 3: few_gate_up_item<TYPE, 3>(it, xq, h, groups, ff, top_k, row0, row_bytes, gs, su); break;
            default: few_gate_up_item<TYPE, 4>(it, xq, h, groups, ff, top_k, row0, row_bytes, gs, su); break;
        }
    }
}

// The slots' h quantized, unless the list is empty; from group `always` on
// (the shared expert's) in any case.
__global__ void moe_quantize_few_kernel(const MoeWork* __restrict__ work, const float* __restrict__ h,
                                        block_q8a* __restrict__ hq, const int n_groups, const int always) {
    AIRUN_PDL_LAUNCH_NEXT();
    AIRUN_PDL_HOLD();
    const int g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (g < always && work->n == 0) return;
    if (g < n_groups) quantize_group(h + (size_t)g * 32, hq + g);
}

// What the down kernel keeps of an item in shared memory.
struct FewDown {
    unsigned long long at;
    int32_t users, pad;
    int32_t slot[MOE_ITEM_USERS];     // ... and its token above bit 16
    float weight[MOE_ITEM_USERS];
};

// The list into shared memory. Every thread of the block calls it.
__device__ __forceinline__ void few_down_list(FewDown* list, const MoeWork* work, const int n, const int top_k) {
    for (int i = threadIdx.y * 32 + threadIdx.x; i < n; i += 32 * blockDim.y) {
        const MoeItem* it = work->item + i;
        list[i].at = it->at[2];
        list[i].users = it->users;
#pragma unroll
        for (int u = 0; u < MOE_ITEM_USERS; ++u) {
            const int s = it->slot[u];
            list[i].slot[u] = s | ((s / top_k) << 16);
            list[i].weight[u] = it->weight[u];
        }
    }
    __syncthreads();
}

// Touches the first `rounds` sectors a thread of the `rows` rows from `row0` of
// the listed experts, in the order few_down_rows takes them: they are on their
// way to the cache while the rows' h is still being computed.
__device__ __forceinline__ void few_down_ahead(const FewDown* list, const int n, const int row0, const int rows,
                                               const size_t row_bytes, const int rounds) {
    const int sectors = (int)((rows * row_bytes + 31) / 32), threads = blockDim.x * blockDim.y;
    for (int k = 0, i = threadIdx.y * 32 + threadIdx.x; k < rounds; ++k, i += threads) {
        const int item = i / sectors;
        if (item >= n) return;
        const uintptr_t at = (uintptr_t)list[item].at + (size_t)row0 * row_bytes + (size_t)(i % sectors) * 32;
        (void)*(const volatile uint32_t*)(at & ~(uintptr_t)3);
    }
}

// sum[r][token] = the token's slots' weight * (down[row0 + r] . h[slot]), by one
// warp that splits the list's (item, group) pairs between its lanes.
template <int TYPE, int NT, int ROWS>
__device__ __forceinline__ void few_down_rows(const FewDown* list, const int n, const block_q8a* __restrict__ hq,
                                              const int groups, const int row0, const int n_embd, const size_t row_bytes,
                                              float (&sum)[ROWS][NT]) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) sum[r][t] = 0.0f;
    const int pairs = n * groups;
    int item = 0, g = threadIdx.x;
    for (int p = threadIdx.x; p < pairs; p += 32, g += 32) {
        while (g >= groups) { g -= groups; ++item; }
        const uint8_t* wr = (const uint8_t*)list[item].at + (size_t)row0 * row_bytes;
        moe_codes c[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) moe_decode<TYPE>::run(wr + (row0 + r < n_embd ? r * row_bytes : 0), g, c[r]);
        const int users = list[item].users;
        for (int u = 0; u < users; ++u) {
            const int s = list[item].slot[u], token = s >> 16;
            const float w = list[item].weight[u];
            const block_q8a* a = hq + (size_t)(s & 0xFFFF) * groups + g;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float v = w * moe_dot<TYPE>(c[r], a);
#pragma unroll
                for (int t = 0; t < NT; ++t) sum[r][t] += t == token ? v : 0.0f;
            }
        }
    }
}

// What this GPU multiplies after the experts, in the order it does.
#define MOE_NEXT_SPANS 3
struct MoeNext {
    const uint8_t* at[MOE_NEXT_SPANS];
    uint64_t bytes[MOE_NEXT_SPANS];
    int32_t answers;   // of the CPU and the other GPU, to wait for
    int32_t pad;
};

// Reads it into the L2 cache for as long as one of those answers is out: this
// GPU's memory has nothing to do then, and a product whose matrix is in the
// cache takes little more than half the time. A turn at a time, so that what
// is in flight when the last answer comes holds up the next layer by no more
// than ~1 us. Every thread of the block calls it, block `b` of `blocks`.
#define NEXT_LOADS 2      // a thread and turn
__device__ __forceinline__ void read_next(const MoeWork* work, const MoeNext& next, const int b, const int blocks,
                                          int* wait) {
    const int threads = blockDim.x * blockDim.y, i = threadIdx.y * blockDim.x + threadIdx.x;
    const size_t step = (size_t)threads * NEXT_LOADS * 32;
    size_t total = 0;
#pragma unroll
    for (int k = 0; k < MOE_NEXT_SPANS; ++k) total += next.bytes[k];
    for (size_t at = b * step; at < total; at += blocks * step) {
        __syncthreads();
        if (i == 0) *wait = *(const volatile int32_t*)&work->arrived < next.answers;
        __syncthreads();
        if (!*wait) return;
        for (int u = 0; u < NEXT_LOADS; ++u) {
            size_t o = at + ((size_t)u * threads + i) * 32;
            int k = 0;
            while (k < MOE_NEXT_SPANS && o >= next.bytes[k]) o -= next.bytes[k++];
            if (k < MOE_NEXT_SPANS) (void)*(const volatile uint32_t*)(((uintptr_t)next.at[k] & ~(uintptr_t)3) + o);
        }
    }
}

// y[token][row] += sum over the token's slots of weight * (down[row] . h[slot]),
// and the shared expert's; `first`: y is written, zeros included. Every warp
// takes two output rows. The last `idle` blocks then read `next`: none is left
// to start in their place.
template <int TYPE, int NT>
__global__ __launch_bounds__(32 * FEW_WARPS) void moe_down_few_kernel(
    const MoeWork* __restrict__ work, const block_q8a* __restrict__ hq, float* __restrict__ y, const int groups,
    const int n_embd, const int top_k, const int n_tokens, const size_t row_bytes, const int first, const int ahead,
    const MoeShared shared, const MoeNext next, const int idle) {
    extern __shared__ FewDown list[];   // n_tokens * top_k
    __shared__ int wait;
    const int per = FEW_WARPS * FEW_ROWS, units = (n_embd + per - 1) / per;
    // The list was final before the products this waits for began.
    const int n = work->n, mine = (int)blockIdx.x * per;
    few_down_list(list, work, n, top_k);
    few_down_ahead(list, n, mine, min(per, n_embd - mine), row_bytes, ahead);
    AIRUN_PDL_WAIT();
    if (n == 0 && !first && !shared.at[0]) return;
    for (int b = blockIdx.x; b < units; b += gridDim.x) {
        const int row0 = (b * FEW_WARPS + threadIdx.y) * FEW_ROWS;
        if (row0 >= n_embd) continue;
        float acc[FEW_ROWS][NT];
        few_down_rows<TYPE, NT, FEW_ROWS>(list, n, hq, groups, row0, n_embd, row_bytes, acc);
        if (shared.at[0]) {
            const block_q8a* a = hq + (size_t)n_tokens * top_k * groups;
#pragma unroll
            for (int r = 0; r < FEW_ROWS; ++r) {
                if (row0 + r >= n_embd) break;
                const uint8_t* wr = shared.at[2] + (row0 + r) * shared.row_bytes[2];
#pragma unroll
                for (int t0 = 0; t0 < NT; t0 += 4) {
                    if (t0 >= n_tokens) break;
                    const float4 v = shared_product(shared.type[2], wr, a + (size_t)t0 * groups, groups, n_tokens - t0);
                    const float* w = work->shared + t0;
                    acc[r][t0] += w[0] * v.x;
                    acc[r][t0 + 1] += w[1] * v.y;
                    acc[r][t0 + 2] += w[2] * v.z;
                    acc[r][t0 + 3] += w[3] * v.w;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tokens) break;
#pragma unroll
            for (int r = 0; r < FEW_ROWS; ++r) {
                const float s = warp_reduce_sum(acc[r][t]);
                if (threadIdx.x == 0 && row0 + r < n_embd) {
                    float* o = y + (size_t)t * n_embd + row0 + r;
                    *o = first ? s : *o + s;
                }
            }
        }
    }
    const int late = (int)blockIdx.x - ((int)gridDim.x - idle);
    if (late >= 0) read_next(work, next, late, idle, &wait);
}

static __host__ __device__ size_t pool_lines_at(int32_t n_tokens, int32_t n_embd) {
    return pool_lines_from(n_embd) + line_area(n_tokens, n_embd);
}

// The other GPU's: the same sums straight into the mailbox, line by line
// (lines.cuh), all of them also when it computes none. A block takes whole
// lines, a warp a row, and few enough blocks run that lines are left for those
// that are done first: the first are on their way while the last are computed.
#define SEND_WARPS LINE_ROWS
template <int TYPE, int NT>
__global__ __launch_bounds__(32 * SEND_WARPS) void moe_down_send_kernel(
    MoeWork* __restrict__ work, const block_q8a* __restrict__ hq, LinePiece* __restrict__ out, const int groups,
    const int n_embd, const int top_k, const int n_tokens, const size_t row_bytes, const int ahead) {
    const int n = work->n, tid = threadIdx.y * 32 + threadIdx.x;
    extern __shared__ FewDown list[];   // n_tokens * top_k
    __shared__ float v[LINE_ROWS][NT];
    __shared__ float unit[NT];
    __shared__ int exponent[NT];
    __shared__ LinePiece line[2 * NT];
    __shared__ int next;
    // The list was final before the products this waits for began.
    few_down_list(list, work, n, top_k);
    if ((int)blockIdx.x * LINE_ROWS < n_embd)
        few_down_ahead(list, n, blockIdx.x * LINE_ROWS, min(LINE_ROWS, n_embd - (int)blockIdx.x * LINE_ROWS), row_bytes, ahead);
    AIRUN_PDL_WAIT();
    const uint32_t mark = line_mark(*(volatile unsigned int*)&work->answers[n_tokens]);
    const int lines = (n_embd + LINE_ROWS - 1) / LINE_ROWS;
    for (int l = blockIdx.x; l < lines; l = next) {
        const int row = l * LINE_ROWS + threadIdx.y;
        float acc[1][NT];
        few_down_rows<TYPE, NT, 1>(list, row < n_embd ? n : 0, hq, groups, row, n_embd, row_bytes, acc);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float s = warp_reduce_sum(acc[0][t]);
            if (threadIdx.x == 0) v[threadIdx.y][t] = s;
        }
        if (tid == 0) next = gridDim.x + atomicAdd(&work->next, 1);
        __syncthreads();
        if (tid < n_tokens) exponent[tid] = line_exponent<NT>(v, tid, unit[tid]);
        __syncthreads();
        if (tid < 8 * n_tokens) {
            const int token = tid / 8, half = tid / 4 % 2;
            line[tid / 4].w[tid % 4] = line_word<NT>(v, token, unit[token], exponent[token], half, tid % 4, mark);
        }
        __syncthreads();
        if (tid < 2 * n_tokens) ((uint4*)out)[(size_t)l * 2 * n_tokens + tid] = *(const uint4*)&line[tid];
        __syncthreads();
    }
    // The next answer has another mark once every block is done with this one.
    if (tid == 0 && atomicAdd(&work->sent, 1) == (int)gridDim.x - 1) work->answers[n_tokens] += 1;
}

// ---------------------------------------------------------------------------
// The sums that come back
// ---------------------------------------------------------------------------

template <int TYPE>
__device__ __noinline__ float late_row(const uint8_t* wr, const block_q8a* a, const int groups) {
    float s = 0.0f;
    for (int g = threadIdx.x % 32; g < groups; g += 32) {
        moe_codes c;
        moe_decode<TYPE>::run(wr, g, c);
        s += moe_dot<TYPE>(c, a + g);
    }
    return warp_reduce_sum(s);
}

__device__ static float late_dot(const int type, const uint8_t* wr, const block_q8a* a, const int groups) {
    switch (type) {
#define LATE_CASE(TYPE) case TYPE: return late_row<TYPE>(wr, a, groups);
        AIRUN_FOR_EACH_MOE_Q8_TYPE(LATE_CASE)
#undef LATE_CASE
        default: return 0.0f;
    }
}

// The experts in RAM of a pass the CPU did not answer, slot by slot, by the
// one block that waited. It reads them across PCIe (~0.5 ms each), which only
// has to beat waiting on. h: ff floats and their quantized form.
__device__ static void late_experts(const MoeAsk& a, float* y, float* h) {
    const MoePost& p = a.p;
    block_q8a* hq = (block_q8a*)(h + a.ff);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
    for (int s = 0; s < p.n_tokens * p.top_k; ++s) {
        const int e = p.ids[s], token = s / p.top_k;
        if (p.resident[e] != 0) continue;
        const uint8_t* gw = (const uint8_t*)p.tab[0][e];
        const uint8_t* uw = (const uint8_t*)p.tab[1][e];
        const uint8_t* dw = (const uint8_t*)p.tab[2][e];
        const float sg = p.gse ? a.sg * p.gse[e] : a.sg;
        const block_q8a* x = a.xq + (size_t)token * (a.n_embd / 32);
        for (int r = warp; r < a.ff; r += warps) {
            const float g = late_dot(a.type, gw + (size_t)r * a.row_bytes, x, a.n_embd / 32) * sg;
            const float u = late_dot(a.type, uw + (size_t)r * a.row_bytes, x, a.n_embd / 32) * a.su;
            if (lane == 0) h[r] = g / (1.0f + __expf(-g)) * u;
        }
        __syncthreads();
        for (int g = warp; g < a.ff / 32; g += warps) quantize_group(h + g * 32, hq + g);
        __syncthreads();
        for (int r = warp; r < a.n_embd; r += warps) {
            const float v = late_dot(a.down_type, dw + (size_t)r * a.down_bytes, hq, a.ff / 32);
            if (lane == 0) y[(size_t)token * a.n_embd + r] += p.weights[s] * v;
        }
        __syncthreads();
    }
}

// Takes the CPU's sum for the experts it was asked for. A CPU that is late
// (MBOX_TIMEOUT_NS) leaves them to this kernel.
__device__ static void cpu_answer(const MoeAsk& a, float* late_h) {
    const MoePost& p = a.p;
    const int i = threadIdx.x, step = blockDim.x, n4 = p.n_tokens * a.n_embd / 4;
    float4* y4 = (float4*)a.far;
    if (p.here->asked == 0) {
        if (i == 0) atomicAdd(&p.here->arrived, 1);
        for (int j = i; j < n4; j += step) y4[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    __shared__ int late;
    if (i == 0) {
        const unsigned int s = p.cpu_seq[0];
        const volatile unsigned int* done = (const volatile unsigned int*)(p.cpu_mbox + MBOX_DONE);
        const unsigned long long t0 = now_ns();
        late = 0;
        while (*done != s) {
            if (now_ns() - t0 > MBOX_TIMEOUT_NS) {
                *(volatile unsigned int*)(p.cpu_mbox + MBOX_LATE) += 1u;   // one writer: kernels of one stream
                p.cpu_seq[2] = MBOX_COOLDOWN;
                late = 1;
                break;
            }
        }
        atomicAdd(&p.here->arrived, 1);
        __threadfence_system();
    }
    __syncthreads();
    if (late) {
        for (int j = i; j < n4; j += step) y4[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        __syncthreads();
        late_experts(a, a.far, late_h);
        return;
    }
    // The rows cross PCIe as reads, each a round trip: four in flight per
    // thread (__ldcv: fetched again, never a cached line of an earlier
    // request).
    const float4* r = (const float4*)(p.cpu_mbox + MBOX_X + (size_t)MBOX_TOKENS * a.n_embd * sizeof(float));
    for (int j = i; j < n4; j += 4 * step) {
        float4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) if (j + u * step < n4) v[u] = __ldcv(r + j + u * step);
#pragma unroll
        for (int u = 0; u < 4; ++u) if (j + u * step < n4) y4[j + u * step] = v[u];
    }
}

// Takes the other GPU's sum. Its silence is for the host to notice (POOL_STOP).
__device__ static void pool_answer(const MoeAsk& a) {
    const MoePost& p = a.p;
    volatile unsigned int* answers = &p.here->answers[p.n_tokens];
    line_take(a.far + (size_t)p.n_tokens * a.n_embd, a.n_embd, a.n_embd, p.n_tokens, line_mark(*answers), p.pool_mbox,
              pool_lines_at(p.n_tokens, a.n_embd));
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&p.here->arrived, 1);
        *answers += 1;
    }
}

// Block 0 waits for the CPU, block 1 for the other GPU.
__global__ void moe_answers_kernel(const MoeAsk a) {
    AIRUN_PDL_WAIT();
    extern __shared__ uint4 scratch[];   // late_experts'
    if (blockIdx.x == 0) cpu_answer(a, (float*)scratch);
    else pool_answer(a);
}

// y += the other rows that are not null.
__global__ void moe_sum_kernel(float* __restrict__ y, const float* a, const float* b, const float* c, const int n) {
    AIRUN_PDL_WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += (a ? a[i] : 0.0f) + (b ? b[i] : 0.0f) + (c ? c[i] : 0.0f);
}

// ---------------------------------------------------------------------------
// C entry points
// ---------------------------------------------------------------------------

#define FEW_CASE(TYPE) case TYPE: LAUNCH(TYPE); break;

extern "C" {

uint64_t airun_moe_work_bytes(void) { return sizeof(MoeWork); }

// Whether these kernels take a pass of `n_tokens` tokens routed to `top_k`
// experts each, of these types and widths.
int32_t airun_moe_few_takes(int32_t gate_type, int32_t down_type, int32_t n_tokens, int32_t top_k, int32_t k,
                            int32_t ff) {
    const auto type_ok = [](int32_t t) {
        switch (t) {
#define OK_CASE(TYPE) case TYPE:
            AIRUN_FOR_EACH_MOE_Q8_TYPE(OK_CASE)
#undef OK_CASE
            return true;
            default: return false;
        }
    };
    static const bool off = getenv("AIRUN_MOE_F32") != nullptr;
    return !off && n_tokens >= 1 && n_tokens <= MOE_FEW_TOKENS && top_k >= 1 && n_tokens * top_k <= MOE_FEW_SLOTS
        && k % 32 == 0 && ff % 32 == 0 && type_ok(gate_type) && type_ok(down_type);
}

static bool few_post_ok(const MoePost* p) {
    return p && p->n_tokens > 0 && p->n_tokens <= MOE_FEW_TOKENS && p->top_k > 0
        && p->n_tokens * p->top_k <= MOE_FEW_SLOTS && p->here && p->cpu_seq && p->cpu_mbox
        && (p->pool_seq == nullptr) == (p->pool_mbox == nullptr);
}

airun_status airun_moe_ahead(const MoePost* p, const void* x, const void* q8, int32_t n_embd, cudaStream_t stream) {
    if (!few_post_ok(p) || n_embd % 32 != 0) return AIRUN_ERR_BAD_ARG;
    moe_ahead_kernel<<<1, 512, 0, stream>>>(*p, (const float*)x, (const block_q8a*)q8, n_embd,
                                            few_row_bytes(p->n_tokens, n_embd));
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_moe_route_few(const MoePost* p, const void* logits, int32_t n_experts, int32_t normalize,
                                 cudaStream_t stream) {
    if (!few_post_ok(p) || (logits && (n_experts > 32 * ROUTE_PER_LANE || p->top_k > 32))) return AIRUN_ERR_BAD_ARG;
    moe_route_few_kernel<<<1, 256, 0, stream>>>(*p, (const float*)logits, n_experts, normalize);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_moe_answers(const MoeAsk* a, cudaStream_t stream) {
    if (!a || !few_post_ok(&a->p) || a->n_embd % 32 != 0 || a->ff % 32 != 0) return AIRUN_ERR_BAD_ARG;
    const size_t shared = a->ff * sizeof(float) + a->ff / 32 * sizeof(block_q8a);
    moe_answers_kernel<<<a->p.pool_mbox ? 2 : 1, 512, shared, stream>>>(*a);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_moe_sum(void* y, const void* a, const void* b, const void* c, int32_t n, cudaStream_t stream) {
    if (n <= 0) return AIRUN_OK;
    moe_sum_kernel<<<(n + 255) / 256, 256, 0, stream>>>((float*)y, (const float*)a, (const float*)b, (const float*)c, n);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_pool_take_few(void* seq, void* mbox, const void* resident, const void* gate_tab, const void* up_tab,
                                 const void* down_tab, void* work, void* rows, void* weights, int32_t n_tokens,
                                 int32_t top_k, int32_t n_embd, cudaStream_t stream) {
    if (n_tokens <= 0 || n_tokens > MOE_FEW_TOKENS || n_tokens * top_k > MOE_FEW_SLOTS || n_embd % 32 != 0)
        return AIRUN_ERR_BAD_ARG;
    pool_take_few_kernel<<<1, 256, 0, stream>>>((unsigned int*)seq, (uint8_t*)mbox, (const uint8_t*)resident,
        (const unsigned long long*)gate_tab, (const unsigned long long*)up_tab, (const unsigned long long*)down_tab,
        (MoeWork*)work, (block_q8a*)rows, n_tokens * top_k, few_row_bytes(n_tokens, n_embd), (float*)weights);
    AIRUN_CHECK_LAUNCH();
}

// Whether a shared expert of these types can go with the routed ones.
int32_t airun_moe_shared_takes(int32_t gate, int32_t up, int32_t down, int32_t router) {
    const auto ok = [](int32_t t) { return airun_moe_few_takes(t, t, 1, 1, 32, 32) != 0; };
    return ok(gate) && ok(up) && ok(down) && (router == 0 || router == AIRUN_TYPE_BF16);
}

// shared: null when there is none; x: the tokens' activations as floats, for its router.
airun_status airun_moe_gate_up_few(int32_t type_id, void* work, const void* xq, void* h, int32_t k, int32_t ff,
                                   int32_t n_tokens, int32_t top_k, uint64_t row_bytes, float sg, float su,
                                   const void* gse, const MoeShared* shared, const void* x, cudaStream_t stream) {
    if (n_tokens < 1 || n_tokens > MOE_FEW_TOKENS || (shared && !x)) return AIRUN_ERR_BAD_ARG;
    const MoeShared sh = shared ? *shared : MoeShared{};
    const dim3 block(32, FEW_WARPS);
    const int per = FEW_WARPS * FEW_ROWS;
    int grid = n_tokens * top_k * ((ff + per - 1) / per) + (shared ? (ff + per - 1) / per + 1 : 0);
    grid = min(grid, FEW_GATE_PER_SM * airun_sm_count());
#define LAUNCH(TYPE) moe_gate_up_few_kernel<TYPE><<<grid, block, 0, stream>>>((MoeWork*)work,                   \
        (const block_q8a*)xq, (float*)h, k / 32, ff, n_tokens, top_k, (size_t)row_bytes, sg, su,                  \
        (const float*)gse, sh, (const float*)x)
    switch (type_id) {
        AIRUN_FOR_EACH_MOE_Q8_TYPE(FEW_CASE)
        default: return AIRUN_ERR_BAD_ARG;
    }
#undef LAUNCH
    AIRUN_CHECK_LAUNCH();
}

static void quantize_few(const void* work, const void* h, void* hq, int32_t groups, int32_t more, cudaStream_t stream) {
    moe_quantize_few_kernel<<<(groups + more + 7) / 8, 256, 0, stream>>>((const MoeWork*)work, (const float*)h,
                                                                         (block_q8a*)hq, groups + more, groups);
}

// Blocks that send the other GPU's answer, in halves of a block an SM: enough
// to use the memory's bandwidth, few enough that the first lines are soon ready.
#define SEND_HALVES 3
#define FEW_DOWN_AHEAD 2   // sectors of the down products a thread reads ahead (few_down_ahead)

airun_status airun_moe_down_send(int32_t type_id, void* work, const void* h, void* hq, void* mbox, int32_t ff,
                                 int32_t n_embd, int32_t n_tokens, int32_t top_k, uint64_t row_bytes,
                                 cudaStream_t stream) {
    if (n_embd % 32 != 0 || n_tokens < 1 || n_tokens > MOE_FEW_TOKENS) return AIRUN_ERR_BAD_ARG;
    quantize_few(work, h, hq, n_tokens * top_k * ff / 32, 0, stream);
    const dim3 block(32, SEND_WARPS);
    const int grid = min((n_embd + LINE_ROWS - 1) / LINE_ROWS, airun_sm_count() * SEND_HALVES / 2);
    const size_t shared = (size_t)n_tokens * top_k * sizeof(FewDown);
    LinePiece* out = (LinePiece*)((uint8_t*)mbox + pool_lines_at(n_tokens, n_embd));
#define LAUNCH(TYPE)                                                                                              \
    if (n_tokens <= 4) moe_down_send_kernel<TYPE, 4><<<grid, block, shared, stream>>>((MoeWork*)work,             \
        (const block_q8a*)hq, out, ff / 32, n_embd, top_k, n_tokens, (size_t)row_bytes, FEW_DOWN_AHEAD);          \
    else moe_down_send_kernel<TYPE, 8><<<grid, block, shared, stream>>>((MoeWork*)work,                           \
        (const block_q8a*)hq, out, ff / 32, n_embd, top_k, n_tokens, (size_t)row_bytes, FEW_DOWN_AHEAD)
    switch (type_id) {
        AIRUN_FOR_EACH_MOE_Q8_TYPE(FEW_CASE)
        default: return AIRUN_ERR_BAD_ARG;
    }
#undef LAUNCH
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_moe_down_few(int32_t type_id, const void* work, const void* h, void* hq, void* y, int32_t ff,
                                int32_t n_embd, int32_t n_tokens, int32_t top_k, uint64_t row_bytes, int32_t first,
                                const MoeShared* shared, const MoeNext* next, cudaStream_t stream) {
    if (n_tokens < 1 || n_tokens > MOE_FEW_TOKENS) return AIRUN_ERR_BAD_ARG;
    const MoeShared sh = shared ? *shared : MoeShared{};
    const MoeNext nx = next ? *next : MoeNext{};
    quantize_few(work, h, hq, n_tokens * top_k * ff / 32, shared ? n_tokens * ff / 32 : 0, stream);
    const dim3 block(32, FEW_WARPS);
    const int per = FEW_WARPS * FEW_ROWS;
    const int grid = (n_embd + per - 1) / per;
    const size_t listed = (size_t)n_tokens * top_k * sizeof(FewDown);
    // Half of the blocks that fit at once: by the time the first of those is
    // done, the last of the grid runs.
    const auto idle_blocks = [&](auto kernel) {
        int fit = 0;
        if (!next || cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit, kernel, 32 * FEW_WARPS, listed) != cudaSuccess) return 0;
        return min(grid, max(1, fit * airun_sm_count() / 2));
    };
#define LAUNCH_N(TYPE, NT) do {                                                                                   \
        const int idle = idle_blocks(moe_down_few_kernel<TYPE, NT>);                                              \
        moe_down_few_kernel<TYPE, NT><<<grid, block, listed, stream>>>((const MoeWork*)work,                      \
            (const block_q8a*)hq, (float*)y, ff / 32, n_embd, top_k, n_tokens, (size_t)row_bytes, first,          \
            FEW_DOWN_AHEAD, sh, nx, idle);                                                                        \
    } while (0)
#define LAUNCH(TYPE) if (n_tokens <= 4) LAUNCH_N(TYPE, 4); else LAUNCH_N(TYPE, 8)
    switch (type_id) {
        AIRUN_FOR_EACH_MOE_Q8_TYPE(FEW_CASE)
        default: return AIRUN_ERR_BAD_ARG;
    }
#undef LAUNCH
#undef LAUNCH_N
    AIRUN_CHECK_LAUNCH();
}

}  // extern "C"

// The index of a sparse attention layer in passes of a few tokens: what it takes
// from their rows, in one launch, and the search in it on another GPU
// (airun-core/src/index_share.rs).
//
// Deep in a conversation a query is scored against a key for every block of the
// context, all of them read from VRAM, on the GPU whose bandwidth every other
// product of the layer waits for too. The GPU with the pool of experts has
// nothing to do then. It keeps a copy of the keys, takes the queries, scores and
// ranks (qsa.cu, the same kernels on the same numbers) and sends back the blocks
// each query attends to. A few hundred bytes a query cross its link each way.
//
// Both sides' kernels are queued with the pass's others and wait for each other
// in mapped host memory, the pool's mailbox (mailbox.cuh), whose POOL_STOP ends
// all waiting. The keys of blocks a pass completes come with its queries.

#include "tensor.cuh"
#include "mailbox.cuh"
#include "qsa_keys.cuh"

#ifndef AIRUN_ERR_BAD_ARG
#define AIRUN_ERR_BAD_ARG 1   // cudaErrorInvalidValue
#endif

#define SHARE_TOKENS 8        // queries of a request
// A request: a header, complete once it has the request's number, the queries
// as the scoring takes them, halves [n][heads * dim], and the keys of the blocks
// the pass completes, [blocks][dim].
struct alignas(16) QsaAsk {
    uint32_t number;
    int32_t pos, tokens, blocks;   // the first query's position; the first of the blocks is at pos / ratio
};
#define SHARE_ROWS 64         // where the queries begin

// An answer: a piece for every SHARE_IDS of a query's blocks, in block order.
// One store and one load, so its mark tells that all of it is there. Every
// request of as many queries writes the same pieces, each time marked with the
// next of 8191 numbers.
#define SHARE_IDS 7
struct alignas(16) QsaPiece {
    uint16_t id[SHARE_IDS];
    uint16_t mark;                // and in the top three bits, how many of them come before the end of the short block
};
static_assert(sizeof(QsaAsk) == 16 && sizeof(QsaPiece) == 16, "one store");
#define SHARE_BLOCKS 65536    // blocks an id can name

__device__ __forceinline__ uint16_t share_mark(const uint32_t answer) { return (uint16_t)(answer % 8191 + 1); }

static __host__ __device__ int share_pieces(const int ratio, const int width) {
    return ((width + ratio - 1) / ratio + SHARE_IDS - 1) / SHARE_IDS;
}
static __host__ __device__ size_t share_answers_at(const int heads_dim, const int dim) {
    return SHARE_ROWS + (size_t)(SHARE_TOKENS * heads_dim + (SHARE_TOKENS + 1) * dim) * sizeof(half);
}
// Of a request of `n` queries.
static __host__ __device__ size_t share_answer_at(const int heads_dim, const int dim, const int pieces, const int n) {
    return share_answers_at(heads_dim, dim) + (size_t)pieces * (n * (n - 1) / 2) * sizeof(QsaPiece);
}

// The cells of a query that sees `n_vis`, more than `width`: those of complete
// blocks it can pick, in how many blocks, and how many the last picked has.
struct QsaBudget {
    int cells, want, last;
};
__device__ __forceinline__ QsaBudget share_budget(const int n_vis, const int ratio, const int width) {
    QsaBudget b;
    b.cells = width - n_vis % ratio;
    b.want = (b.cells + ratio - 1) / ratio;
    b.last = b.cells - (b.want - 1) * ratio;
    return b;
}

// ---------------------------------------------------------------------------
// The indexer's queries and keys
// ---------------------------------------------------------------------------

// Mirrored in airun-cuda/src/qsa.rs.
struct QsaInputs {
    const uint16_t* wq;      // BF16 [heads * 128][k]
    const uint16_t* wk;      // BF16 [128][k]; null: the keys are stored already
    const float* q_norm;
    const float* k_norm;
    const float* x;          // [n][k]
    const int32_t* pos;      // consecutive
    float* q;                // [n][heads][128], unless the queries go into a request
    half* ring;
    half* pooled;
    uint32_t* seq;           // requests sent, then those of each size, then two counters
    uint8_t* ask;            // the request, or null
    int32_t n, heads, k, ratio, ring_len, max_blocks, rope_dim;
    float eps;
    airun_rope_params rope;
};
#define INPUT_DIM 128
#define INPUT_WARPS 16
#define INPUT_ROWS (INPUT_DIM / INPUT_WARPS)
#define SEQ_STORED (SHARE_TOKENS + 1)   // blocks that stored a token's key ...
#define SEQ_DONE (SHARE_TOKENS + 2)     // ... and that are done, both 0 between launches

// Turns the block's row `v` to position `at` and gives the calling thread's element of it.
__device__ __forceinline__ float input_turned(const float* v, const int i, const airun_rope_params& rp, const int rope_dim,
                                              const int at) {
    const int half_ = rope_dim / 2;
    if (i >= rope_dim) return v[i];
    const int pair = i < half_ ? i : i - half_;
    float c, s;
    rope_cos_sin(rp, pair, rope_dim, at, &c, &s);
    return i < half_ ? v[pair] * c - v[pair + half_] * s : v[pair] * s + v[pair + half_] * c;
}

// A pass's indexer queries, normed and rotated, and its keys, stored and pooled
// as qsa_store_kernel and qsa_pool_kernel do. Those are seven small launches,
// each waiting for room beside the layer's large products; here it is one,
// whose blocks each take one token's row for one head, or for the key. The one
// that stores the last of the pass's keys pools the blocks they complete.
__global__ void __launch_bounds__(32 * INPUT_WARPS) qsa_inputs_kernel(const QsaInputs a) {
    AIRUN_PDL_WAIT();
    __shared__ float v[INPUT_DIM];
    __shared__ float red[32];
    __shared__ float inv;
    __shared__ int rows;
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x, lane = i % 32, warp = i / 32;
    const bool key = h == a.heads;
    const uint16_t* w = (key ? a.wk : a.wq + (size_t)h * INPUT_DIM * a.k) + (size_t)warp * INPUT_ROWS * a.k;
    const float4* x = (const float4*)(a.x + (size_t)t * a.k);
    {
        float s[INPUT_ROWS] = {};
        for (int j = lane; j < a.k / 8; j += 32) {
            const float4 lo = x[2 * j], hi = x[2 * j + 1];
#pragma unroll
            for (int r = 0; r < INPUT_ROWS; ++r) {
                const uint4 b = ((const uint4*)(w + (size_t)r * a.k))[j];
                float u = s[r];
                u = fmaf(bf16_to_f32((uint16_t)(b.x & 0xFFFF)), lo.x, u);
                u = fmaf(bf16_to_f32((uint16_t)(b.x >> 16)), lo.y, u);
                u = fmaf(bf16_to_f32((uint16_t)(b.y & 0xFFFF)), lo.z, u);
                u = fmaf(bf16_to_f32((uint16_t)(b.y >> 16)), lo.w, u);
                u = fmaf(bf16_to_f32((uint16_t)(b.z & 0xFFFF)), hi.x, u);
                u = fmaf(bf16_to_f32((uint16_t)(b.z >> 16)), hi.y, u);
                u = fmaf(bf16_to_f32((uint16_t)(b.w & 0xFFFF)), hi.z, u);
                s[r] = fmaf(bf16_to_f32((uint16_t)(b.w >> 16)), hi.w, u);
            }
        }
        const float sum = lane_sums<INPUT_ROWS, 32>(s);
        if (lane < INPUT_ROWS) v[warp * INPUT_ROWS + lane] = sum;
    }
    __syncthreads();
    const int p = a.pos[t], first = a.pos[0] / a.ratio, blocks = (a.pos[0] + a.n) / a.ratio - first;
    if (key) {
        if (i < INPUT_DIM) a.ring[(size_t)(p % a.ring_len) * INPUT_DIM + i] = __float2half(v[i]);
        // Its key is seen before it is counted.
        __threadfence();
        __syncthreads();
        if (i == 0) rows = atomicAdd(a.seq + SEQ_STORED, 1u) == (uint32_t)a.n - 1 ? min(blocks, a.max_blocks - first) : 0;
        __threadfence();
    } else if (i == 0) {
        rows = 1;
    }
    __syncthreads();
    const int n_rows = rows;
    for (int r = 0; r < n_rows; ++r) {
        const int b = first + r;
        if (key && i < INPUT_DIM) {
            float s = 0.0f;
            for (int j = 0; j < a.ratio; ++j) {
                const size_t at = (size_t)((b * a.ratio + j) % a.ring_len) * INPUT_DIM + i;
                const uint16_t raw = *(const volatile uint16_t*)(a.ring + at);
                half one;
                memcpy(&one, &raw, sizeof(one));
                s += __half2float(one);
            }
            v[i] = s * (1.0f / (float)a.ratio);
        }
        __syncthreads();
        const float mine = i < INPUT_DIM ? v[i] : 0.0f;
        const float ss = block_reduce_sum(mine * mine, red);
        if (i == 0) inv = rsqrtf(ss / (float)INPUT_DIM + a.eps);
        __syncthreads();
        if (i < INPUT_DIM) v[i] = mine * inv * (key ? a.k_norm : a.q_norm)[i];
        __syncthreads();
        float o = 0.0f;
        if (i < INPUT_DIM) {
            const int half_ = a.rope_dim / 2, pair = i < half_ ? i : i - half_;
            o = input_turned(v, i, a.rope, a.rope_dim, key ? b * a.ratio : i < a.rope_dim ? rope_position(a.rope, pair, t, p) : p);
        }
        __syncthreads();
        if (i < INPUT_DIM) {
            v[i] = o;
            if (key) *qsa_key_at(a.pooled, b, INPUT_DIM, i) = __float2half_rn(o);
            else if (a.q) a.q[(size_t)(t * a.heads + h) * INPUT_DIM + i] = o;
        }
        __syncthreads();
        if (a.ask && i < INPUT_DIM / 8) {
            // The queries of all tokens first, then the keys of the blocks.
            const float* e = v + 8 * i;
            ((uint4*)(a.ask + SHARE_ROWS))[(key ? a.n * a.heads + r : t * a.heads + h) * (INPUT_DIM / 8) + i] =
                make_uint4(f2_pack(e[0], e[1]), f2_pack(e[2], e[3]), f2_pack(e[4], e[5]), f2_pack(e[6], e[7]));
        }
        __syncthreads();
    }
    // What every block wrote is seen before it is counted, and the last of them
    // sends the request on its way.
    if (a.ask) __threadfence_system(); else __threadfence();
    __syncthreads();
    if (i == 0 && atomicAdd(a.seq + SEQ_DONE, 1u) == gridDim.x * gridDim.y - 1) {
        a.seq[SEQ_STORED] = 0;
        a.seq[SEQ_DONE] = 0;
        if (a.ask) {
            __threadfence_system();
            const QsaAsk head = {a.seq[0] + 1, a.pos[0], a.n, blocks};
            a.seq[0] = head.number;
            a.seq[a.n] += 1;
            *(uint4*)a.ask = *(const uint4*)&head;
        }
    }
}

// ---------------------------------------------------------------------------
// The search
// ---------------------------------------------------------------------------

// Home: the queries, normed and rotated, and the keys of the blocks whose last
// token is in this pass. `seq`: requests sent, then those of each size. One block.
__global__ void qsa_ask_kernel(const float* __restrict__ q, const half* __restrict__ pooled, const int32_t* __restrict__ pos,
                               const int n, const int heads_dim, const int dim, const int ratio, uint32_t* __restrict__ seq,
                               uint8_t* __restrict__ ask) {
    AIRUN_PDL_WAIT();
    const int first = pos[0] / ratio, blocks = (pos[0] + n) / ratio - first, eighths = n * heads_dim / 8;
    uint4* out = (uint4*)(ask + SHARE_ROWS);
    for (int i = threadIdx.x; i < eighths; i += blockDim.x) {
        const float2* v = (const float2*)q + 4 * i;
        out[i] = make_uint4(f2_pack(v[0].x, v[0].y), f2_pack(v[1].x, v[1].y), f2_pack(v[2].x, v[2].y), f2_pack(v[3].x, v[3].y));
    }
    for (int i = threadIdx.x; i < blocks * dim / 8; i += blockDim.x)
        out[eighths + i] = *(const uint4*)qsa_key_at(pooled, first + i / (dim / 8), dim, i % (dim / 8) * 8);
    // Every thread's stores reach host memory before the number does.
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const QsaAsk a = {seq[0] + 1, pos[0], n, blocks};
        seq[0] = a.number;
        seq[n] += 1;
        *(uint4*)ask = *(const uint4*)&a;
    }
}

// The other GPU: waits for the next request, and takes its queries and
// positions into `q` and `pos` and the new keys into its copy. A request that
// never comes leaves positions that see nothing. One block.
__global__ void qsa_asked_kernel(float* __restrict__ q, int32_t* __restrict__ pos, half* __restrict__ pooled, const int n,
                                 const int heads_dim, const int dim, const int ratio, const int max_blocks,
                                 uint32_t* __restrict__ seq, const uint8_t* __restrict__ ask, uint8_t* __restrict__ mbox) {
    AIRUN_PDL_WAIT();
    __shared__ QsaAsk a;
    const int i = threadIdx.x;
    if (i == 0) {
        const uint32_t s = seq[0] + 1;
        seq[0] = s;
        seq[n] += 1;
        const bool ok = pool_wait_at((const volatile unsigned int*)ask, s, mbox, POOL_NO_QUESTION);
        *(uint4*)&a = __ldcv((const uint4*)ask);
        if (!ok || a.tokens != n) { a.pos = -1; a.blocks = 0; a.tokens = 0; }
    }
    __syncthreads();
    if (i < n) pos[i] = a.tokens ? a.pos + i : -1;
    if (a.tokens == 0) return;
    // __ldcv: fetched again, never a cached line of an earlier request.
    const uint4* in = (const uint4*)(ask + SHARE_ROWS);
    const int eighths = n * heads_dim / 8, all = eighths + a.blocks * dim / 8, step = blockDim.x;
    for (int j = i; j < all; j += 2 * step) {
        uint4 v[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) if (j + u * step < all) v[u] = __ldcv(in + j + u * step);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int at = j + u * step;
            if (at >= all) continue;
            if (at < eighths) {
                const half2* h = (const half2*)&v[u];
#pragma unroll
                for (int k = 0; k < 4; ++k) ((float2*)q)[4 * at + k] = __half22float2(h[k]);
                continue;
            }
            const int c = at - eighths, b = a.pos / ratio + c / (dim / 8);
            if (b < max_blocks) *(uint4*)qsa_key_at(pooled, b, dim, c % (dim / 8) * 8) = v[u];
        }
    }
}

// The other GPU: the lists of cells (qsa_select_kernel) as the blocks they are
// of. One block, a thread a piece.
__global__ void qsa_tell_kernel(const int32_t* __restrict__ lists, const int list_stride, const int32_t* __restrict__ pos,
                                const int n, const int ratio, const int width, const uint32_t* __restrict__ seq,
                                QsaPiece* __restrict__ out) {
    AIRUN_PDL_WAIT();
    const int pieces = share_pieces(ratio, width);
    const uint16_t mark = share_mark(seq[n]);
    for (int i = threadIdx.x; i < n * pieces; i += blockDim.x) {
        const int qi = i / pieces, from = i % pieces * SHARE_IDS, n_vis = pos[qi] + 1;
        const QsaBudget b = share_budget(n_vis, ratio, width);
        const int32_t* cells = lists + (size_t)qi * list_stride + 1;
        QsaPiece p = {};
        int whole = 0;
#pragma unroll
        for (int k = 0; k < SHARE_IDS; ++k) {
            if (n_vis <= width || from + k >= b.want) break;
            // Past the short block a block's cells begin before k * ratio.
            const int c = cells[(from + k) * ratio];
            p.id[k] = (uint16_t)(c / ratio);
            whole += c % ratio == 0;
        }
        p.mark = mark | (uint16_t)(whole << 13);
        ((uint4*)out)[i] = *(const uint4*)&p;
    }
}

// Home: waits for the answer and writes each query's cells as
// qsa_select_kernel does: row qi of `lists`, [count - 1, cells ascending]. A
// block a query.
__global__ void qsa_told_kernel(int32_t* __restrict__ lists, const int list_stride, const int32_t* __restrict__ pos,
                                const int n, const int ratio, const int width, const uint32_t* __restrict__ seq,
                                const QsaPiece* __restrict__ in, uint8_t* __restrict__ mbox) {
    AIRUN_PDL_WAIT();
    extern __shared__ uint16_t id[];   // [pieces * SHARE_IDS]
    __shared__ int whole;
    const int pieces = share_pieces(ratio, width), qi = blockIdx.x, i = threadIdx.x;
    const uint16_t mark = share_mark(seq[n]);
    int32_t* list = lists + (size_t)qi * list_stride;
    in += (size_t)qi * pieces;
    if (i == 0) whole = 0;
    __syncthreads();
    // One thread waits for the last piece, then each takes its own: the link has
    // other work than a whole block asking.
    const auto take = [&](const int j) {
        QsaPiece p = {};
        const unsigned long long t0 = now_ns();
        for (int k = 0; ; ++k) {
            *(uint4*)&p = __ldcv((const uint4*)in + j);
            if ((p.mark & 0x1FFFu) == mark) break;
            if ((k & 63) == 63
                && !pool_hopes((volatile unsigned int*)(mbox + POOL_STOP), t0, POOL_NO(POOL_NO_CELLS, 0))) return QsaPiece{};
        }
        return p;
    };
    if (i == 0) take(pieces - 1);
    __syncthreads();
    for (int j = i; j < pieces; j += blockDim.x) {
        const QsaPiece p = take(j);
#pragma unroll
        for (int k = 0; k < SHARE_IDS; ++k) id[j * SHARE_IDS + k] = p.id[k];
        atomicAdd(&whole, p.mark >> 13);
    }
    __syncthreads();
    const int p = pos[qi], n_vis = p + 1, tail = n_vis / ratio * ratio;
    if (n_vis <= width) {   // everything is visible
        if (i == 0) list[0] = p;
        for (int j = i; j < n_vis; j += blockDim.x) list[1 + j] = j;
        return;
    }
    const QsaBudget b = share_budget(n_vis, ratio, width);
    for (int k = i; k < b.want; k += blockDim.x) {
        const int cells = k == whole - 1 ? b.last : ratio, at = k * ratio - (k >= whole ? ratio - b.last : 0);
        for (int c = 0; c < cells; ++c) if (at + c < b.cells) list[1 + at + c] = (int)id[k] * ratio + c;
    }
    for (int j = tail + i; j < n_vis; j += blockDim.x) list[1 + b.cells + (j - tail)] = j;
    if (i == 0) list[0] = width - 1;
}

extern "C" {

// Bytes of a request and its answer in the mailbox, 0 where the shapes are not
// taken: more blocks than an id can name, or keys of other lengths.
uint64_t airun_qsa_share_bytes(int32_t heads, int32_t dim, int32_t ratio, int32_t width, int32_t max_blocks) {
    if (heads <= 0 || dim <= 0 || dim % 32 || dim > 1024 || ratio <= 0 || width < ratio || max_blocks > SHARE_BLOCKS) return 0;
    const int pieces = share_pieces(ratio, width);
    return (share_answer_at(heads * dim, dim, pieces, SHARE_TOKENS + 1) + 255) & ~(uint64_t)255;
}

// 1 when airun_qsa_inputs takes these shapes.
int32_t airun_qsa_inputs_takes(int32_t n, int32_t heads, int32_t dim, int32_t k, int32_t ratio, int32_t ring_len,
                               int32_t rope_dim) {
    return n >= 1 && n <= SHARE_TOKENS && heads >= 1 && heads <= 16 && dim == INPUT_DIM && k > 0 && k % 256 == 0
        && ratio >= 1 && ring_len >= n + ratio && rope_dim >= 0 && rope_dim <= dim && rope_dim % 2 == 0;
}

airun_status airun_qsa_inputs(const QsaInputs* a, cudaStream_t stream) {
    if (!airun_qsa_inputs_takes(a->n, a->heads, INPUT_DIM, a->k, a->ratio, a->ring_len, a->rope_dim) || (a->ask && !a->wk)
        || (((uintptr_t)a->wq | (uintptr_t)a->wk | (uintptr_t)a->x) & 15) != 0) return AIRUN_ERR_BAD_ARG;
    qsa_inputs_kernel<<<dim3(a->n, a->heads + (a->wk ? 1 : 0)), 32 * INPUT_WARPS, 0, stream>>>(*a);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_qsa_ask(const void* q, const void* pooled, const void* pos, int32_t n, int32_t heads, int32_t dim,
                           int32_t ratio, void* seq, void* ask, cudaStream_t stream) {
    if (n < 1 || n > SHARE_TOKENS || ratio <= 0 || dim % 32) return AIRUN_ERR_BAD_ARG;
    qsa_ask_kernel<<<1, 256, 0, stream>>>((const float*)q, (const half*)pooled, (const int32_t*)pos, n, heads * dim, dim,
                                          ratio, (uint32_t*)seq, (uint8_t*)ask);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_qsa_asked(void* q, void* pos, void* pooled, int32_t n, int32_t heads, int32_t dim, int32_t ratio,
                             int32_t max_blocks, void* seq, const void* ask, void* mbox, cudaStream_t stream) {
    if (n < 1 || n > SHARE_TOKENS || ratio <= 0 || dim % 32) return AIRUN_ERR_BAD_ARG;
    qsa_asked_kernel<<<1, 256, 0, stream>>>((float*)q, (int32_t*)pos, (half*)pooled, n, heads * dim, dim, ratio, max_blocks,
                                            (uint32_t*)seq, (const uint8_t*)ask, (uint8_t*)mbox);
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_qsa_tell(const void* lists, int32_t list_stride, const void* pos, int32_t n, int32_t heads, int32_t dim,
                            int32_t ratio, int32_t width, const void* seq, void* ask, cudaStream_t stream) {
    if (n < 1 || n > SHARE_TOKENS || ratio <= 0 || list_stride <= width) return AIRUN_ERR_BAD_ARG;
    const int pieces = share_pieces(ratio, width);
    qsa_tell_kernel<<<1, 1024, 0, stream>>>((const int32_t*)lists, list_stride, (const int32_t*)pos, n, ratio, width,
        (const uint32_t*)seq, (QsaPiece*)((uint8_t*)ask + share_answer_at(heads * dim, dim, pieces, n)));
    AIRUN_CHECK_LAUNCH();
}

airun_status airun_qsa_told(void* lists, int32_t list_stride, const void* pos, int32_t n, int32_t heads, int32_t dim,
                            int32_t ratio, int32_t width, const void* seq, const void* ask, void* mbox, cudaStream_t stream) {
    if (n < 1 || n > SHARE_TOKENS || ratio <= 0 || list_stride <= width) return AIRUN_ERR_BAD_ARG;
    const int pieces = share_pieces(ratio, width);
    qsa_told_kernel<<<n, 256, pieces * SHARE_IDS * sizeof(uint16_t), stream>>>((int32_t*)lists, list_stride,
        (const int32_t*)pos, n, ratio, width, (const uint32_t*)seq,
        (const QsaPiece*)((const uint8_t*)ask + share_answer_at(heads * dim, dim, pieces, n)), (uint8_t*)mbox);
    AIRUN_CHECK_LAUNCH();
}

}  // extern "C"

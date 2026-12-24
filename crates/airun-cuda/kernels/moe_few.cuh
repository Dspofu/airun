// MoE passes of a few tokens (decode steps, speculative verifies) whose
// experts live in several places: this GPU, another one (pool.cu), RAM.
//
// The tokens of a verify share a third of their experts. The kernels per
// (token, expert) pair in moe.cu read and decode a shared one once per token,
// and decoding a codebook type is most of what an expert costs. Here the
// routed slots are first grouped by expert (MoeWork), and each expert's rows
// are decoded once for all the tokens that take it.
//
// Included by moe.cu and pool.cu.

#pragma once

#include "vecdotq.cuh"

#define MOE_FEW_TOKENS 8
#define MOE_FEW_SLOTS 128      // routed slots (tokens * top_k) a pass can have
#define MOE_ITEM_USERS 4

// One expert and up to MOE_ITEM_USERS of the slots routed to it; an expert
// with more has several items. 64 bytes.
struct MoeItem {
    unsigned long long at[3];   // where its gate, up and down are
    int32_t expert, users;
    int32_t slot[MOE_ITEM_USERS];
    float weight[MOE_ITEM_USERS];
};

struct MoeWork {
    int32_t n;
    int32_t sent;     // blocks done sending the other GPU's answer
    int32_t asked;    // experts the CPU was asked for
    // Of as many tokens, from the other GPU: sent by it, taken by the home. They
    // go on from request to request, so what holds a MoeWork starts out zeroed.
    unsigned int answers[MOE_FEW_TOKENS + 1];
    int32_t next;     // lines of the other GPU's answer taken by a block
    int32_t pad[3];
    float shared[MOE_FEW_TOKENS];   // how much of the shared expert each token takes
    int32_t arrived;  // of the others' answers to this request
    int32_t pad2[7];
    MoeItem item[MOE_FEW_SLOTS];
};
static_assert(sizeof(MoeItem) == 64 && sizeof(MoeWork) == 128 + 64 * MOE_FEW_SLOTS, "sized in airun-cuda/src/hybrid.rs");

// A bit per slot.
#define MOE_SLOT_WORDS (MOE_FEW_SLOTS / 32)
struct MoeBits {
    uint32_t w[MOE_SLOT_WORDS];
};

// The bits of word `k` that come before bit `i` of them all.
__device__ __forceinline__ uint32_t bits_before(const uint32_t w, const int k, const int i) {
    const int at = i - 32 * k;
    return at >= 32 ? w : at > 0 ? w & ((1u << at) - 1) : 0u;
}

// The slots with the expert of the calling thread's own, one thread a slot.
struct MoeSame {
    MoeBits bits;
    int rank, count;   // how many of them come before it, and how many there are
};
__device__ __forceinline__ MoeSame moe_same(const int32_t* expert, const int slots) {
    MoeSame s = {};
    const int i = threadIdx.x;
    if (i >= slots) return s;
    const int e = expert[i];
    for (int k = 0; 32 * k < slots; ++k) {
        uint32_t w = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) w |= (uint32_t)(expert[32 * k + j] == e) << j;
        w = bits_before(w, k, slots);
        s.bits.w[k] = w;
        s.count += __popc(w);
        s.rank += __popc(bits_before(w, k, i));
    }
    return s;
}

// Sets bit i of shared `b` to thread i's `yes`. Every thread of the block
// calls it; the bits are there after a barrier.
__device__ __forceinline__ void moe_vote(MoeBits& b, const bool yes) {
    const uint32_t w = __ballot_sync(0xffffffffu, yes);
    if (threadIdx.x % 32 == 0 && threadIdx.x / 32 < MOE_SLOT_WORDS) b.w[threadIdx.x / 32] = w;
}
__device__ __forceinline__ int moe_votes(const MoeBits& b, const int before = MOE_FEW_SLOTS) {
    int n = 0;
#pragma unroll
    for (int k = 0; k < MOE_SLOT_WORDS; ++k) n += __popc(bits_before(b.w[k], k, before));
    return n;
}

// Whether the thread's slot, computed here if `mine`, is the first of an item.
__device__ __forceinline__ bool moe_leads(const MoeSame& s, const bool mine) {
    return mine && s.rank % MOE_ITEM_USERS == 0;
}

// Puts the thread's slot in its item in `w`; `leads` has every slot's moe_leads.
__device__ __forceinline__ void moe_enlist(MoeWork* w, const MoeBits& leads, const MoeSame& s, const int expert,
                                           const float weight, const unsigned long long* const* tab) {
    const int i = threadIdx.x, back = s.rank % MOE_ITEM_USERS;
    // The item's first slot: `back` places before this one among the expert's.
    int lead = i;
    for (int b = 0; b < back; ++b) {
        for (int k = lead / 32; k >= 0; --k) {
            const uint32_t before = bits_before(s.bits.w[k], k, lead);
            if (!before) continue;
            lead = 32 * k + 31 - __clz(before);
            break;
        }
    }
    MoeItem* it = w->item + moe_votes(leads, lead);
    it->slot[back] = i;
    it->weight[back] = weight;
    if (back == 0) {
        it->expert = expert;
        it->users = min(MOE_ITEM_USERS, s.count - s.rank);
        for (int k = 0; k < 3; ++k) it->at[k] = tab[k][expert];
    }
}

// 32 floats, one per lane of the calling warp, as int8 with their scale and
// scaled sum (moe_quantize_q8a_kernel in moe.cu).
__device__ __forceinline__ void quantize_group_of(const float v, block_q8a* __restrict__ o) {
    const int lane = threadIdx.x % 32;
    float amax = fabsf(v);
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, i));
    const float d = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    const int qi = __float2int_rn(v * id);
    int sum = qi;
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, i);
    o->qs[lane] = (int8_t)qi;
    if (lane == 0) o->ds = __floats2half2_rn(d, d * (float)sum);
}
__device__ __forceinline__ void quantize_group(const float* __restrict__ h, block_q8a* __restrict__ o) {
    quantize_group_of(h[threadIdx.x % 32], o);
}

// ---------------------------------------------------------------------------
// A group's codes, decoded once
// ---------------------------------------------------------------------------

// Signed bytes of a group's 32 weights, the scales of its halves and what the
// types with a minimum subtract per unit of the activations' sum.
struct moe_codes {
    int v[8];
    float w0, w1, m;
};

// `two`: the halves have scales of their own; `min`: m counts. The decoding is
// the matching vdot_* (vecdotq.cuh), whose value moe_dot returns.
template <int TYPE> struct moe_decode { static constexpr bool ok = false, two = false, min = false; };

template <int TYPE>
__device__ __forceinline__ float moe_dot(const moe_codes& c, const block_q8a* a) {
    const int* aw = (const int*)a->qs;
    const float2 ds = __half22float2(a->ds);
    float s;
    if constexpr (moe_decode<TYPE>::two) {
        int d0 = 0, d1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { d0 = __dp4a(c.v[i], aw[i], d0); d1 = __dp4a(c.v[4 + i], aw[4 + i], d1); }
        s = ds.x * (c.w0 * (float)d0 + c.w1 * (float)d1);
    } else {
        int d = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) d = __dp4a(c.v[i], aw[i], d);
        s = ds.x * c.w0 * (float)d;
    }
    if constexpr (moe_decode<TYPE>::min) s -= c.m * ds.y;
    return s;
}

template <int TYPE> struct moe_decode_grid {
    static constexpr bool ok = true, two = TYPE == AIRUN_TYPE_IQ2_S, min = false;
    __device__ static __forceinline__ void run(const uint8_t* wr, int g, moe_codes& c) {
        q8codes q;
        q8decode<TYPE>::run(wr, g, q);
#pragma unroll
        for (int i = 0; i < 8; ++i) c.v[i] = q.v[i];
        c.w0 = q.w0;
        c.w1 = q.w1;
    }
};
template <> struct moe_decode<AIRUN_TYPE_IQ2_S> : moe_decode_grid<AIRUN_TYPE_IQ2_S> {};
template <> struct moe_decode<AIRUN_TYPE_IQ3_XXS> : moe_decode_grid<AIRUN_TYPE_IQ3_XXS> {};
template <> struct moe_decode<AIRUN_TYPE_IQ3_S> : moe_decode_grid<AIRUN_TYPE_IQ3_S> {};

template <> struct moe_decode<AIRUN_TYPE_IQ4_NL> {
    static constexpr bool ok = true, two = false, min = false;
    __device__ static __forceinline__ void run(const uint8_t* wr, int g, moe_codes& c) {
        const block_iq4_nl* b = (const block_iq4_nl*)wr + g;
        uint32_t q[4];
        load_16b_align2(b->qs, q);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t lo, hi;
            iq4_codes8(q[j], lo, hi);
            c.v[j] = (int)lo;
            c.v[4 + j] = (int)hi;
        }
        c.w0 = __half2float(b->d);
    }
};

template <> struct moe_decode<AIRUN_TYPE_IQ4_XS> {
    static constexpr bool ok = true, two = false, min = false;
    __device__ static __forceinline__ void run(const uint8_t* wr, int g, moe_codes& c) {
        const block_iq4_xs* b = (const block_iq4_xs*)(wr + (size_t)(g / 8) * sizeof(block_iq4_xs));
        const int sub = g % 8;
        const int ls = ((b->scales_l[sub / 2] >> (4 * (sub % 2))) & 0x0F) | (((b->scales_h >> (2 * sub)) & 3) << 4);
        const uint2 q01 = *(const uint2*)(b->qs + sub * 16);
        const uint2 q23 = *(const uint2*)(b->qs + sub * 16 + 8);
        const uint32_t q[4] = {q01.x, q01.y, q23.x, q23.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t lo, hi;
            iq4_codes8(q[j], lo, hi);
            c.v[j] = (int)lo;
            c.v[4 + j] = (int)hi;
        }
        c.w0 = __half2float(b->d) * (float)(ls - 32);
    }
};

template <> struct moe_decode<AIRUN_TYPE_Q2_0> {
    static constexpr bool ok = true, two = false, min = false;
    __device__ static __forceinline__ void run(const uint8_t* wr, int g, moe_codes& c) {
        const block_q2_0* b = (const block_q2_0*)wr + g / 2;
        const uint8_t* q = b->qs + (g & 1) * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w2 = *(const uint16_t*)(q + 2 * i);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t k = (w2 >> (8 * h)) & 0xFF;
                const uint32_t v = (k | (k << 6) | (k << 12) | (k << 18)) & 0x03030303u;
                c.v[2 * i + h] = (int)__vsub4(v, 0x01010101u);
            }
        }
        c.w0 = __half2float(b->d);
    }
};

template <> struct moe_decode<AIRUN_TYPE_Q8_0> {
    static constexpr bool ok = true, two = false, min = false;
    __device__ static __forceinline__ void run(const uint8_t* wr, int g, moe_codes& c) {
        const block_q8_0* b = (const block_q8_0*)wr + g;
        load_32b_align2(b->qs, (uint32_t*)c.v);
        c.w0 = __half2float(b->d);
    }
};

template <> struct moe_decode<AIRUN_TYPE_Q4_K> {
    static constexpr bool ok = true, two = false, min = true;
    __device__ static __forceinline__ void run(const uint8_t* wr, int g, moe_codes& c) {
        const int sub = g % 8;
        const block_q4_K* b = (const block_q4_K*)(wr + (size_t)(g / 8) * sizeof(block_q4_K));
        float d, dmin;
        uint8_t sc, m;
        load_k_header(b, sub, &d, &dmin, &sc, &m);
        uint32_t w[8];
        load_32b_align16(b->qs + (sub / 2) * 32, w);
        const int shift = (sub & 1) ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) c.v[i] = (int)((w[i] >> shift) & 0x0F0F0F0Fu);
        c.w0 = d * (float)sc;
        c.m = dmin * (float)m;
    }
};

template <> struct moe_decode<AIRUN_TYPE_Q5_K> {
    static constexpr bool ok = true, two = false, min = true;
    __device__ static __forceinline__ void run(const uint8_t* wr, int g, moe_codes& c) {
        const int sub = g % 8;
        const block_q5_K* b = (const block_q5_K*)(wr + (size_t)(g / 8) * sizeof(block_q5_K));
        float d, dmin;
        uint8_t sc, m;
        load_k_header(b, sub, &d, &dmin, &sc, &m);
        uint32_t w[8], h[8];
        load_32b_align16(b->qs + (sub / 2) * 32, w);
        load_32b_align16(b->qh, h);
        const int shift = (sub & 1) ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            c.v[i] = (int)(((w[i] >> shift) & 0x0F0F0F0Fu) | (((h[i] >> sub) & 0x01010101u) << 4));
        c.w0 = d * (float)sc;
        c.m = dmin * (float)m;
    }
};

template <> struct moe_decode<AIRUN_TYPE_Q6_K> {
    static constexpr bool ok = true, two = true, min = false;
    __device__ static __forceinline__ void run(const uint8_t* wr, int g, moe_codes& c) {
        const int sub = g % 8, half_ = sub / 4, quarter = sub % 4;
        const block_q6_K* b = (const block_q6_K*)(wr + (size_t)(g / 8) * sizeof(block_q6_K));
        const int8_t* sc = b->scales + half_ * 8 + quarter * 2;
        const int shift = quarter * 2, loshift = (quarter >= 2) ? 4 : 0;
        uint32_t wl[8], wh[8];
        load_32b_align2(b->ql + half_ * 64 + (quarter & 1) * 32, wl);
        load_32b_align2(b->qh + half_ * 32, wh);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t lo = (wl[i] >> loshift) & 0x0F0F0F0Fu;
            const uint32_t hi = ((wh[i] >> shift) & 0x03030303u) << 4;
            c.v[i] = (int)__vsub4(lo | hi, 0x20202020u);
        }
        const float d = __half2float(b->d);
        c.w0 = d * (float)sc[0];
        c.w1 = d * (float)sc[1];
    }
};

template <> struct moe_decode<AIRUN_TYPE_NVFP4> {
    static constexpr bool ok = true, two = true, min = false;
    __device__ static __forceinline__ void run(const uint8_t* wr, int g, moe_codes& c) {
        const block_nvfp4* b = (const block_nvfp4*)wr + g / 2;
        const uint32_t* q = (const uint32_t*)(b->qs + (g & 1) * 16);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t lo0, hi0, lo1, hi1;
            fp4_codes8(q[h * 2 + 0], lo0, hi0);
            fp4_codes8(q[h * 2 + 1], lo1, hi1);
            c.v[h * 4 + 0] = (int)lo0;
            c.v[h * 4 + 1] = (int)lo1;
            c.v[h * 4 + 2] = (int)hi0;
            c.v[h * 4 + 3] = (int)hi1;
        }
        c.w0 = ue4m3_to_f32(b->d[(g & 1) * 2]);
        c.w1 = ue4m3_to_f32(b->d[(g & 1) * 2 + 1]);
    }
};

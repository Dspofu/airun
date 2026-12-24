// Rows of a product on their way across another GPU's slow link: that GPU sends
// them while it computes them, line by line (moe_few.cu).

#pragma once

#include "mailbox.cuh"

// They take longer to cross than to compute. A line is LINE_ROWS values of each
// token, two 16-byte pieces a token: a mark, half of the values as integers of
// LINE_BITS and half of the exponent of their unit. The rounding is a quarter of
// what the quantized activations go through, and a line of four tokens fills one
// packet on the link.
//
// A piece is one store and one load, so its mark tells whoever waits for it that
// all of it is there: no fence and no second word to wait for. An answer's
// pieces are marked with its number (line_mark); every answer of as many tokens
// writes the same pieces (line_area), so one from before has another mark.
#define LINE_ROWS 24
#define LINE_BITS 10
#define LINE_BAD (-128)       // the exponent of values that are not numbers

struct alignas(16) LinePiece {   // bits 0..3 the mark, 4 + LINE_BITS * i value i, 124..127 the exponent's half
    uint32_t w[4];
};

__device__ __forceinline__ uint32_t line_mark(const unsigned int answer) { return answer % 15 + 1; }

// Bytes of a pass of `n_tokens` tokens' lines of `n_rows` rows, and where they
// start in memory shared by passes of 1, 2, ... tokens.
static __host__ __device__ size_t line_bytes(const int n_tokens, const int n_rows) {
    return (size_t)((n_rows + LINE_ROWS - 1) / LINE_ROWS) * n_tokens * 2 * sizeof(LinePiece);
}
static __host__ __device__ size_t line_area(const int n_tokens, const int n_rows) {
    return line_bytes(1, n_rows) * (size_t)(n_tokens * (n_tokens - 1) / 2);
}

// The exponent of token t's values v[row][t] and, in `unit`, what they are
// multiplied by to be integers.
template <int NT>
__device__ __forceinline__ int line_exponent(const float (*v)[NT], const int t, float& unit) {
    float m = 0.0f;
    bool bad = false;
#pragma unroll
    for (int i = 0; i < LINE_ROWS; ++i) { m = fmaxf(m, fabsf(v[i][t])); bad |= !isfinite(v[i][t]); }
    // m / 2^e is in [2^(LINE_BITS - 2), 2^(LINE_BITS - 1)).
    const int e = bad ? LINE_BAD : m > 1e-34f ? ilogbf(m) - (LINE_BITS - 2) : 0;
    unit = bad || m <= 1e-34f ? 0.0f : __uint_as_float((unsigned)(127 - e) << 23);
    return e;
}

// Word `w` of piece `half` of token t's values.
template <int NT>
__device__ __forceinline__ uint32_t line_word(const float (*v)[NT], const int t, const float unit, const int e,
                                              const int half, const int w, const uint32_t mark) {
    const int top = (1 << (LINE_BITS - 1)) - 1;
    uint32_t out = w == 0 ? mark : w == 3 ? ((uint32_t)e >> (4 * half) & 0xFu) << 28 : 0u;
    for (int i = max(0, (32 * w - 4) / LINE_BITS); i < LINE_ROWS / 2; ++i) {
        const int at = 4 + LINE_BITS * i - 32 * w;
        if (at >= 32) break;
        if (at <= -LINE_BITS) continue;
        const uint32_t q = (uint32_t)min(max(__float2int_rn(v[half * (LINE_ROWS / 2) + i][t] * unit), -top), top)
            & ((1u << LINE_BITS) - 1);
        out |= at >= 0 ? q << at : q >> -at;
    }
    return out;
}

// What the values of a pair of pieces are multiplied by: NaN for those that
// were not numbers.
__device__ __forceinline__ float line_scale(const uint4& a, const uint4& b) {
    const int e = (int)(int8_t)(a.w >> 28 | (b.w >> 28) << 4);
    return e == LINE_BAD ? NAN : __uint_as_float((unsigned)(127 + e) << 23);
}

__device__ __forceinline__ float line_value(const uint4& p, const int i, const float scale) {
    const uint32_t* w = &p.x;
    const int at = 4 + LINE_BITS * i, s = at & 31;
    const uint32_t q = __funnelshift_rc(w[at >> 5], s > 32 - LINE_BITS ? w[(at >> 5) + 1] : 0u, s);
    return (float)((int)(q << (32 - LINE_BITS)) >> (32 - LINE_BITS)) * scale;
}

// Waits for the two pieces of unit `u` (a token of a line) of an
// answer marked `mark`. False as pool_wait.
__device__ inline bool line_wait(const uint4* pieces, const int u, const uint32_t mark, uint8_t* mbox, uint4& a, uint4& b,
                                 const unsigned int rest = 0) {
    const unsigned long long t0 = now_ns();
    for (int k = 0; ; ++k) {
        // __ldcv: fetched again, never a cached line.
        a = __ldcv(pieces + 2 * u);
        b = __ldcv(pieces + 2 * u + 1);
        if ((a.x & 0xFu) == mark && (b.x & 0xFu) == mark) return true;
        if (rest) { const unsigned long long t = now_ns(); while (now_ns() - t < rest) {} }
        if ((k & 63) == 63
            && !pool_hopes((volatile unsigned int*)(mbox + POOL_STOP), t0, POOL_NO(POOL_NO_ANSWER, mark << 16 | u))) return false;
    }
}

// An answer of n_rows rows into y, [n_tokens][stride], as its lines come; zeros
// for those that do not (the host sees POOL_STOP). Every thread of a block calls it.
__device__ inline void line_take(float* __restrict__ y, const int n_rows, const int stride, const int n_tokens,
                                 const uint32_t mark, uint8_t* __restrict__ mbox, const size_t lines_at) {
    const uint4* in = (const uint4*)(mbox + lines_at);
    const int i = threadIdx.x, step = blockDim.x, units = (n_rows + LINE_ROWS - 1) / LINE_ROWS * n_tokens;
    for (int from = 0; from < units; from += step) {
        // One thread waits for the round's last line, then each takes a token of
        // a line: the link has other work than a whole block asking.
        uint4 a, b;
        if (i == 0) line_wait(in, min(from + step, units) - 1, mark, mbox, a, b);
        __syncthreads();
        const int u = from + i, row = u / n_tokens * LINE_ROWS;
        if (u >= units) continue;
        const float scale = line_wait(in, u, mark, mbox, a, b, 1000) ? line_scale(a, b) : 0.0f;
        float4* o = (float4*)(y + (size_t)(u % n_tokens) * stride + row);
#pragma unroll
        for (int q = 0; q < LINE_ROWS / 4; ++q) {
            const uint4& p = q < LINE_ROWS / 8 ? a : b;
            const int v = q % (LINE_ROWS / 8) * 4;
            if (row + 4 * q < n_rows) o[q] = make_float4(line_value(p, v, scale), line_value(p, v + 1, scale),
                                                         line_value(p, v + 2, scale), line_value(p, v + 3, scale));
        }
    }
}

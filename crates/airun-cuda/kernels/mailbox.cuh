// Memory the GPUs, the CPU and the host's bookkeeping share while experts of one
// layer are computed in several places: the CPU's mailbox (moe.cu,
// moe_few.cu), the other GPU's (pool.cu, moe_few.cu) and the expert moves.

#pragma once

#include "vecdotq.cuh"

__device__ __forceinline__ unsigned long long now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// ---------------------------------------------------------------------------
// The CPU's requests (airun-core/src/moe_cpu.rs)
// ---------------------------------------------------------------------------

// A mailbox in mapped pinned memory; byte offsets mirrored in moe_cpu.rs.
// A request is one pass of up to MBOX_TOKENS tokens: their rows, the routed
// experts the CPU takes (each listed once, however many of the tokens route
// to it) and, per routed slot (token * top_k + j), which of them it is.
#define MBOX_SEQ   0      // u32, GPU -> CPU, written last
#define MBOX_LAYER 4      // i32
#define MBOX_N     8      // i32: experts listed; mode 2: u32, the pass
#define MBOX_MODE  12     // i32: 0 a pass of few tokens (this layout), 1 a prompt batch (moe_cpu_plan's area),
                          // 2 a pass of few tokens in slots of its own (CpuSlot): 2 | tokens << 8 | top_k << 16
#define MBOX_LATE  16     // u32: requests the GPU computed itself, the CPU being late
#define MBOX_T     20     // i32: tokens
#define MBOX_K     24     // i32: routed slots per token (top_k)
#define MBOX_ERR   28     // u32: a request the CPU could not serve
#define MBOX_PAIR_NS 32   // f32, CPU -> GPU: measured CPU time of a (token, expert) pair, ns; 0 not yet known
#define MBOX_EXPERT_NS 36 // f32, CPU -> GPU: measured CPU time per expert of a request, ns
#define MBOX_NP    40     // i32: pairs of a prompt request
#define MBOX_HOST  44     // i32: host-side experts the prompt batch routed to, the CPU's or not ...
#define MBOX_HOSTP 48     // i32: ... and their pairs (for AIRUN_MOE_CPU_STATS)
#define MBOX_PERR  52     // u32: a prompt request the CPU could not serve (MBOX_ERR's for prompts)
#define MBOX_PLATE 56     // u32: prompt layers the GPU read from RAM, the CPU being late (MBOX_LATE's)
#define MBOX_ROWED 60     // u32, GPU -> CPU, mode 2: the last pass whose rows are there
#define MBOX_EXPERTS 128
#define MBOX_PAIRS 128    // slots (tokens * top_k) a request can have
#define MBOX_TOKENS 16
#define MBOX_ADDR  64     // u64 [MBOX_EXPERTS][3]: gate, up, down as the tables give them
#define MBOX_PE    3136   // i32 [MBOX_PAIRS]: the slot's listed expert, -1 when not the CPU's
#define MBOX_PW    3648   // f32 [MBOX_PAIRS]: the slot's routing weight
#define MBOX_GS    4160   // f32 [MBOX_EXPERTS]: the gate's scale of each listed expert (ModelOpt), else 1
#define MBOX_DONE  4672   // u32, CPU -> GPU, written last
#define MBOX_X     4736   // f32 [MBOX_TOKENS][n_embd] input rows, then as many result rows
// The requests of moe_few.cu are in one-store pieces instead, which need no
// fence between them (~1 us, while everyone waits): the first 16 bytes above,
// and at MBOX_ADDR a CpuSlot per routed slot, complete once its mark is the
// pass's.
struct alignas(16) CpuSlot {
    float weight;
    unsigned int mark;
    unsigned long long at;   // the gate as the table gives it, the expert in the top 16 bits; 0: not the CPU's
};
static_assert(sizeof(CpuSlot) == 16 && MBOX_ADDR + 16 * MBOX_PAIRS <= MBOX_PE, "one store, where addresses were");
// What slot `seq` is marked with: nothing the other layouts leave there.
__device__ __forceinline__ unsigned int pair_mark(const unsigned int seq) { return seq | 0x80000000u; }
// A request takes the CPU ~0.2 ms; one it has not answered in 50 ms (its
// threads descheduled by other programs) the GPU computes itself, well
// inside Windows' 2 s watchdog, which would reset the GPU.
#define MBOX_TIMEOUT_NS 50000000ull
// Layers without a request after a timeout (moe_cpu_post_kernel).
#define MBOX_COOLDOWN 96

// ---------------------------------------------------------------------------
// The other GPU's (airun-core/src/expert_pool.rs)
// ---------------------------------------------------------------------------

// Byte offsets into the mailbox, mirrored in airun-cuda/src/pool.rs. Each number has a
// cache line of its own: one side writes it and the other polls it.
#define POOL_SEQ 0        // u32, home -> pool: requests posted, written last
#define POOL_DONE 64      // u32, pool -> home: requests answered, written last
#define POOL_STOP 128     // u32: POOL_LOST once either side gave up, and on what; nobody waits after that
#define POOL_ROWED 192   // u32, home -> pool: the request whose rows are there, ahead of its ids
#define POOL_IDS 256      // i32 [POOL_PAIRS]
#define POOL_WEIGHTS 1280 // f32 [POOL_PAIRS]
#define POOL_SCALES 2304  // f32 [POOL_TOKENS]: what each answer row's halves are multiplied by
#define POOL_ROWS 2368    // block_q8a [n_tokens][n_embd / 32], then the answer's half [n_tokens][n_embd]
#define POOL_PAIRS 256
#define POOL_TOKENS 16
// A request in two parts (moe_few.cu) has its ids and weights together instead,
// at POOL_IDS: PoolPair[slots / 2], each complete once its mark is the
// request's, so whoever waits for them has them in the round trip that shows
// they are there. Its answer is lines (lines.cuh) after all of the above.
struct alignas(16) PoolPair {
    float weight[2];
    uint16_t id[2];
    unsigned int mark;
};
static_assert(sizeof(PoolPair) == 16, "one store");
static __host__ __device__ size_t pool_lines_from(const int n_embd) {
    return (POOL_ROWS + (size_t)POOL_TOKENS * n_embd / 32 * sizeof(block_q8a) + (size_t)POOL_TOKENS * n_embd * 2 + 255)
        & ~(size_t)255;
}
// Bits of POOL_STOP. The host sets the second from the start where no watchdog
// ends a kernel that runs long.
#define POOL_LOST 1u
#define POOL_PATIENT 2u
// What did not come, from bit 4 on, and its number, from bit 8 on (`missing`
// in airun-cuda/src/pool.rs).
#define POOL_NO(what, number) ((what) << 4 | (unsigned int)(number) << 8)
#define POOL_NO_ROWS 1u       // the pool waits for the home's rows
#define POOL_NO_IDS 2u        // ... for the experts of rows it has
#define POOL_NO_ANSWER 3u     // the home waits for the pool's sums
#define POOL_NO_QUESTION 4u   // the pool waits for an index search's queries
#define POOL_NO_CELLS 5u      // the home waits for what it found
#define POOL_NO_HOST 6u       // rows of the host's
#define POOL_NO_RELAY 7u      // rows of the other GPU's (relay.cu)
// Long enough for the host to read a pass's n-gram rows from a disk, and well
// inside Windows' 2 s watchdog, which would reset the GPU.
#define POOL_TIMEOUT_NS 1000000000ull
// A host short of RAM can stand still for seconds.
#define POOL_PATIENT_NS 10000000000ull

// Whether whoever waits since `t0` for `what` (POOL_NO) is to go on. If not,
// both sides know.
__device__ inline bool pool_hopes(volatile unsigned int* stop, const unsigned long long t0, const unsigned int what) {
    const unsigned int s = *stop;
    if (s & POOL_LOST) return false;
    if (now_ns() - t0 <= (s & POOL_PATIENT ? POOL_PATIENT_NS : POOL_TIMEOUT_NS)) return true;
    *stop = s | POOL_LOST | what;
    return false;
}

// Waits until `word`, or the mailbox's at `off`, is `want`, a number of `what`
// (POOL_NO_*). False when either side gave up, or this one just did.
__device__ inline bool pool_wait_at(const volatile unsigned int* word, unsigned int want, uint8_t* mbox,
                                    const unsigned int what) {
    const unsigned long long t0 = now_ns();
    for (int i = 0; *word != want; ++i)
        if ((i & 63) == 63 && !pool_hopes((volatile unsigned int*)(mbox + POOL_STOP), t0, POOL_NO(what, want))) return false;
    return true;
}
__device__ inline bool pool_wait(uint8_t* mbox, int off, unsigned int want, const unsigned int what) {
    return pool_wait_at((const volatile unsigned int*)(mbox + off), want, mbox, what);
}

// ---------------------------------------------------------------------------
// Expert moves
// ---------------------------------------------------------------------------

// Moves of a layer's experts between RAM and VRAM that go on while passes run
// (airun-core/src/expert_moves.rs); mirrored in airun-cuda/src/hybrid.rs.
#define MOE_MOVE_RECS 4   // moves a layer can have under way

// One move. `hot` (from host memory) goes to the free VRAM slot at `vram` and
// `cold` (from VRAM) to the free host slot at `host`, per gate, up and down;
// either may be -1. `ready`: the last move that landed here, `applied`: the
// last one the tables follow.
struct MoeMoveRec {
    unsigned int ready, applied;
    int32_t hot, cold;
    unsigned long long vram[3], host[3];
};

// A layer's: its tables, and where the host reads the numbers applied.
struct MoeMoveLayer {
    unsigned long long tab[3], res[3];   // gate, up, down: addresses (u64), residency (u8)
    unsigned long long done;             // u32[MOE_MOVE_RECS] in mapped host memory
    unsigned long long pad;
    MoeMoveRec rec[MOE_MOVE_RECS];
};

struct MoeMoveJob {
    unsigned long long hot_src[3], cold_src[3];   // 0: nothing to copy
    unsigned long long units[3];                  // 16-byte units of gate, up, down
    unsigned long long rec;                       // the MoeMoveRec it lands in
    MoeMoveRec fill;                              // ... and what that becomes
};
static_assert(sizeof(MoeMoveRec) == 64 && sizeof(MoeMoveLayer) == 64 + 64 * MOE_MOVE_RECS
              && sizeof(MoeMoveJob) == 144, "mirrored in airun-cuda/src/hybrid.rs");

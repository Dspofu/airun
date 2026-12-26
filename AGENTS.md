# Guide for AI agents working on airun

Read this file **before** changing anything. It describes what the project
is, what already works, where the pitfalls are, and how to verify you did
not break anything. It describes the **current** state; see
[§13](#13-keeping-the-docs-clean) before adding to it.

---

## 1. What airun is

An LLM inference engine **written from scratch**, in Rust + CUDA.

**This is not a wrapper.** There is no llama.cpp, ggml, PyTorch, ONNX or
cuBLAS on the execution path. Every CUDA kernel in `crates/airun-cuda/kernels/`
was written for this project. If you catch yourself about to add an external
inference dependency, stop: that was an explicit decision of the user.

Allowed dependencies: utilities (clap, serde, memmap2, half, thiserror,
anyhow, tokio, axum, minijinja). The CUDA Runtime is used only to manage
memory, streams and launch *our* kernels.

---

## 2. Current state

airun is built for the **Qwen family**. Architectures (`general.architecture`):

| Architecture | Models | State |
|---|---|---|
| `qwen35` | Dense hybrid Qwen3.5 / Qwen3.8 (e.g. 27B) | main focus: MTP, vision, `--parallel`, NVFP4 |
| `qwen35moe` | Qwen3.5 / Qwen3.8 MoE (e.g. 35B-A3B) | complete |
| `qwen4exp` | Qwen4 Flash-Next, Qwen4-35B-A3B (hyper-connections, PLE, QSA) | complete; `--parallel` batches rows; MTP alone and in batched rows |
| `qwen3next`, `qwen3nextmoe` | Qwen3-Next | same hybrid block |
| `qwen3` | Dense Qwen3 | complete |
| `qwen2`, `llama` | same block layout | works, lightly tested |
| `qwen3moe` | Qwen3-30B-A3B / 235B | **no** (the loader refuses with a message) |

| Component | State |
|---|---|
| GGUF (v1–v3) and safetensors reading | works |
| Quantization decoders | bit-exact against the CPU reference |
| Quantizers (writing) | round-trip tested |
| CUDA kernels | every kernel in the selftest (the FP4 cases only on sm_120) |
| Multi-GPU, including different generations (build `86,120`) | validated |
| VRAM planner | tested, with fallback, automatic context and batch |
| llama-server-format API | 56/56 in `tests/api_conformance.py` |
| Sampling and constrained generation (GBNF, JSON schema) | tested |
| MTP (speculative), also with temperature and in `--parallel` | tested |
| Vision (`mmproj` qwen3vl_merger) | reads text in images like llama.cpp |
| Layers, FFN columns and MoE experts in RAM (CPU AVX2 kernels), disk offload | tested |

**Not yet:** `qwen3moe`, audio, LoRA, rerank, video, Qwen3-VL with deepstack,
a paged KV cache.

---

## 3. Code map

```
crates/
  airun-gguf/          file format — no CUDA, no network I/O
    ggml_type.rs       type table; unknown IDs are NOT an error
    reader.rs          GGUF parser (mmap, everything bounds-checked)
    dequant.rs         CPU decoders — the ORACLE for the GPU kernels
    quantize.rs        encoders (f32 -> blocks)
    safetensors.rs     HF checkpoint reading

  airun-cuda/          GPU
    build.rs           finds CUDA + the host compiler, compiles kernels/*.cu
    kernels/*.cu       THE KERNELS. Hand-written.
    kernels/dequant.cuh  GPU decoders — mirror of dequant.rs
    kernels/sm120a/    FP4 tensor-core kernels (compute_120a only)
    src/ffi.rs         FFI (fixed-width types only)
    src/ops.rs         safe wrappers
    src/nvml.rs        NVML, opened at run time (not a dependency)
    kernels/mailbox.cuh  the host memory GPUs and CPU meet in during a pass

  airun-core/          runtime
    config.rs          hyperparameters from the GGUF metadata
    plan.rs            VRAM planner / multi-GPU split
    loader.rs          orchestration, automatic context/batch, fallback ladder
    model.rs           weight upload (VRAM, pinned RAM, file)
    runtime.rs         forward pass
    spec.rs            MTP speculative decoding
    draft_pace.rs      how many tokens each step drafts
    draft_words.rs     the words the drafts choose among
    head_share.rs      a verify's output head on two GPUs (kernels/head_look.cu:
                       its best tokens without reading all of it)
    delta_late.rs      delta-net states that take accepted tokens late
    span_plan.rs       which RAM experts a layer-by-layer prompt copies to VRAM
    cpu.rs, cpu/       CPU (AVX2, AVX-VNNI) matmuls for weights kept in RAM;
                       cpu/ahead.rs decodes experts before they are asked for
    moe_cpu.rs         MoE experts in RAM computed on the CPU
    moe_few.rs         the MoE step of a few tokens, experts in several places
    expert_pool.rs     a second GPU as a pool of experts; what else it does for
                       the first: pool_prompt.rs, pool_ahead.rs, index_share.rs
                       (QSA searches), ple_share.rs (n-gram block)
    expert_moves.rs    experts traded between RAM and VRAM beside the passes
    expert_*.rs        expert cache, profile, reader, RAM tier
    kv_loan.rs         KV cache rows lent to MoE experts
    spare_vram.rs      the VRAM a load leaves over, lent to MoE experts
    l2_ahead.rs        the next layer's matrices read into the L2 cache
    disk.rs            disk offload, prefetcher, RAM probes
    drive_awake.rs     keeps the n-gram table's drive from dozing off
    vision.rs          the mmproj ViT
    grammar.rs         GBNF and JSON schema
    tokenizer.rs, sample.rs

  airun-cli/           commands (serve.rs, sched.rs and rows_tuner.rs for
                       --parallel, chat.rs for the Jinja template,
                       replay.rs, hide.rs, document.rs for text/PDF
                       attachments, ...)
```

---

## 4. The most important rule

> **`crates/airun-gguf/src/dequant.rs` and
> `crates/airun-cuda/kernels/dequant.cuh` implement the SAME thing twice, on
> purpose.**

The Rust file is the readable reference; the `.cuh` is the GPU version.
`airun selftest` compares the two numerically.

If you change one, you **must** change the other and run the selftest. A
subtly wrong quantization layout does not crash — it produces text that looks
almost right. That is much worse than a crash, and the selftest is the only
defense.

Other mirrors that must stay in step: `block_q8a` in `vecdotq.cuh` and
`quantize_q8a_mirror` in the selftest; `encode_q8_0`/`encode_q4_0` in
`quantize.rs` and the GPU KV encoder (compared byte for byte; the `__f*_rn`
intrinsics stop nvcc from contracting into an FMA that rounds differently);
`RopeParams` in `ops.rs` and `airun.cuh`.

---

## 5. How to verify your work

Always, in this order:

```bash
# If Rust or CUDA are not on PATH, set CARGO_HOME/RUSTUP_HOME/CUDA_PATH
# (build.ps1 and build.sh find them on their own; a manual cargo needs the variables).
export AIRUN_CUDA_ARCHS=120     # Windows: $env:AIRUN_CUDA_ARCHS="120"; drop it for the final build

cargo test --release
cargo build --release
./target/release/airun selftest        # every GPU kernel against the CPU reference
./target/release/airun run <small-model.gguf> -p "What is 2+2?" -n 20 --temp 0
./target/release/airun perplexity <model.gguf>   # the metric that catches subtle errors
```

On Windows the binary is `.\target\release\airun.exe`.

**Iterate with `--profile dev-fast`, measure and commit with `release`.**
`release` uses fat LTO and one codegen unit, so any Rust change recompiles
the whole program on one core. `dev-fast` (binary in `target/dev-fast/`)
keeps `-O3` without LTO, with parallel and incremental codegen: a small Rust
edit rebuilds in seconds, and its CPU-side code (CPU experts, sampler) runs a
few percent slower. Kernels are the same in both. `build.rs` recompiles only
the `.cu` units whose source or nvcc command changed (a stamp `<obj>.cmd`
beside each object); a changed `.cuh` rebuilds them all. `matmul.cu` is the
longest unit.

If the selftest passes but generation turns to garbage, the bug is in the
*runtime* (order of operations, KV cache format, RoPE), not in the kernels.

**Do not judge correctness by reading the generated text.** A model with a
swapped layout writes fluent English answering something else, and a short
continuation gets lucky — this has already reversed a decision in this
project. Use `airun perplexity`: it scores a known passage and returns loss
and top-1, so any hypothesis becomes a number comparable against a dense
control model.

**Do not drop `AIRUN_CUDA_ARCHS` handling from the final build.** The default
compiles for sm_75/80/86/89/120 and takes several minutes, but it is what
supports RTX 20 through 50.

**The selftest uses synthetic weights in the kernel's own layout.** It never
reads real file bytes or applies a sidecar scale (see pitfall 14), and it
does not exercise kernels with real weights; `crates/airun-core/tests/prefill.rs`
(ignored; `AIRUN_TEST_DENSE_GGUF`/`AIRUN_TEST_MOE_GGUF`) checks that a batched
prefill reaches the same logits as token by token.

---

## 6. How to measure

Every one of these has already produced a wrong conclusion here.

- **"Faster than before" is not done; judge against the hardware.** Before
  calling a speed task finished, profile the whole step (nsys,
  `--cuda-graph-trace=node`) and write down, per phase and per kernel, its
  time against what its bytes or FLOPs allow on that GPU (DRAM bandwidth,
  tensor rate), plus the idle gaps between kernels and devices. Report what
  remains and its estimated gain. A verify kernel once counted as fixed at
  2.3x its old speed still ran at a third of the bandwidth; a speed target
  met is a reason to report, not to stop looking.
- **Measure MTP on chat replies too, not only on summaries of code.** The
  summary prompt drafted at 65% acceptance while ordinary chat replies
  drafted at 22%; a problem in the draft stayed hidden for several rounds
  because the benchmark never showed it.

- **Alternate the variants in the same session, two rounds at least.**
  Another program drawing on the GPU (a browser, the chat app) stretches
  kernels by ~8%, and two separate sessions vary by ~15%. The first
  measurement of a session comes out ~8% low (clocks ramping up).
- **Decode is not a single rate.** It drops with context; compare at the same
  depth and on the same prompt (MTP acceptance moves with the text: 82% on a
  predictable prompt, 52–64% on code).
- **MoE: measure with natural text and `--temp 0.7`.** A repeated token, or
  greedy loops, route to the same experts and flatter the cache.
- **Judge by `run`/`bench` on the model, not by nsys or `matvec_bench`.**
  nsys inflates graph launches and short kernels; `matvec_bench`'s matrices
  fit the 5070 Ti's L2, so it measures arithmetic, not memory. Make a bench
  matrix larger than L2 or test in the model.
- **A prompt split over GPUs: read its pipeline with `AIRUN_PIPE_TRACE=1`,
  not a profiler.** Under nsys each graph launch waits for its stream, so the
  timeline shows the GPUs taking turns whatever the code does. The trace
  (CUDA events) costs ~10% and also changes when uploads progress: take
  speeds from runs without it.
- **Measure without per-step logging** (`AIRUN_SCHED_TIMING`,
  `AIRUN_SPEC_TIMING`): use the logs to see how a step splits, not its speed.
- **Disk/streamed experts depend on the OS file cache.** The same build gave
  29/15 tok/s with a warm cache and 18/8 cold.
- **Windows power throttling (EcoQoS)** moves a console process without a
  foreground window to E-cores a few seconds after start;
  `cpu::keep_full_speed` turns it off. CPU numbers taken without it are
  wrong.
- **A run right after another that freed a lot of pinned memory** comes out
  slow; repeat it.
- **Greedy text may flip on a near-tie** whenever the sum order changes
  (batch boundaries, MTP verify, CPU vs GPU path, adaptive splits). Equal
  perplexity and coherent text is not a bug. For exact comparisons with MoE
  experts in RAM, set `AIRUN_MOE_OVERLAP=0` (the two-pass order depends on
  residency).
- `bench --random-tokens` builds prompts like `llama-bench`, for
  like-for-like comparisons (not for MoE cache judgements).
  `AIRUN_BENCH_PROGRESS=1` prints a line per run.

---

## 7. Kernel paths

### Matvec / matmul by batch size

- **Decode (n=1)** runs on the exact f32 kernel (bit-identical to the CPU
  reference), except NVFP4 and Q6_K, which take the integer path at every
  size (`KernelType::prefers_q8_decode`): at 4.5–6.5 bits the f32 vector each
  warp rereads weighs more than the weights. `AIRUN_Q6K_F32_DECODE=1` puts
  Q6_K back on f32. Q6_K at 1–8 tokens runs `matvec_q6k_wide_kernel`: a
  thread takes half a superblock (aligned word loads, every byte read once),
  and a row pair takes as many lanes of the 64-thread block as its halves
  rounded up to a power of 2, the rest of the block taking more pairs. With a
  pair a block, Qwen4's rank-256 hyper-connection up projections (2 halves)
  left 62 of 64 lanes idle at ~80 GB/s; shared, Qwen4-35B-A3B NVFP4 on one GPU
  decodes ~14% faster, bit-identical. `AIRUN_NO_Q6K_WIDE=1` keeps the
  per-group kernels. Matrices of one width that read the same input go in
  one launch, each one's blocks after the previous one's (`matvec_group`,
  `airun_matvec_q6k_group`, up to 4): the hc down and inject, the delta-net
  qkv, gate and beta, attention q/k/v, the shared expert's gate and up. A
  Qwen4 step ran ~530 Q6_K launches, the small ones mostly fixed cost
  (inject 8192x4: ~3.5 us for 27 KB); ~200 fewer took ~0.6 ms off a ~15 ms
  `--draft 3` step on Qwen4-35B-A3B, bit-identical.
  `AIRUN_NO_Q6K_GROUP=1` launches them one by one. With 2–8 tokens Q4_K, Q5_K
  and IQ4_XS have wide kernels too (`matvec_k_wide_kernel` in `wide.cu`,
  `AIRUN_NO_K_WIDE=1`), whose blocks can hold matrices of different types:
  where a file mixes them, a delta-net's gate or an attention's q/k/v still go
  in one launch (`one_launch`, `airun_matvec_wide_group`). The IQ types and Q2_0
  take dp4a up to 63 tokens
  (`AIRUN_FOR_EACH_Q8_DECODE_ONLY_TYPE`, `Q8_DECODE_ONLY_MAX`), in passes of
  up to 8. Their f32 kernel was compute-bound on the grid lookups, and a 27B
  IQ2_M in VRAM ran several times slower on it. From 64 tokens the grid
  types go to MMQ (below); IQ4_NL, IQ4_XS and Q2_0 have no `mmq_decode` and
  stay on fp16 tensor cores. The grid types (IQ2_S, IQ3_S, IQ3_XXS) use
  `matvec_iq_kernel` up to 63 tokens:
  - a warp per row (2 rows a warp for one token, 4 for more), so a 5120-wide
    row is 5 groups a lane;
  - the codebook copied into shared memory, with persistent blocks, as many
    as the kernel's occupancy allows (`AIRUN_IQ_BLOCKS_PER_SM` overrides);
  - each group decoded once (`q8decode` to `q8codes`) and spent on every
    token;
  - for 2–4 tokens, the activations staged in shared memory and read as
    16-byte loads (`AIRUN_NO_IQ_STAGE=1` turns this off). Rows wider than
    `IQ_STAGE_GROUPS` (160 groups, a 5120-wide row) are staged chunk by chunk
    (`matvec_iq_chunk_kernel`);
  - three blocks an SM for 2+ tokens (`__launch_bounds__`). At two, set by
    registers and shared memory, a third of the warps were resident and the
    kernel waited on latency.

  The other decode-only types use `matvec_q8_wide_kernel` and
  `matvec_q8_dot_multi_kernel`. `AIRUN_NO_IQ_KERNEL=1` sends the grid types
  there too, and `AIRUN_IQ_F32_DECODE=1` puts the IQ types back on f32.
- **2–8 tokens:** dp4a over quantized activations; `matvec_q8_multi_kernel`
  and `matvec_q8_wide_multi_kernel` decode each group once and spend it on
  every token (the MTP verify lives here). Two shapes left most of the GPU
  idle there and have their own kernels: rows of up to 512 values
  (`matvec_q8_short_kernel`, 8 or 16 lanes a row, bit-identical to the warp
  kernel) and matrices with rows of 2048+ values and under two waves of
  16-row blocks (`matvec_q8_narrow_kernel`, a block a row). On Qwen4-35B-A3B
  (hyper-connection and linear-attention matrices) a verify of 1–2 drafts
  took 1–1.8 ms less: one stream ~91 → ~94 tok/s, four ~139 → ~148.
  `AIRUN_NO_NARROW=1` keeps them on the row-parallel kernels.
- **From 9 tokens (`AIRUN_MMQ_MIN`):** int8 tensor cores (MMQ, `mmq.cuh`) on
  sm_80+ for Q8_0/Q4_K/Q5_K/Q6_K/NVFP4, `cp.async` version
  (`matvec_mmq_async_kernel`); from 64 tokens also for IQ2_S, IQ3_XXS (both
  `cp.async`, copied like Q6_K) and IQ3_S (synchronous: its 110-byte blocks
  would need copies past the matrix's end), with the codebook staged in shared
  memory (`mmq_decode_iq`; from global memory it ran at half the speed) and
  gate+up+SwiGLU fused. A 27B IQ2_M prefilled 512 tokens 3.5x faster than on
  WMMA, about llama.cpp's rate. `AIRUN_NO_IQ_MMQ=1`. Other types and older
  GPUs go to fp16 tensor cores (`matvec_wmma_kernel`). While a graph is being captured, batches under
  32 keep the few-token kernels.
- `AIRUN_MATVEC_F32=1` forces the exact path everywhere; `AIRUN_NO_MMQ=1`,
  `AIRUN_NO_MMQ_ASYNC=1` and `AIRUN_NO_WMMA=1` turn each off. Each path has
  selftest cases with a backward error bound.
- Small matrices against a batch have their own kernels: `matvec_tallk_kernel`
  (narrow F32, up to 16 tokens, and matrices of ≤ 4 rows at 2–16 tokens: a
  block a warp of 4 tokens left the GPU idle, Qwen4's hyper-connection
  inject took ~25 µs a mix at 4–8 tokens), `matvec_few_rows_kernel` (≤ 4
  rows, from 17 tokens), `matvec_short_kernel` (one token, rows of up to
  512 values: the warp's lanes in teams of 8 or 16, bit-identical to
  `matvec_kernel`, whose lane per group left 24 of 32 lanes idle on Qwen4's
  rank-256 hyper-connection projection; `AIRUN_NO_NARROW=1`),
  `matvec_f32_rows_kernel` (the router), `matvec_f32_narrow_kernel` (the
  router at 2–8 tokens, a block a row: half the rows kernel's time, a
  1-draft verify of Qwen4-35B-A3B 14.7 → 14.4 ms; `AIRUN_NO_NARROW=1`),
  `matvec_half_*` (BF16/F16).
- **Fused few-token launches** (1–8 tokens unless noted). A launch costs
  about a microsecond besides its work, and a Qwen4-35B-A3B verify ran ~2000:
  - A BF16/F16 feed-forward's gate, up and SwiGLU are one launch
    (`matvec_half_glu_kernel`, K split over the block's warps). A BF16 shared
    expert's F32 gate logit rides in an extra block of it, and its down
    applies the logit's sigmoid in `matvec_half_kernel`'s epilogue
    (`airun_matvec_half_sigmoid`, bit-identical to `sigmoid_scale_rows`): six
    launches became two, ~3% of a Qwen4-35B-A3B verify step on 3 GPUs.
    `AIRUN_NO_HALF_GLU=1`.
  - A hyper-connection mix of up to 64 tokens is five launches instead of
    eight: `rmsnorm_grouped_fused_kernel` also writes the down's Q8
    activations (bit-identical to `quantize_act`, which MMQ reads too) and
    each stream's share of the inject logits, which `hc_post_parts` sums;
    `silu_scale_q8` quantizes the up's input (~1.3% of the same step).
    Of up to 8 tokens, four streams and Q8_0 matrices it is three
    (`hc_mix.cu`): the combine that ends the block before, the mix, and the
    quantized input of the block after. `AIRUN_NO_HC_FUSED=1`.
  - Products of a few tokens in Q6_K, BF16, Q4_K, Q5_K and IQ4_XS (`wide.cu`),
    the mixes and the experts read their matrix before they wait for their input
    (`AIRUN_PDL_HOLD`, *Kernel pitfalls*): in a graph its first bytes come in
    while the kernel before still runs. The mix's first and last kernel let the
    next one start only once their own input is there: when all three did so
    at once, four matrices were read at the same time and the last product
    took twice as long, in the layers where nothing on another stream broke
    the chain.

### NVFP4

- **The block:** 64 values as four runs of 16, each with a UE4M3 scale; 36
  bytes. FP4 nibbles become int8 with `__byte_perm` (`fp4_codes8` in
  `dequant.cuh`): E2M1 values doubled are the integers 0..12, the ½ goes into
  the scale. A `__constant__` table indexed by a different nibble per lane
  serializes (it held the 27B at 5 tok/s; IQ4_NL/IQ4_XS had the same problem,
  `iq4_codes8`).
- **Decode:** `matvec_q8_wide_kernel` (128 threads cover the K of 2 rows).
- **Prefill on Blackwell (sm_120): FP4 tensor cores** from 65 tokens
  (`AIRUN_FP4_MIN`; MMQ is faster up to one 64-token tile and its 8-bit
  activations are closer). `kernels/sm120a/fp4mma.cu`, compiled for
  `compute_120a` (`mma ... kind::mxf4nvf4` only exists there). Weights go in
  as stored (word t of a block is the A fragment register, `d[4]` the scale
  register); activations are quantized to the same layout, SwiGLU inside the
  `down` input's quantization (`quantize_glu_nvfp4`, a vectorized and a
  scalar form that the selftest compares). `AIRUN_NO_FP4=1` goes back to MMQ.
- **Without FP4 tensor cores** (RTX 20/30/40): int8 MMQ for prefill, dp4a for
  decode, same result. `fp4_supported()` decides per GPU, so a mixed PC uses
  each card's own path. On a 5060 Ti the int8 path prefills at ~45% of FP4,
  the same as the model's Q4_K: no format-specific bottleneck.
- `0x7F` scales (zero for ggml, NaN for the hardware) are zeroed at load.

### MMQ details

- **Stream-K** (`MmqStreamK`) when the tiles do not close whole waves: the
  head block of a tile waits on its tails' flags and adds partials in block
  order (deterministic); limited to one resident wave, so it does not
  deadlock. **Only from 32 tokens**: on smaller batches it brought a 5070 Ti
  down ("GPU is lost", TDR) every few runs, cause not found. If a card is lost
  again, try `AIRUN_NO_MMQ_STREAMK=1` first.
- **Do not capture MMQ stream-K in a CUDA graph that is replayed:** the
  flags' `epoch` would freeze. `mmq_streamk_plan` refuses on a capturing
  stream unless the capture is one-shot (`Graph::begin_capture_once`, a prompt
  chunk), and never allocates its slots during a capture.
- Prefill gate+up+SwiGLU is one launch (`GLU=true`), stream-K included.
- Q5_K/Q6_K superblocks are copied once for two chunks (`BLOCK2`), with two
  superblock buffers up to 64-token tiles (`mmq_async_sb2`). Q6_K's rows are
  not 16-byte multiples: each row's copies are aligned on their own
  (`ROW_SKEW`), and the launch needs a 16-byte-aligned matrix
  (`mmq_async_fits`).
- Q8_0 decode loads all of a warp's rows before using any
  (`q8_0_load`/`q8_0_decode`); otherwise the compiler serializes rows.

### Attention

- Prefill of 16+ tokens: flash attention on fp16 tensor cores
  (`AIRUN_NO_FLASH=1`). P·V in fp16 per key tile only when the batch sees
  4096+ keys (`AIRUN_ATTN_PV_F32=1` turns it off; on short prompts it flipped
  a near-tie). A quantized cache whose rows are whole 16-byte units
  (head_dim 256) is staged raw by `cp.async` a tile ahead and decoded in
  shared memory (`f2_raw`, `kv_piece`). Decoding each element from global
  memory between barriers held a 128k q4_0 prefill to half the f16 rate. Now
  it is within ~5% of f16 at the same layer split.
- Decode on sm_80+ with up to 8 query heads per KV head:
  `attention_decode_mma_kernel`, one warp per (KV head, split). The group's
  heads are the rows of fp16 `mma.m16n8k16` (rows past the group are zero),
  for both S = QKᵀ and O += PV. P goes from the S accumulators straight to
  the A fragments, and V's B fragments come from `ldmatrix.trans`. Tiles are
  16 keys (`MMA_DECODE_TILE`). Quantized rows that are whole 16-byte units are
  copied raw with 16-byte loads, with the next tile's K and V in flight while
  this one computes, and decoded in shared memory (`kv_piece`). Q and P are
  fp16, like the prefill flash kernel. `AIRUN_NO_MMA_DECODE=1` turns it off.
  At long context with a quantized cache it is several times faster than the
  scalar kernel, which is bound by FP32 math and per-element decoding.
- Decode otherwise (older GPUs, bigger groups, QSA, verify):
  `attention_decode_gqa_kernel`, one kernel per (KV head, split), reading the
  cache once for the whole GQA group, with the body instantiated for 1/2/4/8
  heads. Splits adapt to fill whole waves (16–64 keys per split, up to 256
  splits; `AIRUN_NO_SPLIT_WAVES=1`). With an f16 cache it reads K/V at ~80% of
  bandwidth. With quantized caches it is limited by decoding: q4_0 tiles are
  staged raw (`gqa_scalar_raw`), q8_0 tiles go piece by piece.
- Groups past 8 query heads per KV head (Qwen4 Flash-Next: 24 over 2) take
  the split `attention_kernel`, one block per (query head, split), each K/V
  row read once per query head. It also runs only the splits its position
  fills, sized to the wave (`attention_active_splits`): all 256 ran before,
  50–90 µs a layer at a short context, 24–32 now (the empty blocks still
  launch; looping a wave-sized grid over the splits would drop them).
- `cargo test --release -p airun-cuda --test attention_bench decode_attention_moe_shape -- --ignored --nocapture`
  times decode attention in the 35B-A3B's shape for every KV format.
- MTP verify and batched verify: `attention_split_multi`. Its split
  boundaries are **fixed** (`verify_split_keys`), not position-dependent, so a
  token gives the same result as query 0 of a lone verify or query 2 of a
  batched one (`--parallel` text stays identical; the selftest checks the
  bits). `AIRUN_NO_SPLIT_VERIFY=1`. On sm_80+ with an f16 cache or rows of
  whole 16-byte units, `attention_verify_mma_kernel` runs it on fp16 tensor
  cores. The (query, head) pairs are MMA rows `q * G + h`, 16 per warp
  (5 queries of GQA-6: 2 warps, 30 of 32 rows), and the block shares
  `cp.async` K/V tiles three ahead. A quantized cache decodes K's B
  fragments straight from the raw rows (only V goes to an fp16 tile), so
  four blocks fit an SM. It is bound by the fp16/fp32-accumulate tensor
  rate (half rate on GeForce) and occupancy, not DRAM: one warp per two
  queries took 3 warps and 576 µs a 128k q4_0 layer on the 5070 Ti, now
  299. The scalar form (one warp per query, `AIRUN_NO_MMA_VERIFY=1`) was
  FP32-bound: at 128k MTP gained nothing there.
- The split-GPU delta-net commit after a verify replays as one graph per
  device and accepted count (`commit_graphed`): launch by launch it was
  ~2 ms of WDDM launches per step on the 27B over two GPUs.
- Quantized KV cache (`--kv-type f16|q8_0|q4_0`): GGUF blocks per head row,
  decoded by the same `dequant`.
- Fused projections (llama.cpp's current converter writes them): the GGUF
  reader exposes `attn_qkv_gate` = `[attn_qkv | attn_gate]`,
  `ssm_beta_alpha` = `[ssm_beta | ssm_alpha]` and `hc_*_down_inject` =
  `[hc_*_down | hc_*_inject]` under the parts' names as row ranges
  (`fused_views` in `reader.rs`); `tensors()` still lists the file as is.
- QSA sparse attention (qwen4exp, `kernels/qsa.cu`, `Runtime::qsa_select`):
  layers with `compress_ratio` r attend to `top_k + r - 1` cells chosen by an
  indexer (store → pool → score → select, ties to the lower block). With
  context ≤ 2051 it is identical to dense; `AIRUN_QSA=off` forces dense. The
  MTP head's block has an index of its own when its file carries the weights
  (`Config::read_head_ratio`), else it attends densely.
  - **Scores.** The pooled keys are f16, in runs of 8 blocks laid out as the
    B fragments of the scores' tensor-core product (`qsa_keys.cuh`): a warp
    scores a run straight from the cache. The queries of a verify share one
    walk over the keys, 16 rows a warp in registers; a prompt's go 256 rows a
    block, with the keys staged in shared memory. A query's heads are
    neighbouring rows, so a token scores the same alone, in a verify and in a
    prompt. Other key lengths and older cards take a warp per query and run
    (`AIRUN_NO_QSA_MMA=1` everywhere).
  - **Selection.** A row of scores ends with the best one of each run. One
    1024-thread block a query (a decode query is the whole grid) looks at
    those first: only runs that reach the K-th best can hold a chosen block,
    their scores fit in shared memory, and two histograms of equal steps find
    the last pick. Ranking every block took 30–100 µs a layer at 230k tokens;
    only scores that tie in bulk still go there (a radix select).
  - A pass of a few tokens takes all the index needs from its rows in one
    launch (keys stored and pooled, queries) and searches beside the q/k/v
    product. Deep in a conversation the GPU with the expert pool searches
    (`index_share.rs`, §9).
  - Attention through cell lists (`qsa_attention_kernel`, `qsa::attention`):
    a block takes a token and a KV head and reads only the token's cells,
    raw rows by `cp.async` in two stages, decoded to an fp16 tile. Each of its
    warps takes eight query heads, the MMA's n8, with the keys its m16;
    `movmatrix` turns Sᵀ's C fragment into P·V's B fragment. The masked
    kernels walk the whole context and skip unselected keys, which made a
    prompt chunk's QSA attention as dense as full attention, and an MTP
    verify's too. Decode tokens and batches of fewer than 64 tokens (verify,
    a short message) take it at every depth, split among blocks
    (`qsa_attention_merge_kernel` joins them); prompt chunks once the context
    before them is twice the budget. `AIRUN_NO_QSA_SPARSE=1` goes back to the
    masked kernels and `attention_split_sel`. Head_dim 256, any number of
    query heads a KV head, sm_80+; the selftest checks it against the CPU
    (f16) and the masked flash kernel (q8_0, q4_0). Next-token logprobs after
    long prompts sit as close to the FP32 masked kernel (`AIRUN_NO_FLASH=1`)
    as the fp16 masked kernels do; all of them differ from it by up to ~1 nat
    at near-ties past 30k tokens.

### Delta-net (Qwen3.5/3.8 and Qwen3-Next hybrids)

- Prefill of 64+ tokens with 128-wide heads: chunked WY form on tensor cores
  (`kernels/delta_chunk.cu`, bf16 products, fp32 state; +8% prefill).
  `AIRUN_NO_DELTA_CHUNK=1`. Decode and the MTP verify stay on the recurrence.
  Its rounding, like the batch size, moves a near-tie's logprobs by up to a
  nat or two: to check that two prefill paths compute the same thing,
  compare them with `AIRUN_NO_DELTA_CHUNK=1` and the same chunking.
- V-head → K-head mapping is `kh = vh % n_k_heads` (ggml's repeat), and
  `rmsnorm_gated` is norm → weight → gate. Both were wrong once and masked
  each other (see pitfall 15).
- `ssm_a` already comes as `-exp(A_log)`; the q/k/v buffers need
  `group_count * state_size` in the SSM layers.
- The planner allocates `cfg.n_run_layers()`: the last block is the MTP head
  and is not a model layer.

### Decode pipeline and graphs

- Greedy decode is a pipeline (`ChainGraph`): the graph reads token and
  position from the GPU, the argmax writes the next ones, and the host queues
  step i+1 before reading step i. Not on hybrids (recurrent state cannot undo
  a discarded step).
- One graph per shard; the residual moves between GPUs outside the graphs
  (`handoff`, ordered by events only). **Never synchronize a stream through
  the host between shards**: that puts the GPUs in series. Since the host no
  longer stops between prompt chunks, whoever fills a pinned host buffer must
  wait for the previous upload of it (PLE has the `uploaded` event).
- Qwen4's decode graph is cut in pieces (`decode_pieces`,
  `AIRUN_GRAPH_LAYERS`) so the host prepares PLE rows while the GPU runs.
- **Graph edges are programmatic** (sm_90+, `pdl_edges` in `device.cu`, after
  every capture): the next kernel launches while the one before drains, and
  waits for it in `AIRUN_PDL_WAIT()`. A plain edge put a drain, a flush and a
  launch, about a microsecond, between each of a Qwen4 verify's ~2000
  kernels (~2% of the step). Outputs are bit-identical; `AIRUN_NO_PDL=1`
  keeps plain edges.
- **Prompt chunks on a split go as one graph per shard**
  (`queue_forward_graphed`), captured for each chunk and launched once. A
  stream holds about 1020 pending launches and a shard's part of a 2048-token
  chunk can be more (~1300 on 19 layers of Qwen4-35B-A3B): launched one by
  one, the host blocked on that GPU's queue, the first GPU got the next chunk
  late, and the GPUs took turns (Qwen4 on 3 GPUs, 16k-130k-token prompts:
  +40-60% with the graphs). Kernels must not allocate during a capture
  (`stream_is_capturing`); a chunk whose capture fails runs uncaptured, which
  grows the scratch. Off on one GPU, where it only costs (~2%).
- **What keeps the prompt pipeline overlapped without P2P** (WDDM). Each
  of these held a GPU back once:
  - The residual does not go by `cudaMemcpyPeerAsync`: with it the driver
    held each graph launch until the stream got there, so the host fed the
    GPUs in turn. `Handoff` copies the rows out of x (the next chunk may
    start), takes them to a pinned RAM buffer on a send stream, and the
    receiver brings them in on a copy stream of its own (a GPU in the middle
    into `inp`, then into x right before its part).
  - A chunk's graph is uploaded (`cudaGraphUpload`) on a stream of its own
    before the launch; uploaded at the launch, it held the host until the
    stream reached it.
  - The first GPU's next chunk inputs (embedding and PLE rows,
    `EarlyInputs`) go up while it runs this chunk, queued **before** this
    chunk's copy out (`prefetch_inputs`; the callers that cut a prompt set
    `next_chunk`). A copy engine runs copies in the order they were queued:
    queued after the copy out they waited for all of it, ~115 ms a chunk
    behind a PCIe x1 link.
  - That copy out then goes on the copy engine; the other GPUs' are written
    by a kernel (`ops::copy_to_mapped`) so a copy in queued behind it does
    not wait. A kernel writing RAM slows the GPU's work beside it while it
    runs (behind x1 to ~20% of its pace, behind x4 ~50%), the copy engine
    does not.

### Kernel pitfalls

- **Every `__global__` starts with `AIRUN_PDL_WAIT();`** (`airun.cuh`), the
  FP4 kernels in `sm120a/` too. A captured graph launches a kernel before the
  one it depends on has finished (see *Decode pipeline and graphs*); without
  the wait it can read its input half-written, which looks like rounding, not
  a crash. Outputs with and without `AIRUN_NO_PDL=1` must be bit-identical.
  A kernel that reads its matrix ahead waits with `AIRUN_PDL_HOLD()` after
  that instead (`AIRUN_PDL_LAUNCH_NEXT()` first lets the next one start as
  well). Before the hold it may read only what no earlier kernel of the graph
  and no other stream still writes. A kernel that depends on two others starts
  early only on the stream of the later one; on another stream it starts when
  that one has ended.
- **A kernel that waits for a word in host memory** (`pool.cu`, `relay.cu`,
  `moe_few.cu`, `qsa_share.cu`) holds up everything behind it in its hardware
  queue, and streams past `CUDA_DEVICE_MAX_CONNECTIONS` share queues. Queue
  whatever such a wait depends on before the kernel that waits, also on
  another stream: the n-gram block's products behind the pool's kernels, which
  waited for layers that waited for the products, were a deadlock until the
  time-out. airun asks for 32 queues (`cuda_settings` in main.rs).
- **A kernel's first launch loads its code, and that waits for the GPU to be
  idle**: behind a kernel that waits for the host it never is. So all modules
  are loaded at the start (`CUDA_MODULE_LOADING=EAGER`, set by airun).
- **The end of a capture (`cudaGraphInstantiate`) waits for the same** when the
  driver has no memory at hand for the new graph, once in thousands of
  captures. Capture whatever a pass launches on a GPU before the first of its
  kernels there that waits for the host (`Runtime::pool_ready`).
- Each such wait has a time-out and a stop word that ends the others; the
  request then fails with a message that names the switch to turn the feature
  off, and the next one starts clean. The time-out is one second where a
  watchdog ends kernels that run long (Windows, a GPU that draws the desktop)
  and ten elsewhere (`pool::patience`): a host short of RAM can stand still
  for more than one.
- A register array indexed in a loop with a run-time bound goes to local
  memory. Use `#pragma unroll` with the constant bound and `if (h >= G)
  continue`; check `STACK:` in `cuobjdump --dump-resource-usage` (must be 0).
- `(const half2*)&raw` over a register variable also sends it to local
  memory. Extract with bit operations.
- Without performance counters, measure with `clock64()` inside the kernel
  and one block's `printf`.
- **When tuning tiles, the sizes appear in the template AND in the grid
  math.** Sweeping one computes a fraction of the output and looks like a huge
  gain — `airun bench` does not validate outputs. Change the defines, never
  the instantiations, and run the selftest at every measured point.
- Nsight Compute 2022.4 does not profile sm_120; nsys 2026.x does. Decode
  shows kernel by kernel only with `AIRUN_NO_GRAPH=1
  AIRUN_NO_DECODE_PIPELINE=1` (or `--cuda-graph-trace=node`).

---

## 8. Memory: planner, multi-GPU, RAM and disk

### Planner (`plan.rs`, `loader.rs`)

- If the model fits one GPU, use one (these GPUs have no P2P; copies between
  them go through RAM). Unequal GPUs: fill the fastest first
  (`fill_fastest_first`); twin GPUs (perf within 10%): split evenly, which
  nearly doubles prefill.
- Between unequal GPUs with an untied output, `fill_fastest_last` puts the
  OUTPUT head and last layers on the fastest card: the head is read whole
  every token and every MTP draft, the embedding only by row. Slower GPUs
  that are twins then share the layers it gave them evenly (`share_twins`;
  filled in turn, the first took all it could hold and a prompt went at its
  pace); an odd layer goes nearer the head. A model that
  fits the fastest GPU only at a reduced batch gives the embedding and a layer
  or two to the slower card (`edge`) and keeps the batch.
- **Automatic context** (`auto_ctx`): bounded by a predicted decode cost
  between unequal GPUs (`--prefer speed|balanced|context`; `SPLIT_SHARE`,
  `SLOW_SHARE` are measured constants, the table is in the code). It prefers a
  context up to 1/4 smaller that keeps the head on the fastest GPU, with a
  `note:`.
- **Automatic batch** (`auto_batch`): 2048 or 1024 instead of 512 when the
  larger scratch costs nothing (`larger_batch`: every weight that fit at 512
  still fits at the same context, or, with MoE experts in RAM, at most 5% of
  the VRAM expert slots go); otherwise 256 or 128 when the smaller scratch
  moves enough weight off the CPU (dense only). An explicit `-b` is respected.
- **Fallback ladder:** with an explicit `-c` that does not fit: everything in
  VRAM → the KV of the last attention layers in RAM → all KV in RAM plus
  weights (`spill_to_ram`). The KV goes first because weights are read whole
  every pass, the cache only where filled. The unit is one slot's cache of
  one layer (`Shard::kv_ram_cells`, order `kv_spill_order`: last slot first,
  slot 0 last). With slot 0 still whole, the layout is made with every other
  slot's caches in RAM (more layers on the fastest GPU), then `unspill_kv`
  brings back what each GPU has room for (`AIRUN_KV_RAM_FEWEST=1`: the
  fewest caches instead). Moving whole layers (every slot's cache) left
  slot 0 half in RAM: 20 tok/s at 128k instead of ~80.
  The ladder does not weigh the RAM: `place_on_disk` (loader.rs) refuses a
  plan whose pinned KV cells, experts and layers exceed `available_ram`
  (unchecked, a large `-c` with several slots ended the load in the OOM
  killer, not an error).
- **Buffers allocated after the plan must be in the plan.** The prompt
  handoff's copies, the staged embedding rows and the early inputs are in
  `scratch_bytes`, and so is the QSA indexer's scratch that grows with the
  context (`Config::qsa_extent`, which the runtime allocates by). MTP scratch, the
  delta-net stash (on every GPU), batch logits and per-slot heads are counted
  (`Config::spec_rows`, `spec_stash_bytes`, `spec_scratch_bytes`) and
  allocated at maximum size in `Runtime::reserve_buffers`; so are the MoE
  expert stage buffers of a GPU with experts in RAM
  (`runtime::expert_stage_bytes`, added to the reserve) and, beside a pool of
  experts, the first GPU's part of the output head (`head_share_bytes`). A
  failure in `Runtime::new`, `set_slots` or `reserve_buffers` goes to the next
  rung, which is a whole load again and says what did not fit. With
  `--parallel` that rung keeps 512 MiB more free, so more of the slots' KV
  caches go to RAM: a smaller batch alone freed VRAM that the plan filled with
  more of them, and every try failed. Pushing a GPU past its budget made WDDM
  page VRAM (steps 3–6x slower, suddenly). If it reappears, try
  `--vram-reserve 900`: if that fixes it, something is allocated outside the
  plan.
- **KV in RAM** needs an `alloc` that allows RAM and cache rows that
  are multiples of 4 bytes. A "device" buffer can then be mapped RAM
  (`DeviceBuffer::in_ram`), which is why memory copies use
  `cudaMemcpyDefault`.
- **`--vram-reserve`** unset is 384 MiB a GPU while planning. Once all a
  request needs is allocated, `spare_vram.rs` measures what is free and fills
  it with experts that would stay in RAM, down to the reserve, or to 128 MiB
  on a GPU no desktop draws on (`QUIET_RESERVE`). The scratch rows only wide
  prompt batches use lend their VRAM as well, given back before a pass needs
  them (`scratch_guard`). `AIRUN_NO_SPARE_SLOTS=1` leaves all of it alone.
- Not counted by the plan: the CUDA context (~140 MiB), the prompt kernels'
  lazy scratch. `split_ffn` leaves `SPLIT_SLACK` on top of
  `--vram-reserve`. cudaMalloc rounds allocations of 1 MiB or more up to
  2 MiB, so a layer's matrices are one allocation (`LayerArena`, MoE expert
  stacks apart) and the plan rounds each slot's K, V and QSA cache
  (`config::vram_alloc_bytes`).
- `AIRUN_SHOW_PLAN=1` prints the plan from any command, and after the load
  how much VRAM each GPU actually gave against the plan.

### Weights in RAM

- `--alloc auto|gpu|memory`, `--main-gpu`, `--hide-gpu` (`hide.rs`, sets
  `CUDA_VISIBLE_DEVICES` by UUID before CUDA starts).
- **Whole layers in RAM** run on the CPU (`cpu.rs`, AVX2 kernels for NVFP4,
  Q4_K/Q5_K/Q6_K/Q8_0: decode in registers, int8 `maddubs`, the token count
  as a compile-time constant, software prefetch) for passes up to
  `AIRUN_CPU_MAX_TOKENS` (64); larger prompt chunks copy the layer to VRAM and
  run it layer by layer over all chunks (`layered_take`). `AIRUN_RAM_ON_GPU=1`
  forces the copy. CUDA graphs are off while the CPU is in use.
- **FFN columns in RAM** (`plan::split_ffn`): on one GPU with dense
  feed-forwards, every layer stays in VRAM except the last N intermediate
  columns, computed on the CPU in parallel with the GPU part.
  `AIRUN_NO_FFN_SPLIT=1`. Up to 3/4 of the feed-forward can go to RAM
  (`AIRUN_FFN_SPLIT_MAX`, a fraction). The old cap of 1/2 left a 27B Q4_K_M
  on a 12 GB card with whole layers in RAM, which was slower. Past that, the
  CPU's share reads at about what pinned RAM gives, so a model that needs
  most of its weights in RAM is bound by RAM bandwidth, not by a kernel.
- A 16/32-bit output head goes in as Q8_0 (`AIRUN_NO_HEAD_Q8=1` keeps it):
  it is read whole every token and per MTP draft, and its perplexity cost
  was 0.01%; hyper-connection matrices are converted to Q8_0 at
  load (`AIRUN_HC_Q8=0`). The vision encoder is uploaded per image when it
  does not fit beside the model (`AIRUN_VISION_RESIDENT=1`).
- **Disk offload** (automatic when the RAM is short; `--no-disk-offload` turns
  it off): VRAM → RAM → disk. Layers that do not
  fit free RAM (minus `--ram-reserve`) stay in the mmap; a prefetcher with
  `PrefetchVirtualMemory`/`madvise` reads the next layers, already at the
  SSD's ceiling. If the MoE experts do not fit the budget either, all of them
  are streamed from the file (no half-mapped state); on Windows the budget is
  capped at 4/5 of the free RAM, past which it stopped pinning
  (`disk::pinnable_ram`, `pcie_bench pin_limit`; Linux pins up to the free
  RAM). A cap of 2/5 of the installed RAM streamed 2.3 of Qwen4 Flash-Next's
  27.8 GiB of RAM experts on a 64 GB machine (~43 -> ~16 tok/s). Streaming is much
  slower than mapped experts, and more so with MTP: Qwen4-35B-A3B Q4_K_M on
  one 12 GB GPU and 30 GB RAM, `--draft 6`, 18.7 tok/s streamed (the cap
  applied on Linux too) against 35.0 mapped. With an explicit
  `--disk-offload` and layers on disk, MTP defaults to 6 drafts
  (`DISK_DEFAULT_DRAFT`): more tokens per pass is what helps.
- Load runs one upload thread per GPU (`Uploads` in `model.rs`): a copy
  from the file mapping is pageable and holds its thread, so one thread
  filled the GPUs one after the other. The tokenizer builds meanwhile, and
  the KV caches the plan keeps in RAM are pinned and zeroed on another thread
  (`airun_cuda::prepin`). On two 5060 Ti the second card's PCIe x1 link is
  now the whole load. `AIRUN_SERIAL_UPLOAD=1` uploads from the loading thread.
- On Windows, `GgufFile::release` takes uploaded pages out of the working set
  during load; without it RAM rose to the model's size. On Unix
  `GgufFile::release_mapped_pages` drops the mapping's pages once the load is
  done (`AIRUN_KEEP_MAPPED=1` keeps them): mapped, the weights already in VRAM
  stayed resident (~23 GB for Qwen4-35B-A3B on two GPUs) and Linux evicted
  everything read later first. They stay in the file cache, unmapped.
- **The PLE n-gram table** (qwen4exp, `PleTable` in `model.rs`, ~13 GB at
  Q4_K_M) stays in the file; a token reads 16 random rows of ~88 bytes. On
  Linux the table is `MADV_RANDOM` and a gather `MADV_WILLNEED`s its pages in
  runs: by default each fault read 128 KiB around its row, ~1 GiB of drive
  reads per 512-token chunk (`AIRUN_NO_PLE_ADVICE=1` restores that). Cold,
  prefill then follows the drive's random reads (a SATA SSD tops out at ~10k
  a second, ~750 tok/s). Gathers of up to `PLE_READ_ROWS` (256: a decode
  step, a verify, batched rows) are positional reads instead: on Linux their
  pages are asked for all together first, on Windows `PLE_READ_THREADS` (64)
  handles read at once (`AIRUN_PLE_MAP=1`: through the mapping).
  - `PleTable::warm` brings the table into RAM in the background after load.
    When the free RAM holds it besides `--ram-reserve` it is copied into the
    process's memory, and gathers read the copied prefix. Where only most of it
    fits, Linux keeps it in the system's file cache instead: what the load
    left there of the weights goes first (else its pages are the ones
    evicted), 1.5 GiB stay untouched for other programs, and `keep_cached`
    reads back what they took once there is room again.
    `AIRUN_NO_PLE_WARM=1` skips all of it.
  - While requests run it reads 256 KiB at a time and rests three times as
    long: at full speed it kept the drive busy and each token's rows waited
    (Flash-Next on a SATA SSD: ~29 tok/s during the copy, ~53 with the rests).
  - The rows a drive still has to give come late when it dozed off between two
    steps (SATA link power management: ~20 ms). `drive_awake.rs` reads a page
    past the file cache every 50 ms while rows are wanted
    (`AIRUN_NO_DRIVE_AWAKE=1`).
- Free RAM (`disk::available_ram`) is the tightest cgroup v2 `memory.max`
  headroom on the way up, not just MemAvailable, so a container's limit is
  respected. Every VRAM allocation still counts against the commit limit on
  WDDM: a small page file can fail a load with free RAM.

---

## 9. MoE

- **Experts in mapped RAM** (default when the MoE does not fit;
  `plan_experts`): `slots` experts per layer in VRAM, the rest pinned and
  mapped, found through address tables (`moe_*_tab`) so decode fits a graph.
  When the KV cache leaves room for fewer slots than active experts, the
  plan counts on the fewest caches in RAM that make room and passes that
  count as `PlacementRequest::kv_ram_min`, which the planner keeps even if
  the rest would fit without its margin (eating the margin pushed WDDM into
  shared memory: 35B-A3B at 262k q8_0 on 8 GB, 25 instead of 55 tok/s).
  A context too large even so is halved until the active experts fit, and
  the planner shrinks to the same size. With `--parallel`, slots are sized
  as if slots 1.. had their caches in RAM (`other_slots_kv`; without that a
  pool of experts found no room on the first GPU), and the planner spills them
  (`kv_spill_order`) to fit: a pass reads a cache only as far as it is
  filled, a missing expert every pass (35B-A3B at `--parallel 4 -c 248144`
  q4_0: 168 -> 218 of 256 experts, a 17k-token prompt 495 -> 960 tok/s, slot
  0 whole). Forcing them out through `kv_ram_min` instead left GPU 0 with
  1.2 GiB unused and slot 0 half in RAM. `AIRUN_KV_VRAM_SLOTS=1` sizes with
  every slot's cache in VRAM.
  Decode copies the routed RAM experts into a VRAM staging area on a side
  stream (few blocks: `AIRUN_STAGE_BLOCKS`/`AIRUN_STAGE_STREAMS`; many blocks
  stuck on PCIe take the GPU from the resident kernels).
- **Prompts layer by layer over RAM experts** (`SpanExperts`,
  `step_layered`): a batch of hundreds of tokens routes to nearly all of a
  layer's experts, and each batch read every host-side one across PCIe (70%
  of a 4096-token prompt on Qwen4-35B-A3B with 96 of 256 experts a layer in
  RAM, 5060 Ti on PCIe 3.0 x8). A longer prompt (`layered_take`) runs layer by
  layer instead: a layer's host-side experts are copied once into a VRAM area
  for all the span's batches, its tables pointing there meanwhile, and with
  two areas the next layer's copies run on a side stream while this one
  computes. Every layer's sums and the logits are identical
  (`AIRUN_TRACE_LAYERS=sum`; with the CPU taking prompt experts, only under
  `AIRUN_NO_MOE_CPU_PROMPT=1`). `AIRUN_NO_SPAN_EXPERTS=1` turns it off.
  The areas come from the VRAM free at that moment. When it does not hold two
  whole ones, `span_plan.rs` weighs two smaller ones with the experts most
  routed by the profile (at least a quarter of a layer's each; the copies
  hide behind the kernels, and each batch's CPU/link plan below takes the
  rest) against a single larger one (at least half; its copies are on the
  path) by the measured costs of the CPU and the link: Flash-Next IQ3_S on two
  5060 Ti, 3.5k-token prompts ~480 -> ~760 tok/s, where a single area held the
  GPU ~40% of the time on copies. With two areas a batch and a half is enough
  to take this path, with one, three batches, and either only if the span's
  batches repay the copies (`choose`): behind PCIe x1 the CPU computes the
  experts sooner than they arrive (Qwen4-35B-A3B, 2k-3k tokens: ~740 tok/s,
  ~300 copying them). A pair is held against the fastest batch-by-batch
  prompt so far, less its PLE reads (`note_plain_prefill`).
- **Experts in RAM on the CPU** (`moe_cpu.rs`): the GPU posts the missed
  experts to a mailbox in mapped memory, a spinning leader runs them on the
  CPU pool while the GPU computes the resident ones. A request is a whole
  pass of up to 16 tokens (`MOE_CPU_TOKENS`, 128 routed slots), each listed
  expert once however many of its tokens route to it, so a speculative verify
  and `--parallel` rows go to the CPU too; with one token a request, their
  RAM experts crossed PCIe. `AIRUN_MOE_CPU_STATS=1` prints the mean request
  time, tokens and experts every 480 requests. The GPU bumps the
  mailbox counter with a plain volatile increment: atomics on host-mapped
  memory need PCIe atomics. If the CPU answers late
  (50 ms), the GPU takes them back over PCIe; the generation must not abort.
  A request the leader cannot serve is a bug and does end it, with the reason:
  whatever reads a pass's results calls `Runtime::experts_ok` (the pool's too),
  and the conversation's caches are emptied (`forget_slot`).
  `AIRUN_MOE_CPU=0` turns it off (prompt batches included). A layer
  qualifies only when all three expert tensors have a CPU kernel
  (`moe_expert_type`, `moe_block`);
  Q4_K/Q5_K, the K-quant GGUFs' usual expert types, need the activation
  block sums
  (`block_sums`). Without them Qwen4-35B-A3B Q4_K_M sent every RAM expert
  over PCIe: ~35 tok/s on an RTX 5060 8 GB, ~66 with them. NVFP4 stacks
  qualify with their scales (`LayerRef::scales`): down's and up's per-expert
  ones are already on the routing weights when the request is posted, the
  gate's per-expert one goes in the mailbox beside each expert's address
  (`MBOX_GS`: a host slot holds another expert after a swap, so the CPU cannot
  tell the expert from the address), and the global ones go in before the
  SwiGLU, as in the GPU kernels. Before, scaled stacks crossed PCIe: on
  Qwen4-35B-A3B NVFP4 with ~100 of 256 experts a layer in RAM that copy was
  ~4 ms of a ~19 ms `--draft 3` step; on the CPU decode is ~+30%. The pass
  after the wait (the experts of a late answer, normally none) runs on the
  float kernels, which skip quantizing their inputs, and its down launch
  returns at once when no slot is left.
- **Prompt batches on the CPU too** (`moe_cpu_plan_kernel` in moe.cu,
  `Prompt` in moe_cpu.rs): a grouped batch (16+ tokens, tensor-core grouped
  kernels) reads each routed host-side expert across PCIe once; on a slow
  link that was the whole prefill. After the sort, a one-block kernel
  decides per host-side expert, fewest tokens first: the CPU takes it while
  its CPU cost (measured per expert plus per (token, expert) pair) is below
  its bytes at the GPU's host-to-device bandwidth and the pass's end (the
  later of the CPU's work and the link's remaining experts plus the CPU's
  result rows) comes sooner. Nothing is a constant: the bandwidth is measured
  per GPU at load (`loader::h2d_gbps`, on one GPU too), the CPU's costs by a
  short calibration on a served layer's experts when the leader starts, then
  corrected by every prompt request's time (a running factor in the mailbox,
  `MBOX_PAIR_NS`/`MBOX_EXPERT_NS`), so a fast link sends little and a loaded
  CPU less. The chosen experts are 2 in a per-pass copy of the residency map,
  which the grouped tensor-core kernels skip; only the rows of tokens they
  route are posted (compacted, `rowtok`), through the same mailbox number
  and echo as decode, into a separate pinned area sized for the batch. The
  wait's timeout is the decode one plus three times the expected CPU time
  (under 1.5 s); answered, the CPU's pairs get weight 0 (the combine skips
  zero weights) and its sums are added; late, a grouped pass over a fallback
  map reads those experts from RAM, as decode does. A request holds at most
  the pairs whose CPU scratch fits `PROMPT_SCRATCH` (the plan stops there),
  so the pinned prompt area and the scratch are bounded whatever the batch;
  both are counted with the RAM experts in the plan (`prompt_host_bytes`),
  and the CPU kernel reuses its scratch per thread up to a cap and sums per
  token on the pool. The cost factor moves with every prompt request (a
  small one by less) and drifts back to the calibration without them
  (`FACTOR_DECAY_US`), so a high one that left the CPU nothing to measure
  is tried again. Failures and late answers of prompt requests are counted
  apart from decode's (`MBOX_PERR`, `MBOX_PLATE`) and their messages name
  `AIRUN_NO_MOE_CPU_PROMPT=1`. The whole request is decided on the GPU, so
  prompt chunks with CPU experts go into the split's prompt graphs.
  **Not reproducible bit for bit:** which experts the CPU takes follows
  measured timing, so a prompt's sums (and a greedy text after it) can
  differ from run to run; perplexity stays within noise.
  `AIRUN_NO_MOE_CPU_PROMPT=1` keeps every host-side expert of a prompt on
  the link and gives the earlier, bit-identical results.
  `AIRUN_MOE_CPU_STATS=1` also prints the calibration and, every 96 prompt
  requests, how many of the batches' host-side experts and pairs the CPU
  took. The slower the link against the CPU, the more the CPU takes: on a
  narrow link nearly every host-side expert, on a wide one only those with a
  few tokens.
- Qwen4-35B-A3B decode on an 8 GB GPU, per token: ~6 ms of Q8_0 matvecs over
  ~2.3 GB of non-expert weights (the output head near peak bandwidth, the
  rest ~290 GB/s), ~1.5 ms waiting for the CPU experts, ~1.7 ms of resident
  experts, ~0.7 ms of rebalance copies; GPU idle time is small. With the
  dense Q8_0 matrices as Q6_K (`AIRUN_DENSE_Q6K=1`, `requantize` in
  model.rs) the kernels take ~9% less, but the host-side waits grow by as
  much: same peak, steadier when other programs hold VRAM. Off by default.
  Under `--cuda-graph-trace=node` nsys drops the last layer's kernels on this
  model (the gap it shows before the logits copy is not real); the host time
  between steps is the sampler (top-k in one blocked pass, `top_k_into`,
  ~0.15 ms on a 248k vocabulary; the full select was ~0.55; now from the
  GPU's top 64, ~0.01) plus the next step's first launch. The token must
  reach the host before the PLE layer (its rows are hashed and read there),
  so a greedy-style chain of sampled steps would not hide it.
- **Adaptive residency** (`expert_moves.rs`): after every decode pass the
  routing counts come back without a wait, and each layer may trade its most
  used RAM expert for its least used resident one. A layer keeps a slot or two
  empty on both sides (`AIRUN_EXPERT_SPARES`, 0 leaves the experts where the
  load put them), so a trade is two copies into places nothing reads
  (`moe_move_kernel`, 4 blocks on a stream of its own; more read PCIe
  slower). The next pass does not wait for them: its layers use both experts
  where they were until the kernel that lists a layer's experts sees the move
  landed and turns the tables over. The scores follow about the last 80
  tokens; a move needs a lead of one routing where the CPU computes the
  misses, two where they cross the link, and all of them together may keep
  the link busy for 60% of the time between passes, at its measured speed: on
  a PCIe x1 link that all but stops them.
  Prompt passes feed the routing profile and the hit rate but not the scores
  (`CountFlush`): a prompt routes unlike its reply, and its hundreds of
  routings an expert outweighed the decode's for dozens of moves.
  A routing profile (`expert_profile.rs`) seeds residency at load, and deals
  the slots out to the layers by how far each one's routing spreads
  (`deal_slots`).
- **A GPU behind a slow host link** (below 8 GB/s and under half the best
  GPU's, `slow_links`) reads no experts across it. With two GPUs, the second
  one slow, it becomes a **pool of experts** (`loader::plan_pool`,
  `expert_pool.rs`, `pool.cu`; `AIRUN_EXPERT_POOL=0` turns it off): the first
  GPU runs every layer, the pool holds the output head, the MTP head and the
  experts of every layer that are routed to the most after the first GPU's,
  and computes its share of each layer while the first computes the rest.
  Only a pass's rows cross the link. Before, it took whole layers, and the
  GPUs took turns on every decode pass.
  - A pass of up to 15 tokens goes through a mailbox in host memory: the
    pool's part of all layers is queued at once, as graphs, and its kernels
    wait there for each layer's rows; the first GPU's wait for the answers.
    Those go as 10-bit lines (`lines.cuh`), each piece marked with its number,
    so there is nothing to wait for but the piece itself. `pool_awake_kernel`
    keeps the link from going to sleep between two layers.
  - A prompt batch goes in parts by asynchronous copies as halves
    (`pool_prompt.rs`): while one comes back the next is computed and a third
    goes in. A prompt that runs layer by layer does not wait at all: the
    answers are added before the batch's next layer.
  - Between two layers the pool reads the experts it will probably be asked
    for into its L2 cache (`pool_ahead.rs`: the next layer's router, as int8,
    applied to the rows it was just sent; `AIRUN_NO_POOL_AHEAD=1`). Only what
    is read early depends on the guess, no result does.
  - In a speculative verify it also searches the QSA indexes in a copy of the
    active conversation's keys (`index_share.rs`, `AIRUN_NO_INDEX_SHARE=1`;
    from 2 MiB of keys a layer) and multiplies the n-gram block's two matrices
    (`ple_share.rs`, `AIRUN_NO_PLE_SHARE=1`). Same kernels, same numbers.
  With more GPUs, or experts its kernels do not take, a slow GPU gets only
  whole layers with every expert in VRAM, as many as the planner's own budget
  takes (`WHOLE_LAYER_SLACK` each).
- **Passes of a few tokens with experts in several places** (`moe_few.rs`,
  `moe_few.cu`; up to 8 tokens, `AIRUN_NO_MOE_FEW=1`): the rows leave for the
  CPU and the pool beside the router's product, before the experts are known;
  once they are, each side computes its own at the same time and the sums meet
  in the add to the residual. The routed slots are grouped by expert, so one
  that several tokens of a verify take is read and decoded once, and the
  shared expert rides in the same kernels. While the first GPU waits for the
  others it reads the next layer's matrices into its L2 cache
  (`l2_ahead.rs`, caches of 16 MiB and up, `AIRUN_NO_L2_AHEAD=1`).
- **The CPU decodes ahead** (`cpu/ahead.rs`, `AIRUN_NO_CPU_AHEAD=1`): between
  two requests its threads guess the next layer's experts (its router on the
  rows of this one) and look their weights up, each a part that fits its own
  caches. Results are the same to the bit whatever was ready. The expert
  kernels use AVX-VNNI where the CPU has it (`AIRUN_NO_VNNI=1`).
- **KV lent to experts** (`kv_loan.rs`): KV rows a short conversation has not
  reached, and the QSA keys' rows with them, hold copies of hot experts, given
  back before any write reaches them (`kv_loan_guard`). Off with `--parallel`
  > 1, KV in RAM, or `AIRUN_NO_KV_LOAN=1`.
- **Streamed from the file** (`--expert-cache N`, `AIRUN_EXPERTS=stream`, or
  forced by disk offload): parallel positional reads (through mmap they
  arrived at queue-depth 1). Batches of 16+ run expert-major in waves of as
  many experts as the slots hold, so each missing expert is read once per
  batch. `crates/airun-core/tests/offload.rs` (ignored,
  `AIRUN_TEST_MOE_GGUF`) requires logits identical to the resident model. A
  pinned RAM tier (`expert_ram.rs`) is turned on only when it covers
  85% of the missing experts (`EXPERT_RAM_COVER`); below that it took RAM
  from the file cache and lost. The tier keeps experts by routing count, not
  recency: a prompt batch walks a layer's experts in order, so LRU evicts
  exactly what the next batch asks for first. The rule's "on" side is not
  measured yet. `AIRUN_EXPERT_RAM=<MiB>` forces it.
- **Kernels:** the integer path for every pass under the grouped kernels, up
  to 15 tokens (`MOE_Q8_MAX_TOKENS`: decode, a verify, batched rows; all
  K-quants, IQ types and Q2_0; `AIRUN_MOE_F32=1`). The kernels run per
  (token, expert) pair either way, and the float ones took ~3x as long a
  pair: with the limit at 4 tokens, a verify of 4 drafts on Qwen4-35B-A3B
  with experts in RAM cost 32.8 ms against 24 for 3. Grouped MMQ from 9
  tokens for experts in VRAM (`airun_moe_mmq`, `AIRUN_NO_MOE_MMQ=1`), or from
  8 where the kernels per pair are the float ones (`moe_q8_takes`): at 8
  tokens (Qwen4-35B-A3B NVFP4, 4 conversations verifying a draft each) the
  grouped kernels took ~1.5x as long as the integer ones per pair; grouped
  fp16 MMA kernels from 16 tokens otherwise (`AIRUN_MOE_MMA_MIN`).
- **Refused at load:** gate and up experts of different types (every MoE
  kernel reads both with the gate's type); it loaded before and wrote
  garbage (Qwen3.6-35B-A3B-NVFP4-MTP-HQ has it).
- **Per-expert scales** (vllm/ModelOpt `.scale` F32[n_experts] on an expert
  stack, `GpuTensor::expert_scale`): the gate's goes into the gate/up kernels
  (`gse`, indexed by expert id; by slot in the streamed slot cache, through
  `ExpertScale::by_slot`), up's and down's onto the routing weights
  (`airun_moe_expert_scale`); the CPU experts take them too (above). Up's
  leave the power of 2 nearest their geometric mean in its global scale
  (`fold_expert_scale`), which the kernels apply before the SwiGLU: with all
  of it on the routing weights the SwiGLU output was ~1e4 times its size, and
  a first-token activation of Qwen4-35B-A3B NVFP4 (2e7) overflowed the down
  projection's f16 activation scale (block_q8a), so any text starting with
  `#` gave NaN logits. Moving a power of 2 is exact. Grouped
  MMQ takes NVFP4 stacks with their scales (`MmqGroups::gse`, `sg`, `su`:
  the gate's per-expert and global scales and up's global scale before the
  SwiGLU); through the fp16 grouped kernels they took ~7 of ~23 ms a layer
  of a 2048-token chunk.
- **MTP with experts in RAM** pays where the CPU or a pool computes them: the
  tokens of a verify share about a third of their experts and the rest cost
  RAM bandwidth, not PCIe. It lost while each of them crossed the link, and
  still does with `AIRUN_MOE_CPU=0` or `--expert-cache`.
- With experts in RAM and batches of 2–15, the text is not deterministic
  across runs (sum order depends on residency); `AIRUN_MOE_OVERLAP=0` makes
  it so.

---

## 10. MTP and serving

### MTP (`spec.rs`)

- **MTP only with `--draft`, in `run` and `serve` alike** — the user's rule:
  the engine may suggest the head, not turn it on. Without the flag the loader
  prints a `note:` with the drafts it would use (`DEFAULT_DRAFT` = 4 dense,
  `MOE_DEFAULT_DRAFT`, `DISK_DEFAULT_DRAFT`). When `--draft` is given but
  cannot speculate, a `note:` says why.
- **Qwen4's head** (qwen4exp, `Runtime::mtp_hc_block`) is a full
  hyper-connection block, as vLLM's qwen4_exp MTP (and Strata) run it: each
  stream s is `eh_proj [enorm(e) | hnorm(R)_s]`, with `hnorm` one RMS over
  all the streams of the main model's residual R (x before the final mix;
  `AIRUN_MTP_HNORM_STREAM=1` norms per stream, as llama.cpp does: same
  acceptance), then the block (attention, sparse where the head's file has an
  index, and MoE) and `nextn.hc_head_*` before the shared output. The next step reads the block's streams
  (`hidden_rows`). The embedding half comes first in `eh_proj`; the other
  order accepts nothing. The verify leaves the PLE convolution history alone
  and the commit advances it over the accepted rows (`Spec::ple_stash`,
  `hc::ple_hist_advance`); replayed verify graphs re-hash their PLE rows
  first. `eh_proj` takes every stream's input as one product (`n × 4`
  rows, written in x's layout): its BF16 weights are read once a draft, not
  once a stream (`AIRUN_NO_EH_STREAMS=1`). With `AIRUN_MATVEC_F32=1
  AIRUN_MOE_F32=1` the greedy text matches plain decoding over 400 tokens.
  Qwen4-35B-A3B NVFP4, two GPUs: first-draft acceptance 92% on code, 60% on a
  story; alone at `--draft 6` code 104 -> 136-165 tok/s, chat 106 -> 134, a
  story 106 -> 114.
- **The head's experts stored in 16/32 bits without scales go to VRAM as
  Q8_0** (`mtp_experts_q8`, `AIRUN_NO_MTP_Q8=1`): the NVFP4 export keeps
  them in BF16 (1.6 GB), which a prompt chunk could only run on the fp16
  grouped kernels. The head only drafts what the model verifies, so the
  rounding can cost an accepted draft, never a wrong token.
- The head is block `n_run_layers()` (`block_count` counts it), or a separate
  `mtp-*.gguf` (`--mtp`). The verify runs the delta-net without writing state
  (`DeltaStash`) and only the accepted tokens reach it (`test_delta_defer`
  requires bit equality): the delta rule over them, and each convolution's
  history straight from the stashed raw rows (`conv_state_push`; re-running
  the convolution in place over a copy of them, its outputs dropped, cost
  20–45 µs a layer, ~1 ms a step on Qwen4-35B-A3B).
- **A step** is a verify, the choice of what it accepts, the drafts, and the
  commit of the accepted tokens:
  - The verify replays per GPU in the decode step's pieces
    (`ShardedVerifyGraph`, one GPU included; as one graph a GPU, the first
    waited ~3.4 ms of every verify for the host to submit all of it;
    `AIRUN_NO_VERIFY_SHARD_GRAPHS=1` issues a split verify launch by launch).
  - Drafts run on the GPU of the output head, a graph for the first (it also
    takes the head over the accepted tokens) and one for each later one: a
    draft reads its token and its hidden where the one before left them and
    lands in host memory, where the next is decided on. While they run, the
    host has the next verify's PLE rows read (`ple_ask`), so the verify waits
    only for the last draft's (`AIRUN_NO_PLE_AHEAD=1`).
  - The commit is a graph per GPU on its own stream, queued behind the drafts
    on their GPU and beside them on the others: ahead of them it held them
    back 0.15–0.25 ms a step.
- **Delta-net states take accepted tokens late** (`delta_late.rs`,
  `AIRUN_NO_LATE_STATES=1`): a token's update is of rank one but rewrites the
  whole matrix, 226 MB a step over Flash-Next's 36 layers. The updates wait in
  a ring a layer, the next verify counts them in as if their tokens were its
  own first ones (`delta_verify_kernel`), and they are written when many have
  come together, if possible while their GPU waits for drafts. Only between
  the verifies of one reply: whatever else touches a state goes through
  `late_settle` first.
- **The output head on two GPUs** (`head_share.rs`, `AIRUN_NO_HEAD_SHARE=1`):
  where one GPU runs every layer and another holds the head, the first scores
  the last rows of the matrix from a copy, each GPU sends its best candidates
  and the host merges them. The other GPU scores the drafts' vocabulary first,
  and the next drafts start on the strength of that (`head_preview`,
  `AIRUN_NO_HEAD_PREVIEW=1`): when the whole vocabulary then says otherwise
  they are dropped, the same random numbers are used again and nothing of the
  guess has left the step.
- **Neither GPU reads all of its part of a Q6_K head**
  (`head_look.cu`, `AIRUN_NO_HEAD_LOOK=1`): with one draft its part was what
  the next verify waited for. The copy lies in two parts, the two high bits of
  every weight with the scales (39% of the bytes) and the four low ones. The
  high part gives each logit an estimate and a bound 7 deviations above it;
  the exact logits of the 256 best estimates give a floor; then only the
  tokens whose bound reaches it get their exact logit, bit for bit that of the
  whole product, and the rest −inf. The floor has to come from the best
  estimates: from the highest bounds it let 9 of 10 rows through, because
  those belong to the vocabulary's longest rows whatever their logits. It
  gets the best 64 of a row right, so samplers that want every logit (no
  top-k, grammar, logprobs, mirostat, top-n-sigma) have a verify graph of
  their own with the whole product (`ShardedVerifyGraph::whole`,
  `head_share_whole`). The other GPU has such a copy of the rows the drafts
  choose from (`DraftParts`, ~52 MB for Flash-Next; without VRAM for it they
  are read whole): the drafts and its first score of a verify use it.
- **With temperature** (`Sampler::sample_draft`): drafts are drawn from the
  head's own distribution under the request's sampling settings (its 32 best
  tokens, `draft_draw`), the repeat, presence and frequency penalties over the
  text's last 128 tokens and the step's earlier drafts included; DRY and logit
  biases are the check's alone. One is accepted with the probability
  min(1, p/q); otherwise the token comes from what p has left over q. The text
  keeps the sampler's distribution exactly
  (`sampling_against_drawn_drafts_keeps_the_distribution`), and more drafts are
  accepted than with the head's best token each time (`AIRUN_DRAFT_BEST=1`) or
  without the penalties (`AIRUN_NO_DRAFT_PENALTY=1`: on the same positions of
  Flash-Next at repeat penalty 1.1, a step's first draft 60% of the times
  instead of 64%). Mirostat has no MTP.
- **How far a step drafts is decided draft by draft** (`draft_pace.rs`):
  `--draft N` is the most. The head's probability of a draft, read by how often
  drafts it was that sure of were taken lately, gives the chance that all so
  far are; what a draft costs comes from the times of steps of different
  lengths. Another one is made while the token it may add is worth more than
  the time. `AIRUN_DRAFT_FIXED=1` always drafts N, and only then the loader's
  "--draft too high" note shows; `AIRUN_SPEC_TIMING=1` prints what was learned
  after each reply.
- **Sampling from candidates** (`Sampler::sample_sparse`,
  `ops::topk_rows`): the verify's rows go to the host as their best 64
  logits, not whole (5 x 248k floats were ~7.6 ms a step on the 27B, its head
  on a PCIe x1 card). Exact only when every filter before top-k lowers scores
  (`sparse_rank`): top-k 1..48 or greedy with penalties, no grammar, logprobs,
  top-n-sigma or raising bias; a row whose kept ranks fall to the 64th value
  falls back to the full row. Same tokens and draws as the full row
  (`sparse_sampling_matches_the_full_row`). `AIRUN_NO_SPARSE_SAMPLING=1`.
  Plain sampled decode takes the same path (`Runtime::forward_sparse`):
  the host's sampling went 0.14 -> 0.01 ms a token on Qwen4, tokens
  identical, decode speed unchanged within noise (the top-k and its sync cost
  the GPU about what the host saved). Batched `--parallel` steps do the same
  (`Runtime::decode_rows_sparse`, `verify_rows(.., sparse)`, rows of
  `ops::topk_rows`): on Qwen4-35B-A3B, head on a PCIe x1 card, three rows'
  whole logits were ~3.6 ms of a ~24 ms step.
- The text follows normal decoding but is not guaranteed identical (near-ties
  in the multi-token kernels).
- **A draft chooses among part of the vocabulary** (`draft_words.rs`): the
  whole 248k-row head costs more to read than the rest of a draft. It scores
  the first 16384 rows (the earliest merges, roughly the most frequent
  tokens) and up to 8192 learned ones after them: tokens past the prefix that
  the server met in prompts and replies, or that came within 7.6 logits of
  the best in some verify. The last ones are what makes it work for a text
  unlike the ones before: of a Portuguese reply's tokens a third lie past the
  first 24k rows, and 4% could not be drafted. A word's row goes to another
  once it was not met for a while. They are saved with the profiles
  (`<model>-<size>.draft`, `AIRUN_DRAFT_PROFILE=<path>|off`).
  `AIRUN_DRAFT_VOCAB=K` sets the prefix (0: the whole vocabulary) and
  `AIRUN_DRAFT_EXTRA=N` the learned rows; without those, and in batched
  steps, the prefix is 65536.

### `serve`

- **`--parallel N`** (`sched.rs`): slots with their own KV/delta-net state;
  `decode_rows` advances one token per slot in one pass (batched matmuls, the
  stateful kernels per row via a pointer table), captured as graphs
  (`MixedGraphs`). A lone request runs the normal path ("solo",
  `AIRUN_NO_PARALLEL_SOLO=1`), so `--parallel` costs nothing alone. MTP works
  in the batched steps (`spec_step`, head per slot). On qwen4exp each row
  keeps its slot's QSA keys and PLE history: the row's indexer keys go to its
  slot's QSA cache and select its cells (attention then runs row by row from
  that list), the PLE convolution runs per row on the slot's history
  (`SlotStore::ple_hist`), and `ple_fill` hashes each row's n-grams from its
  slot's tokens (refilled before every graph replay). Qwen4-35B-A3B, 4
  streams: 62 -> ~133 tok/s summed (with the slow-link plan below). A batched
  verify runs there too (PLE convolution and QSA per row over the row's
  tokens, the PLE history advanced at the commit), at most one draft a row
  (`ROWS_DRAFT_PLE`: two or three were slower from 2 rows up;
  `AIRUN_ROWS_DRAFT` fixes the count). Its delta-net commit
  (`commit_rows`) is a graph per GPU keyed by the accepted counts and the
  state addresses: launch by launch it was ~4.3 ms of host time a 4-row step
  and the drafts lost. Qwen4-35B-A3B, 3 GPUs, temperature 0.7, summed: 2 rows
  120 -> 153 tok/s, 3 rows 157 -> 180, 4 rows 188 -> 199 (4-row verify ~29 ms
  against a ~20 ms plain step, ~80% of drafts kept); 4 conversations at 30k
  tokens about even. With `AIRUN_MATVEC_F32=1 AIRUN_MOE_F32=1` its greedy text
  matched one request at a time over 300 tokens (4 prompts), where plain
  batched steps flip near-ties within ~150 characters.
  `AIRUN_NO_HC_ROWS=1` goes back to turns of `TURN_DECODE` (200 ms) solo
  (`take_turn`). Several rows compute their activations in int8 where one row
  stays f32, so a row's logits differ from one at a time (up to ~6 on Qwen4,
  a few greedy tokens); with `AIRUN_MATVEC_F32=1 AIRUN_MOE_F32=1` they match
  to 1e-3 (`crates/airun-core/tests/rows.rs`, ignored,
  `AIRUN_TEST_ROWS_GGUF`, `--test-threads=1`). The rows' logits are one
  product, in a plain step, a batched verify and the batched drafts: the f32
  matvec ran the 248k-row head once per row (~6 of a ~35 ms 4-row step). A
  long prompt joining running streams is prefilled in
  parts of ~`TURN_PREFILL` (500 ms, sized from the last part's speed;
  `prefill_part`) between `TURN_DECODE` of batched steps (or turns), so no
  stream stops for a whole prefill (17k tokens joining three Qwen4 streams:
  max gap 0.6-0.9 s). Overlapping requests'
  greedy text may differ from one at a time (sum order). Every slot gets the
  whole `-c` (llama-server divides it); `pick_slot` scores each free slot
  (`slot_score`): reused prefix, less a KV-in-RAM penalty that grows with
  the share of its caches in RAM and the prompt length (`RAM_SLOT_PENALTY`
  tokens at 16k+ with all in RAM), less the other conversation's tokens it
  would evict. The pick then moves into the free slot with the fewest
  caches in RAM (`place`, `Runtime::swap_slots`: layers placed alike swap
  buffers, the others swap their filled cells through the KV stage), and a
  running request moves up the same way when a better slot frees
  (`promote`): a 17k-token Qwen4 conversation left in a slot with 10 caches
  in RAM decoded at 13 tok/s alone, 53 once moved. A batched step
  with any row's cache in RAM runs the attention row by row.
- **Drafts or none in a batched step is measured** (`rows_tuner.rs`): per
  number of conversations, the length in use against its neighbour for 32
  steps, first after 48 steps, then every 256 to 1024 (longer while the
  neighbour loses); it takes over at 4% more tokens per ms.
  `AIRUN_DRAFT_FIXED=1` or `AIRUN_ROWS_DRAFT` turn that off. A plain batched
  step keeps the MTP heads able to draft: it stores each row's hidden
  (`Runtime::heads_lag`) and a head pass takes up to `HEAD_LAG` (8) tokens a
  row at once (`catch_up_heads`), before a verify, a solo run or the next
  turn. Without it one plain batched step put a conversation's head out for
  the rest of the reply, alone included.
- **A panic in the scheduler thread** (`sched::supervise`) fails the running
  requests, empties every slot (`Runtime::recover`) and starts it again. If
  the panic came from inside a pass, what is half set could turn into wrong
  text: the thread stops, requests are refused and `/health` answers 503.
- **Turn cache on hybrids** (`TurnSnapshot`): the template rewrites the last
  answer's `<think>`, so the prefill snapshots the recurrent state at the
  prompt's last `<|im_start|>` and restores it next turn
  (`AIRUN_NO_STATE_SNAPSHOT=1`). The snapshot sits in VRAM beside the slot
  states (`snap_dev`, one per shard, counted in `ssm_bytes_per_layer`): the
  round trip through RAM cost ~190 ms a turn on a GPU behind PCIe x1. It holds
  no KV rows and no QSA pooled keys: both are kept by position and stay valid
  when the sequence is cut back (the pooled keys are ~30 MiB a layer at a 248k
  context; copied, they were not in the plan, and Flash-Next at `--parallel 4
  -c 248144` failed every prompt over a batch, out of VRAM). When
  the point falls inside a prompt chunk, each delta-net layer runs its
  convolution and recurrence up to it, copies its state, then the rest
  (`snap_mid`), so the turn's tail needs no pass of its own
  (`AIRUN_NO_MID_SNAPSHOT=1` stops the chunk there instead). A slot switched
  out moves its snapshot to RAM (`snapshot_to_host`). Tokenizing happens
  outside the runtime lock.
- **Images:** sentinel ids from the embeddings' hash, so the next turn reuses
  them. `<__media__>` is a slot only in `run --image` and `/completion` with
  `multimodal_data`; elsewhere a per-process random marker is used and the
  literal text stays text. `save_state` refuses a chat holding images. MTP
  stays on: `prefill_image` also runs the head over the image rows from their
  embeddings (`head_image_rows`, `head_embeds`), the turn snapshot works past
  an image, and only a prompt ending in an image decodes without MTP.
- **Stream replay** (`replay.rs`): requests with `X-Conversation-Id` keep
  generating without the client.

### HTTP API in llama-server's format

Routes, request fields and responses follow `llama-server`'s, so clients
built for it work unchanged:
- **Health and metadata:** `/health`, `/v1/health`, `/props` (with `details`),
  `/models`, `/v1/models`, `/slots`, `/metrics` (501).
- **Hardware (airun's own):** `/hardware`, from NVML (VRAM via
  `nvmlDeviceGetMemoryInfo_v2`, matching nvidia-smi); cached 0.7 s because a
  reading costs ~250 ms on two GPUs.
- **Generation:** `/completion(s)`, `/infill`, `/v1/completions`,
  `/(v1/)chat/completions`, `/(v1/)responses` (OpenAI Responses),
  `/v1/messages` (Anthropic), all streaming; token counting endpoints;
  `/tokenize`, `/detokenize`, `/apply-template`.
- **Documents:** `document.rs` turns text files and PDFs (`pdf-extract`, a
  utility, behind `catch_unwind`) into text; pages with no text give their
  largest image (lopdf; JPEG passed through, CCITT via `fax`, Flate/raw in the
  common color spaces) as a 1280 px JPEG. `attach_files` in serve.rs swaps
  `file` / `input_file` / `document` parts for a `<file name>` text part plus
  image parts before images are handled, and `/extract` serves the web UI's
  attachments (the page stores the text and page images, not the file).
- **Vision VRAM on Windows:** WDDM's reported free memory counts what other
  programs hold, so with `--mmproj` the loader plans from NVML's free memory
  and `vision_reserve` adds a margin for the CUDA context; forcing the encoder
  past the real free memory made Windows page the model (3x slower decode).
- **Embeddings** (`--embeddings`, `--pooling`), **slots** save/restore
  (`--slot-save-path`; on a hybrid the only way to resume a long prompt), and
  **controlled reasoning** (budgets, `reasoning_control` +
  `POST /v1/chat/completions/control`; both turn off GPU argmax and MTP).
- **Unsupported** endpoints answer like llama-server without the feature
  (rerank, audio, `POST /props`, `/lora-adapters`), and read the body first
  (otherwise the client sees a reset instead of the 501).
- **Template:** the GGUF's own Jinja template (`chat.rs`, minijinja with
  Python string methods), like `--jinja`. The response is split into
  `reasoning_content`, `content` and `tool_calls` (Qwen3.5+ XML or JSON).
  Responses and Messages are converted to the chat form and back. A
  streamed `/v1/chat/completions` sends XML calls as they are written
  (`DeltaSplitter::stream_tools`): id and name, then the arguments' JSON in
  pieces that only grow (a value that may still parse as JSON is held whole,
  as `parse_tool_call` reads it), closed at the end even when cut short;
  JSON-form calls come whole at the end. The other streams still send calls
  whole at the end.
- **Sampling:** llama.cpp's full chain (penalties → DRY → top-n-sigma →
  top-k → typical → top-p → min-p → XTC → temperature; mirostat 1/2).
  `ignore_eos` is a -inf `logit_bias`. Probabilities come from the raw
  logits' softmax, before the samplers.
- **Grammar** (`grammar.rs`): full GBNF and a llama.cpp-style JSON schema
  converter (property order kept: `serde_json` uses `preserve_order`). With
  `<think>` open, the grammar waits for `</think>`.
- **Default difference:** OpenAI requests without `repeat_penalty` use
  `--repeat-penalty` (1.1); llama-server uses 1.0. The native `/completion`
  uses 1.0.
- **Verification:** `tests/api_conformance.py` compares two servers key by
  key and by SSE event names.

---

## 11. Pitfalls that have already cost time

1. **CUDA ordinal ≠ nvidia-smi index.** CUDA orders by speed by default.
   Always show the PCI bus id next to the ordinal; nsys may label GPUs
   swapped, check by bandwidth.
2. **No P2P on consumer GPUs** (`cudaDeviceCanAccessPeer` = 0): copies between
   GPUs go through RAM, and splitting costs decode. Splitting by free VRAM
   once put half the 27B on the slower card (-28% decode).
3. **CUDA 13 removed fields from `cudaDeviceProp`.** Never bind that struct
   from Rust — use the shim in `kernels/device.cu`.
4. **`gen` is a reserved keyword in edition 2024.**
5. **Tied embeddings** (Qwen3-1.7B has no `output.weight`): a multi-GPU split
   mirrors the table; the planner accounts for it.
6. **Relative error is the wrong metric for a dot product.** The selftest
   uses *backward* error (bound ∝ `sum|w*x|`). Do not loosen the tolerance.
7. **Test data must be physically plausible.** Random bytes in MXFP4's E8M0
   overflow f32; random f16 scales on the CPU hit subnormal arithmetic (18x a
   normal FMA; the pool threads flush denormals).
8. **A GPU-vs-CPU test proves both sides agree, not that they are right.**
   `rmsnorm_gated`'s "reference" repeated the wrong gate order. When a kernel
   passes and the model is bad, suspect the reference.
9. **A token is not a character.** Byte-level BPE splits accented letters;
   `from_utf8_lossy` on half a character destroys the bytes. All streaming
   goes through `StreamDecoder`.
10. **NVFP4 has an absolute magnitude floor.** A run of 16 weights whose peak
    is below ~5.9e-3 encodes as zeros. That is the format; a round-trip test
    with tiny data "fails" for the wrong reason.
11. **The repeat penalty applies once per distinct token** in the window
    (modern llama.cpp), not once per occurrence.
12. **`llama-perplexity -f` on Windows turns CRLF into LF**; airun reads the
    bytes. Normalize to LF before comparing. With the same text, `--chunk N`
    reproduces `llama-perplexity -c N`.
13. **YaRN is not linear scaling**: only the slow dimensions interpolate, and
    cos/sin scale by `1 + 0.1 ln(factor)`.
14. **NVFP4 exists in two conventions.** airun's blocks are self-contained;
    vllm/NVIDIA files add a `<base>.scale` F32[1] sidecar (≈1e-4) that the
    loader applies in `GpuTensor::global_scale` (it turns the GLU fusions off:
    SiLU is not scale-linear). MoE expert stacks take gate's and up's inside
    the expert kernels and down's on the routing weights; the reader's fused
    views (`attn_qkv_gate` and the like) give each part the fused sidecar. Without it the model gives NaN while the
    selftest passes. Diagnose by dequantizing real bytes with and without the
    scale and checking the weight magnitude.
    ModelOpt exports go further: one scale per expert on expert stacks (see
    the MoE section) and FP8 E4M3 (ggml type 43) with a per-tensor scale for
    attention, delta-net and the PLE table. FP8 has no kernel: `load_fp8`
    re-encodes it as Q8_0 with the scale folded in (so layers holding it
    must be in VRAM), and the PLE gather multiplies its rows by the scale.
15. **An A/B decision taken with another bug present is not reliable.** The
    delta-net gate order "won" only because the head mapping was also wrong.
    When fixing a layout, redo the earlier layout decisions.
16. **`-b 1` prefill** goes through the decode graph; each replay must wait
    for the previous one before rewriting the pinned token/position slots.
17. **A failed scratch cudaMalloc leaves the error** for the next launch check;
    clear it when falling back.
18. **`cargo test <filter>` runs matching tests in parallel**: two benchmarks
    at once measure nothing.
19. **`pkill -f "airun serve"` kills the shell running it**; use `pkill -x
    airun`.
20. **The expert cache's uploads cannot be captured.** With missed experts
    read from the host (`MoeScratch::upload`), a MoE layer reads its routing
    back mid-pass; every graph path, MTP's verify, head and advance included,
    checks `Runtime::uploads_experts` (otherwise CUDA error 900/901 on the
    first draft, seen on one GPU where the experts stream from the file).
21. **The default `perplexity` never runs the MTP path.** It feeds the text
    one token at a time through the main model only; a change that reaches
    the verify's few-token kernels or the MTP head needs a `--draft`
    acceptance check too (same binary and seeds, variants alternated).
    Converting the hc inject matrices and routers to BF16 held perplexity and
    cut Qwen4-35B-A3B NVFP4's draft acceptance by about a fifth.

---

## 12. Tried and discarded

Measured; do not repeat without a new reason.

- Staging a few-token Q8_0 matvec's rows in shared memory with 16-byte
  `cp.async` copies (the 34-byte blocks are only 2-byte aligned): slower.
  In isolation `airun_matvec_q8` already reads at 87–97% of a pure streaming
  read for 1–3 tokens (70–80% at 8).
- With prompt chunks graphed: reading the next chunk's PLE rows on a thread
  while the GPUs run (within noise, the GPUs set the pace).
- A GPU's stream waiting for its chunk graph's upload: a new graph's upload
  only progresses while the GPU is idle, and the chunk started ~90 ms late.
  Updating the previous chunk's graph instead (`AIRUN_GRAPH_UPDATE=1`)
  avoids the upload but measured within noise.
- Fewer blocks (1–2 instead of 8) for the kernel that writes a chunk's rows
  to RAM: no change.
- Every GPU's chunk copy out on the copy engine (`AIRUN_HANDOFF_DMA=1`, the
  next chunk's inputs prefetched): ~8% slower than the kernel copy on the
  middle GPUs.
- L2 prefetch on a second stream; process GPU priority
  (`D3DKMTSetProcessSchedulingPriorityClass`); 1–2 rows per warp in the decode
  GLU; a double K/V buffer in decode attention; `cp.async` tiles in decode
  attention; grouping GQA heads or spreading them over several blocks.
- SwiGLU in the epilogue of the `up` GEMM (slower than inside the FP4
  quantizer). FP4 matmul with 2-block stages and 4 buffers (-26%).
- A tensor-core int8 verify kernel (`matvec_nvfp4_mma8_kernel`): won in
  `matvec_bench` (L2-resident), lost in the model (verify 26.5 → 37.6 ms).
- Reorganized delta-net recurrences (tiles of 4/16 tokens, one column per
  warp, 4 slices of 32).
- Disk read-ahead of streamed experts (next 1–3 layers' routers on this
  layer's FFN input, read into the file cache): predicted 51–61% of the misses
  but only ~40% of what it read was used; on a ~800 MB/s random-read NVMe the
  extra bytes made decode 8–13% slower.
- Expert prefetch before the FFN (`AIRUN_EXPERT_PREFETCH=1`): predicts 72% of
  copies but the copies beside attention slow the other kernels.
- A Q8_0 copy of a Q5_K output head for MTP (more bytes, not fewer).
- A 32k draft vocabulary for Qwen4-35B-A3B NVFP4 (`AIRUN_DRAFT_VOCAB`; 64k by
  default): within noise on prose.
- Drawing MTP drafts at another temperature than the sampler's (x0.8 to x1.25)
  or without its cuts, and mixing in what the verify before said of the same
  position: no more, or fewer, accepted (1,626 recorded positions).
- Pacing drafts by the drawn token's own q, by how sure the row is, or by both
  with the head's probability: none tells a taken draft better than the head's
  probability alone.
- `matvec_k_wide_kernel` for one token: 5% over the f32 kernel on a 50 MB
  matrix, nothing on smaller ones (with 2 to 4 it is 10–35% faster).
- A delta-net layer's gate as a launch of its own beside `delta_verify`, or the
  recurrence on the stream of the products so that the output product reads
  ahead during it: both read what the other needs the memory for.
- Drafts drawn from the head's estimates (`head_look.cu`) without the exact
  logits of the best: 3 in 100 fewer were taken, more than the time it saved.
- A block's kernels in one chain of early starts (each lets the next one in
  before its own input is there): see the mixes in §7.
- Holding `matvec_q6k_wide_kernel`'s 4-token variant to 96 registers with
  `__launch_bounds__` minimum blocks: its accumulators spill to the stack and
  it ran ~20x slower.
- Longer drafts than 4–5 on dense models (acceptance falls, the multi-token
  kernel takes 8).
- A draft length set once per some steps from measured step times: it learned
  too slowly for a text whose passages differ; `draft_pace.rs` decides draft
  by draft.
- Reshaping the head's distribution (a temperature of its own, sharper or
  flatter) before drafts are drawn; two drafts for one position (a tree):
  neither accepted enough more to pay for its rows.
- Drafts looked up in the text so far (n-gram matches), for free text: too few
  matches; not measured on code or edits.
- A smaller projection of the head as an index over its rows, to pick the ones
  a draft scores: more to read than the learned words.
- A raised CPU spin wait (`AIRUN_CPU_SPIN_US`): spinning threads starve the
  thread driving the GPU.
- Unpinned memory for the expert RAM tier (page file); VRAM expert slots
  evicted by count instead of recency; more VRAM slots via a smaller reserve.
- Rebalancing less often (hit rate falls more than swaps cost).
- Copying the experts it guesses from RAM to VRAM before the routing is
  known; predicting them by the token's id alone; bringing the CPU's experts
  into its caches without decoding them; huge pages for the experts in RAM;
  prefetch instructions inside the CPU's expert kernels.
- For the pool of experts: the most used experts on both GPUs, or every expert
  split in two halves (the slow link's round trip stays, for less work);
  scores for the moves mixed with a long memory; dealing slots by what the
  CPU is expected to have too much of.
- Work of the first GPU moved to the pool's: the gates of the attention's
  output, part of the q/k/v product or of the attention's output. Each needs
  an answer within the layer, over the slow link.
- The routing gate, or the shared expert, as launches of their own beside the
  other experts, on the same stream or one of high priority: a launch more
  costs what the overlap saves.
- Reading matrices ahead into the L2 cache with prefetch instructions, with an
  extra kernel beside a busy GPU's own, or with a kernel resident for the
  whole pass. It pays where a kernel has to wait anyway (`l2_ahead.rs`,
  `pool_ahead.rs`).
- Fences or flags per line for rows in host memory: a mark inside each
  16-byte piece needs neither (`lines.cuh`).
- Conditional graph nodes to end a chain of drafts on the GPU: they cost more
  than the host's decision between two graphs.
- More blocks for the expert exchange (16 blocks 7.9 GB/s each way, 32+ 6.3,
  1–8 about 11); AVX2 gathers for the IQ codebooks in the CPU expert kernels
  (scalar loads 4–10% faster).
- Layer-by-layer prefill with layers only in pinned RAM (loses the GPU
  overlap; kept only with layers on disk or a single GPU).
- Warming the PLE table through the OS file cache without dropping the pages
  of the weights already in VRAM first: the table's went before theirs and it
  stalled at ~35% cached. The same with the system's own read-ahead, which
  took a page of the table for each one it read.
- `--parallel` rows graphs captured in pieces per shard (like the verify's)
  instead of one per shard: no gain outside nsys, which inflates launches.
- Accepting a step's drafts as a block instead of one by one (block
  verification, Flash-Next at temperature 0.7): 0.4% more accepted drafts.
- A correction of the MTP head learned from the model's own replies (low-rank
  plus a bias per word): a first draft taken 60.8% of the times instead of
  60.6% on replies it had not seen, less with more training.
- Kernels instead of memcpy nodes for a verify graph's small copies: within
  noise.
- `--parallel` prefill parts sized from a least-squares fixed + per-token
  cost, at least 3x the fixed cost (Qwen4-35B-A3B, 17k-token prompt joining
  three streams): 512-token parts at ~500 tok/s against 420-600 with the
  500 ms rule, and longer gaps for the other streams.
- PLE row reads with `FILE_FLAG_RANDOM_ACCESS` (same) or
  `FILE_FLAG_NO_BUFFERING` (4x slower: the file cache holds many rows);
  `disk_bench small_random_reads`.

**Open levers:** a 3-bit weight format and a block drafter (the two big
jumps); the launches of a one-token draft, whose latencies are a third of it;
mixed gate/up types in the MoE kernels; pool experts that follow the text (its
experts stay where the load put them); KV loans with several slots; wide-load
q8_0 KV dequant in attention; Q6_K's split k16 MMAs; automatic `-b` for
streamed experts; admission of several prefills at once in `--parallel`; the
CPU-vs-copy choice for RAM layers ignores the weight type and the link's
bandwidth; a model that fits only the slower GPU should be weighed against
splitting.

---

## 13. Keeping the docs clean

This file, `README.md`, `CONTRIBUTING.md` and `docs/FLAGS.md` describe the
project **as it is now**. They are not a lab notebook.

- **Update in place.** When something changes, edit the section that
  describes it; do not append a dated section that contradicts an older one.
  If a statement is no longer true, delete it.
- **No session logs.** Before/after tables, per-run numbers, "today I tried",
  and descriptions of one machine (its PCIe slot, its other programs) do not
  belong here. Keep the result and, if it matters, one number.
- **Failed experiments go to §12** as one line with the reason, not as a
  section.
- **Reference only files that are in the repository.** `benchmarks/` is
  git-ignored: do not point readers at it.
- **Tasks and progress go in [Tasks.md](Tasks.md)**, the one tracking file
  that is committed. Add or move an entry when you start (`In progress`),
  finish (`Fixed`) or find a problem you leave open (`Warn`), in the format at
  the top of that file; `pending` as the hash until the commit exists. Do not
  delete entries: the maintainer prunes it. A known open problem goes there,
  not in a new section here.
- **Any other file you create to track or monitor something** (notes, logs,
  benchmark output, profiler captures, scratch scripts) goes in a git-ignored
  place: `benchmarks/`, `local/`, or any `*.local.*` name. If you need a new
  location, add it to `.gitignore` in the same change. Never commit them.

---

## 14. Style

- Comments explain **why**, not what. If a comment paraphrases the code,
  delete it.
- Every error message must tell the user **what to do**. Compare: "failed to
  load model" (bad) vs. the message in `error.rs` that says how much VRAM was
  missing and which flags to change (good).
- Every `unsafe` block needs a `// SAFETY:` comment justifying it.
- Tests check behavior, not implementation. Prefer tests that would fail if
  the logic were wrong, not just if it changed.
- Code, comments and documentation are in English.

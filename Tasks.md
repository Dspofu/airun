# Tasks

> What is being worked on, what was finished and what is known to be wrong.
> Agents add and update entries here; the maintainer prunes the file by hand.
> Rules: [AGENTS.md §13](AGENTS.md#13-keeping-the-docs-clean).

<!--
Entry: - commit `{hash}` | `{author}` - `{AI}` | {message}
  - {hash}: short hash; `pending` until committed, then replace it.
  - {author}: the git author. {AI}: the agent that did the work, or `-`.
  - {message}: one line. Optional detail as one indented line below it.
Newest first. Move an entry between sections instead of duplicating it.
-->

## In progress

[ ] - commit `pending` | `Dspofu` - `Claude` | Qwen4 Flash-Next decode on an RTX 5060 Ti (PCIe 4.0 x8): ~31-33 tok/s; a rebalance stops the GPU ~27 ms every 8 tokens
  - Swaps moved beside decode gave the same speed (the copies share the DDR5 the CPU experts read); discarded, AGENTS.md §12.

## Fixed

[X] - commit `6c1eca8` | `Dspofu` - `Claude` | The 2/5-of-RAM pin cap (a Windows limit) applied on Linux too, so a MoE whose missing experts fit the free RAM streamed them from the file
  - Qwen4-35B-A3B Q4_K_M on one RTX 3060 (16.8 GiB of experts outside VRAM, 30 GB RAM): `run --draft 6` 18.7 -> 35.0 tok/s; the user's `serve --parallel 4 -c 248144 --draft 6` one request ~31 tok/s, three at once ~33 summed (before, three did not finish in 10 min).

[X] - commit `01d17ac` | `Dspofu` - `Claude` | `--draft` with the expert cache uploading experts from the host (one GPU, experts read from the file) failed with CUDA error 900/901 (stream capture invalidated) on the first draft: MTP's verify, head and advance graphs did not check for uploads
  - Qwen4-35B-A3B Q4_K_M on one RTX 3060, `run --draft 6`: failed before, now 6.1 tok/s with 52% of drafts accepted; cargo test passes.

[X] - commit `81f22fb` | `Dspofu` - `Claude` | Qwen4-35B-A3B decode on 3 GPUs: fewer and shorter kernels per verify step (programmatic dependent launch in the captured graphs, the shared expert in two launches instead of six, the hyper-connection mix in five launches instead of eight, PLE rows read during the drafts, the MTP head's eh_proj read once a draft)
  - serve --draft 6 --parallel 4: one stream ~187 -> ~199 tok/s, four summed ~219 -> ~223; at a fixed 2 drafts (AIRUN_DRAFT_FIXED=1) the verify step 12.92 -> 11.96 ms, all five switches set against unset; prompt speed unchanged; perplexity bit-identical with and without AIRUN_NO_PDL=1 on the decode and batched-prompt paths; selftest 479/479 and cargo test pass.

[X] - commit `289fb96` | `Dspofu` - `Claude` | Qwen4 QSA layers: block scores of a prompt chunk tiled in shared memory, and attention through each token's selected cells on the tensor cores (decode, MTP verify, short messages, prompt chunks deep in a conversation) instead of the masked kernels that walk the whole context
  - 3 GPUs, serve --draft 6 --parallel 4: prompts of 32.9k/116k tokens ~6100/~4470 -> ~7130/~7490 tok/s; greedy decode with 32.9k/116k tokens of context ~139/~108 -> ~162/~145 (AIRUN_NO_QSA_SPARSE=1 against default); next-token logprobs as close to the FP32 kernel as the masked fp16 path; selftest 459/459 and cargo test pass.

[X] - commit `289fb96` | `Dspofu` - `Claude` | Qwen4-35B-A3B NVFP4 on 3 GPUs: faster prefill and decode (twin GPUs share the layers the fast one leaves; the prompt handoff goes through pinned RAM on streams of its own, each chunk's graph uploaded ahead and the next chunk's inputs queued before the copy out; staged prompt embeddings; int8 grouped kernels for NVFP4 experts; the MTP head's BF16 experts as Q8_0; short and few-row kernels for decode, verify and batched steps)
  - serve --draft 6 --parallel 4, prompts of 13.8k/32.9k/14k tokens: 2685/3444/3500 -> ~4200/~6100/~5900 tok/s; one stream 151 -> 182 tok/s, four summed ~193 (unchanged); greedy text identical with the new prompt paths on and off, perplexity 2.13 -> 2.12; selftest 447/447 and cargo test pass.

[X] - commit `7c7b1f8` | `Dspofu` - `Claude` | Prompts on a split over GPUs: each GPU's part of a chunk captured into a CUDA graph and launched once, so the GPUs overlap chunks instead of taking turns (the host blocked on a full launch queue)
  - Qwen4-35B-A3B NVFP4, 3 GPUs, serve --parallel 4: 16.5k tokens 2085 -> 3304 tok/s, 28.5k 2070 -> ~3050, 130k 1613 -> 2252; logprobs identical to launch by launch; 27B split over 2 GPUs even, off on one GPU; selftest 430/430 and cargo test pass.

[X] - commit `3c8e581` | `Dspofu` - `Claude` | Qwen4-35B-A3B `serve --parallel 4`: batched MTP (one draft a row) on by default for qwen4exp, its delta-net commit captured as a graph per GPU, and decode-sized PLE gathers (up to 256 rows) read on 64 handles
  - 3 GPUs, temp 0.7, summed: 2 streams 120 -> 153 tok/s, 3 streams 157 -> 180, 4 streams 188 -> 199; 4 x 30k tokens about even; commit 4.3 -> 0.16 ms host a step; graphed and launch-by-launch commits give identical text; with f32 paths the batched verify's greedy text equals one request at a time; selftest 430/430 and cargo test pass.

[X] - commit `39132af` | `Dspofu` - `Claude` | The load printed "layer split taken from --tensor-split" when the MoE expert planner chose the split (`SplitMode::Experts`), with no --tensor-split given

[X] - commit `6f4780a` | `Dspofu` - `Claude` | `/v1/chat/completions` with `stream: true` sent `tool_calls` in one chunk at the end; XML-form calls now stream as OpenAI does (id and name first, then `function.arguments` in pieces)
  - Arguments match the non-stream parse (unit tests feed replies byte by byte: long strings, numbers, objects, null/"nada", trailing newlines, several calls, JSON form between XML, cuts by length); live: 131-146 tool chunks for a ~550-character argument. Non-stream, Responses and Messages unchanged.

[X] - commit `1bdfe97` | `Dspofu` - `Claude` | Qwen4-35B-A3B `serve --parallel 4 -c 248144`, one ~130k-token conversation beside two short ones: batched steps take the top-64 logits per row, the QSA cell selection runs on a whole block of warps, and a plan that pins more RAM than is free fails with an error instead of the OOM killer
  - Three streams summed ~107/120 -> ~126/145 tok/s (cold/warm prefix); batched MTP verify for qwen4exp (PLE/QSA per row) works but loses, off by default (`AIRUN_ROWS_DRAFT`); `-c 1048576` fits here with `--parallel 2` (2 streams ~47-72 tok/s, few experts left in VRAM); selftest (new 1M-position selection case) and cargo test pass.

[X] - commit `6e6edf8` | `Dspofu` - `Claude` | A 16/32-bit output head always loads as Q8_0 (before: only when the weights did not fit); `AIRUN_NO_HEAD_Q8=1` keeps it as stored
  - Qwen4-35B-A3B ModelOpt NVFP4 (BF16 head on the 5060 Ti, -c 248144): 93 -> 101 tok/s, 104 -> 111 at `--draft 6`; wikitext-2 PPL 7.4258 -> 7.4267.

[X] - commit `c66b59b` | `Dspofu` - `Claude` | ModelOpt NVFP4 exports load: FP8 E4M3 (ggml type 43) re-encoded as Q8_0 with its `.scale` folded in, PLE rows scaled, and per-expert `.scale` stacks applied (gate in the expert kernels, up/down on the routing weights)
  - Qwen4-35B-A3B-NVFP4 "Qwen4 Nvfp4 Export" was refused at load; now 85-87 tok/s greedy (112 with `--draft 4`), coherent text; selftest and cargo test pass.

[X] - commit `76bf586` | `Dspofu` - `Claude` | Disk offload turns on by itself when the RAM is short (`--no-disk-offload` turns it off): Qwen4 Flash-Next IQ3_S on 2 GPUs + 32 GB RAM failed to load pinning 26.9 GiB of experts with 16 GiB free
  - The MoE test also counts the ~2/5-of-RAM pin cap; pin errors point to `--ram-reserve`. Same model now loads in 23 s, ~11-16 tok/s warm decode.

[X] - commit `9792c29` | `Dspofu` - `Claude` | Qwen4-35B-A3B `serve --draft 6 --parallel 4 -c 248144` with experts in RAM: prompts layer by layer with each layer's host-side experts copied to VRAM once per span; CPU experts take verifies of several tokens; verify graphs in pieces; the draft tuner tries shorter lengths and holds slow steps; int8 MoE kernels up to 15 tokens; narrow/few-column matvecs of 2..8 tokens and the MoE router get their own kernels; the output GPU's speculative commit queued after the drafts
  - One stream 60-78 -> ~98 tok/s, four streams ~135-141 -> ~150, prompts of 3.7k-17k tokens ~780-870 -> ~1340-1620 tok/s (layer sums and logits identical); selftest and cargo test pass; greedy text coherent (with experts in RAM it varies run to run, as before).

[X] - commit `db87060` | `Dspofu` - `Claude` | Qwen4 (qwen4exp) MTP head: `--draft` drafts with `blk.N.nextn` (streams in through `eh_proj`, out through `nextn.hc_head`); the verify defers the PLE conv history to the commit
  - Qwen4-35B-A3B NVFP4, `serve --parallel 4 -c 248144 --draft 6`, one request: code 104 -> 136-165 tok/s, chat 106 -> 134, story 106 -> 114; batched steps still do not draft.

[X] - commit `f0fc542` | `Dspofu` - `Claude` | NVFP4 files with per-tensor `.scale` sidecars on MoE expert stacks (qwen4-35b-a3b-nvfp4) were refused; gate/up scales now go into the expert kernels before the SwiGLU, down's into the routing weights
  - The same file wrote noise once loaded: fused tensors split by the reader (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) lost their `.scale`. Selftest case with non-unit gate/up scales on the f32, int8 and grouped kernels.

[X] - commit `f0fc542` | `Dspofu` - `Claude` | NVFP4 Qwen4 prefill of 512+ tokens hit an illegal address: the FP4 activation buffer was sized without the hyper-connection width (4 x n_embd)

[X] - commit `a278cc5` | `Dspofu` - `Claude` | `serve --parallel` on Qwen4 (qwen4exp) now advances the requests together in one pass: QSA keys, PLE history and n-gram hashes stay per slot (4 streams 62 -> ~113 tok/s summed; the rows' logits were the 248k-row head read once per row, now one product)
  - The f32 and batched rows match to 1e-3 with exact kernels (tests/rows.rs); a long prompt joining batched streams is prefilled in ~500 ms parts (any model).

[X] - commit `a278cc5` | `Dspofu` - `Claude` | `--parallel`: a request in a slot with KV caches in RAM stayed there after a better slot freed (17k-token Qwen4 chat alone at 13 tok/s); slots now swap conversations (`Runtime::swap_slots`, cells through the KV stage), so it moves up (53 tok/s), and a new chat takes the best free slot while the cached chat there moves instead of being evicted

[X] - commit `a278cc5` | `Dspofu` - `Claude` | MoE experts in RAM on two GPUs both under 8 GB/s of host link (5060 Ti on PCIe 3.0 x8, 3060 on x1) were spread over both, and the x1 card read its missing experts every prompt pass; a link under half the best now gets whole layers (Qwen4-35B-A3B --parallel 4 -c 248144: 17k-token prompt 965 -> 1633 tok/s, decode 1 stream 62 -> 71, 4 streams ~113 -> ~133)

[X] - commit `5e1adea` | `Dspofu` - `Claude` | `--parallel` on a MoE with experts in RAM gave VRAM expert slots to every slot's full-context KV: slots 1.. now count as in RAM when sizing the experts (Qwen4-35B-A3B, --parallel 4 -c 248144: 168 -> 218 of 256 experts, a 17k-token prompt 495 -> 960 tok/s, one joining three streams 271 -> 626 tok/s)

[X] - commit `5e1adea` | `Dspofu` - `Claude` | `serve --parallel 4 -c 248144` on Qwen4-35B-A3B failed to load out of VRAM at -b 1024 and above (the automatic batch picked 2048): the plan missed ~580 MiB on the first GPU; MoE layer matrices now share one allocation, the expert stage buffers and 2 MiB rounding of KV caches are counted, and a runtime buffer that does not fit takes the next rung

[X] - commit `6295ed2` | `Dspofu` - `Claude` | `--parallel` on Qwen4 (qwen4exp) stopped streams for seconds: turns of 64 tokens held each of 4 streams ~3 s, and a long prompt joining was prefilled whole; turns are now 200 ms and long prompts go in ~500 ms parts (4 streams: max gap 3.15 -> 0.66 s at the same 64 tok/s summed)

[X] - commit `858f7c7` | `Dspofu` - `Claude` | Free RAM in a cgroup counted shmem as reclaimable page cache: CUDA's pinned experts (11 GiB on one RTX 3060, 16 GiB limit) are shmem, so the n-gram table copy started and the process was OOM-killed; shmem is now subtracted

[X] - commit `858f7c7` | `Dspofu` - `Claude` | Without -b the prompt batch grows to 2048 or 1024 when the GPUs hold its scratch at no cost (same weights in VRAM and context, or at most 5% of the MoE expert slots); was always 512

[X] - commit `858f7c7` | `Dspofu` - `Claude` | The background n-gram table copy says when it finishes, or why it stopped (RAM below --ram-reserve, read error)

[X] - commit `25bd6e2` | `Dspofu` - `Claude` | Qwen4 prefill on Linux read the PLE n-gram table at ~100-250 tok/s: each fault on the mapping read 128 KiB around an ~88-byte row; the table is now MADV_RANDOM and gathers MADV_WILLNEED their pages (cold table 84 -> ~750 tok/s on a SATA SSD)

[X] - commit `25bd6e2` | `Dspofu` - `Claude` | The PLE table is copied into RAM in the background when free RAM holds it besides --ram-reserve; Qwen4-35B-A3B on two GPUs: 4k-token prompts ~2900 tok/s, 32k ~2300 (llama.cpp b12994 on the same GPUs: ~570-740)

[X] - commit `25bd6e2` | `Dspofu` - `Claude` | After load, the weights' file mapping is released on Unix: mapped, the weights already in VRAM stayed resident (~23 GB) and Linux evicted anything read later first; RSS of the mapping ~23 GB -> ~0.2 GB

[X] - commit `25bd6e2` | `Dspofu` - `Claude` | Free RAM respects cgroup v2 limits (containers, systemd units): MemAvailable alone let a 13 GB copy start inside a 12 GB limit

[X] - commit `25bd6e2` | `Dspofu` - `Claude` | Hyper-connection mixes quantized their widest input twice (down, then inject after up overwrote it); inject now runs right after down, same bits, ~1% prefill

[X] - commit `3ce68eb` | `Dspofu` - `Claude` | `serve --parallel N` on Qwen4 (qwen4exp) failed to load ("run it with --parallel 1"); each slot now keeps its own QSA keys and PLE history and the slots take turns of 64 tokens
  - Qwen4-35B-A3B, 4 slots, temp 0: 4 concurrent requests give the same text as each alone (with every expert in VRAM; experts in RAM vary run to run, AGENTS.md §9).

[X] - commit `47e0391` | `Dspofu` - `Claude` | MoE model whose KV cache left too little VRAM for the active experts failed to load, advising `--alloc auto` (the mode in use); the expert plan now moves the fewest KV caches to RAM and the planner keeps them there
  - Qwen4-35B-A3B on an RTX 5060 8 GB at `-c 262144 --kv-type q8_0`: fails -> ~55 tok/s (37.5 at position 32768), same tokens as all-VRAM. The context fallback replans the experts; the error's advice follows the --alloc mode.

[X] - commit `47e0391` | `Dspofu` - `Claude` | Plain sampled decode samples from the GPU's top 64 logits (`forward_sparse`) instead of copying the 248k row: same tokens per seed, host sampling 0.14 -> 0.01 ms, decode speed unchanged within noise

[X] - commit `47e0391` | `Dspofu` - `Claude` | Sampling with top-k picked candidates with a select over the whole vocabulary (~0.55 ms a token on Qwen4's 248k, GPU idle meanwhile); one blocked pass now takes ~0.15 ms, Qwen4-35B-A3B ~64 -> ~66 tok/s

[X] - commit `47e0391` | `Dspofu` - `Claude` | `AIRUN_DENSE_Q6K=1`: dense Q8_0 matrices converted to Q6_K at load; Qwen4-35B-A3B on an 8 GB GPU keeps 56-63 tok/s with other apps open (21-67 without), same peak, perplexity +0.5%

[X] - commit `47e0391` | `Dspofu` - `Claude` | MoE layers with Q4_K/Q5_K experts (most K-quant GGUFs) never used the CPU expert path and copied every RAM expert over PCIe; Qwen4-35B-A3B Q4_K_M on an RTX 5060 8 GB: ~35 -> ~66 tok/s, perplexity unchanged

[X] - commit `47e0391` | `Dspofu` - `Claude` | Qwen4-35B-A3B GGUFs failed to load: fused `attn_qkv_gate`, `ssm_beta_alpha` and `hc_*_down_inject` tensors now read as their parts; the template's `{% generation %}` tag parses
  - `--draft` on qwen4exp is now ignored with a note (its MTP head is not implemented) instead of failing on `blk.40.attn_norm`.

[X] - commit `3fe3354` | `Dspofu` - `Claude` | `/props` and `/slots` said `total_slots: 1` and speculative off whatever `--parallel` and `--draft` were; clients sizing their queue from them saw one slot
  - Now `total_slots` is `--parallel`, `/slots` lists one entry per slot (busy and last request each) and both report MTP drafting. "processing" in /hardware no longer goes false while another request still runs.

[X] - commit `3fe3354` | `Dspofu` - `Claude` | `serve`: a short job (max_tokens <= 64, prompt <= 4096) arriving during a reply now runs alone ahead of it instead of batching both without MTP
  - 27B, an ~880-token title prompt every 2.5 s during a 1500-token reply: 44.0 to 47.1 tok/s. Small: MTP already resumed after each batched stretch.

[X] - commit `4628ea4` | `Dspofu` - `Claude` | `serve --parallel N`: a request for another chat took slot 0 (the only one all in VRAM) and evicted the conversation there
  - `pick_slot` now counts the evicted conversation's tokens and scales the KV-in-RAM penalty with the share in RAM and the prompt length. Two chats in turn on the 27B: every follow-up reused its turn (was 0 cached).

[X] - commit `4628ea4` | `Dspofu` - `Claude` | Load: one upload thread per GPU, tokenizer built meanwhile, KV caches in RAM pinned during the upload
  - 27B `serve --parallel 4 -c 248144`, two 5060 Ti (second on PCIe x1), file cached: 16.7 to 13.6 s. The x1 link (8.6 GB) is now the load.

[X] - commit `4628ea4` | `Dspofu` - `Claude` | Chat turn snapshot kept in VRAM and taken inside the prompt chunk; each turn copied 151 MB of state to RAM and back and ran its last 3 tokens as a pass of its own
  - 27B same command, ~25 new tokens a turn: prefill 258-275 to 105-125 ms; first request ~300 to ~130 ms. Same logprobs as a whole-prompt prefill (AIRUN_NO_DELTA_CHUNK=1).

[X] - commit `4628ea4` | `Dspofu` - `Claude` | A chat with an image lost MTP for every later turn and prefilled again from the image on
  - The head now runs over the image rows (their embeddings) and the turn snapshot works past an image. 27B, 4-turn image chat: 24.9 to 41-48 tok/s, follow-up prefill of ~30 tokens instead of the text since the image.

[X] - commit `d4b700c` | `Dspofu` - `Claude` | MTP draft length tuned live from measured step times and per-position acceptance; `--draft N` is the most
  - 27B, two 5060 Ti, `--draft 6`, temp 0.7: code 76.6 to 80.4 tok/s; chat and a story over 6 seeds 53.0 against 51.6 (fixed 4) and 50.9 (fixed 5). AIRUN_DRAFT_FIXED=1 goes back.

[X] - commit `d4b700c` | `Dspofu` - `Claude` | MTP with temperature or repeat penalty copied 5 whole logit rows to the host every step; now the GPU sends each row's best 64 (top-k kernel)
  - 27B `serve --parallel 4 -c 248144 --draft 4`, two 5060 Ti (head card on PCIe x1), temp 0.7 + repeat penalty 1.1: step 56.6 to 49 ms; chat 50 to 58.6 tok/s, code 60-68 to 71-80. Same text.

[X] - commit `fb26c66` | `Dspofu` - `Claude` | MTP drafts learn head rows past the 64k prefix from the server's own text (saved per model); chat replies drafted at 22%
  - 27B `--draft 4`, chat replies: 53 to ~69 tok/s once warm. AIRUN_DRAFT_EXTRA=0 goes back.

[X] - commit `fb26c66` | `Dspofu` - `Claude` | Verify attention on tensor cores packed 16 (query, head) rows a warp, K decoded from raw rows, 3-stage cp.async; split-GPU delta-net commit graphed; NVFP4 5-6 token matvec width
  - 27B q4_0 `--parallel 4 -c 248144 --draft 4`: 128k decode 69.4 to 83-87 tok/s, 2k 82.7 to 88-91. 128k verify layer on the 5070 Ti 576 to 299 us.

[X] - commit `5abae8e` | `Dspofu` - `Claude` | `serve --parallel N` with KV in RAM put every slot's cache of whole layers there, slot 0 included; now one slot's cache at a time, slot 0 last
  - 27B q4_0, `--parallel 4 -c 248144 --draft 4`, 128k prompt: decode 37.8 to 79.7 tok/s, prefill 2096 to 2279. Each slot still gets the whole -c (llama-server divides it).

[X] - commit `5abae8e` | `Dspofu` - `Claude` | MTP verify attention on fp16 tensor cores; at long context MTP gained nothing (scalar FP32 verify)
  - 27B q4_0 KV, `--draft 4`, 128k prompt: decode 32.2 to 72.8 tok/s (2k: 74.9 to 86.4). AIRUN_NO_MMA_VERIFY=1 goes back.

[X] - commit `5abae8e` | `Dspofu` - `Claude` | Prefill over a q4_0/q8_0 cache at head_dim 256 ran at half the f16 rate at 128k; rows now staged raw by cp.async
  - 27B q4_0, 128k prompt: 1189 to 1790 t/s in bench; with the user's serve command 1440 to 2096.

[X] - commit `772e19c` | `Dspofu` - `Claude` | Dense IQ prefill on int8 tensor cores (MMQ) from 64 tokens: IQ2_S, IQ3_XXS (cp.async) and IQ3_S, codebook in shared memory, fused gate/up
  - 27B IQ2_M on the 3060, pp512: 139 to 492 t/s (llama-bench 509), pp128 91 to 443. Perplexity unchanged (11.70 both paths). AIRUN_NO_IQ_MMQ=1 goes back.

[X] - commit `772e19c` | `Dspofu` - `Claude` | MoE files the kernels misread were loaded and wrote "!!!!"; now refused with a message
  - Per-expert NVFP4 `.scale` sidecars (F32[n_experts]) and gate/up experts of different types. Qwen3.6-35B-A3B-NVFP4-MTP-HQ has both. Support is open (see Warn).

[X] - commit `09ab5c4` | `Dspofu` - `Claude` | Web UI and API take documents: text files in any encoding and PDFs; scanned pages go to the vision model as images
  - Attach button always visible; /extract for the page; file / input_file / document parts in the APIs; request limit 64 MiB. Scans in JPEG, CCITT, Flate; not JBIG2 / JPEG 2000.

[X] - commit `09ab5c4` | `Dspofu` - `Claude` | --mmproj on a full 12 GB card failed ("0 B free") or, forced, paged the model to RAM
  - WDDM over-reports free VRAM; with vision the plan uses NVML's free memory plus a 320 MiB margin. 27B IQ2_M + vision: loads, ~13 tok/s instead of failing.

[X] - commit `d951d88` | `Dspofu` - `Claude` | FFN split allowed up to 3/4 of the feed-forward in RAM (was 1/2)
  - 27B Q4_K_M on the 3060: 6.1 to 6.5 tok/s, 11.7 to 13.0 with --draft 3. Q8_0 (needs more) unchanged at 2.8 / 5.4: bound by RAM bandwidth.

[X] - commit `d951d88` | `Dspofu` - `Claude` | Decode attention on fp16 tensor cores (sm_80+), quantized KV staged raw
  - 35B-A3B Q4_K_M on the 3060, 256k ctx, q4_0 KV, 160k filled: 16.2 to 49.6 tok/s. New selftest: random-cache split decode against the CPU.

[X] - commit `d951d88` | `Dspofu` - `Claude` | Dense IQ types on integer kernels up to 63 tokens (matvec_iq_kernel), draft vocabulary 64k by default
  - 27B IQ2_M on the 3060, 400 tokens: decode 4.5 to 24.8 tok/s; --draft 3 3.5 to ~46 tok/s (code) / ~42 (Portuguese); 32-token prefill 12 to ~71 tok/s.

[X] - commit `12e1276` | `Dspofu` - `Claude` | Docs cleanup: AGENTS.md rewritten as current state, rules against doc junk, Tasks.md
  - Also documents NVFP4 on GPUs without FP4 tensor cores in the README.

## Warn

- commit `-` | `Dspofu` - `Claude` | The memory plan leaves out the QSA indexer's per-batch scratch on Qwen4 GPUs: block scores (64 x ctx/4 floats) and the cell mask or lists (batch x max(ctx/32, top_k + ratio) words), ~80 MB a GPU at 248k context
  - `plan::scratch_bytes` counts only the indexer's queries and keys and has no context argument; on a GPU planned to the last ~100 MB of its budget the load could fail. Not changed: the user's 3-GPU layout has room for it.

- commit `76bf586` | `Dspofu` - `Claude` | Qwen4 Flash-Next IQ3_S with experts streamed from disk decodes at ~3-12 tok/s, bound by the drive: ~35 experts (~70 MB) missing from VRAM per token, read at 400-800 MB/s
  - Predicting the next layers' experts and reading them ahead was slower (AGENTS.md §12). More RAM, a faster NVMe or a smaller quant is what helps.

- commit `-` | `Dspofu` - `Claude` | 27B chat replies on two 5060 Ti decode at 59-65 tok/s (`--draft 4`/`6`, 400-600 tokens), at the edge of 65; the layer split keeps each GPU idle while the other runs
  - Step 49 ms where the weights allow ~33: verify matvecs at 80-86% of DRAM bandwidth, the 4 drafts ~4.5 ms serial on the head GPU. Code replies reach 71-80.

- commit `-` | `Dspofu` - `Claude` | The 5070 Ti (PCI bus 06) fell off the bus while serving ("GPU is lost", nvidia-smi); earlier freezes logged TDRs mostly on bus 03 (5060 Ti, display card)
  - 27B serve `--parallel 4 -c 248144`, twice on 2026-11-25 (after ~40 h, then 1.5 h after a reboot): each time slot 0 in sampled decode (temp 0.7, no MTP) at 86.7k/87.4k context, 265 and 1367 tokens in. No driver event logged. Power/slot or a hung kernel at long context: not separated yet.
  - Again 2026-11-30 with the card at 250 W and BIOS defaults, at 9.6k-23k context, ~50 s into 100% load (210-235 W, 75 C), PCIe replays 0 up to the loss: not long-context specific.
  - After that loss, disabling and re-enabling the device left it absent from PCI enumeration (Code 45) until a reboot: the card dropped its link, which points to the card or its power, not to software.

- commit `-` | `Dspofu` - `Claude` | A slot with 2 of 16 KV caches in RAM decoded at 20 tok/s at 128k, slower than one with 8 (37.8); not explained
  - 27B q4_0 `--draft 4`, 5070 Ti: ~280 ms a verify pass, where copying 2 x 151 MB should cost ~15 ms. The current plan avoids it for slot 0.
  - Two 5060 Ti (second on PCIe x1), `serve -c 248144 --draft 6`, 16k chats: `--parallel 4` (26 of 64 slot caches in RAM) 10-14 tok/s off slot 0, `--parallel 2` (all in VRAM) 54-67. Measured before `a278cc5` (slots swap conversations); not rerun since.

- commit `-` | `Dspofu` - `Claude` | At long context `fill_fastest_first` leaves the prefill pipeline unbalanced
  - 27B q4_0, `-c 131328`: 55 of 64 layers on the 5070 Ti, 128k prefill 1790 t/s; `--tensor-split 40,24` gives 2434 (its decode cost not measured).

- commit `772e19c` | `Dspofu` - `Claude` | MoE kernels cannot apply per-expert NVFP4 scales nor read gate/up of different types (such files are refused)
  - Qwen3.6-35B-A3B-NVFP4-MTP-HQ needs both: layers 32-39 have gate NVFP4 and up Q4_K.

- commit `-` | `Dspofu` - `Claude` | 35B-A3B Q4_K_M decode measured 63.6 tok/s (natural text, q8_0 KV) where 73-75 was recorded; not bisected
  - Different prompt from the earlier measurement; rerun the same way before calling it a regression.

- commit `631bba0` | `Dspofu` - `-` | Stream-K MMQ under 32 tokens brought a 5070 Ti down (TDR); cause not found
  - Stream-K now starts at 32 tokens. If a card is lost again, try `AIRUN_NO_MMQ_STREAMK=1` first.
- commit `-` | `Dspofu` - `-` | `--expert-cache` with Qwen3.6-35B-A3B-NVFP4-MTP-HQ fails on the first request
  - "gate and up experts must share a type and layout".
- commit `-` | `Dspofu` - `-` | MoE with experts in RAM and batches of 2–15 tokens is not deterministic across runs
  - Sum order depends on residency; `AIRUN_MOE_OVERLAP=0` makes it deterministic.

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

[ ] - commit `pending` | `Dspofu` - `Claude` | Qwen4 Flash-Next IQ3_S on two RTX 5060 Ti (PCIe 4.0 x8 and 3.0 x1), `serve -c 262144` (the model's longest context) with the context full: goal 150 tok/s of decode, without lowering the quantization. Decode at ~125 tok/s; the web UI's game in one HTML file (short conversation) at 159-162
  - Done, a step of two drafts 17.5 -> 16.8 ms in all: both GPUs look at the high bits of their part of the output head and read whole only the rows that may matter (`head_look.cu`, AGENTS.md §10); wide kernels for Q4_K, Q5_K and IQ4_XS, which also take matrices of different types in one launch (`matvec_k_wide_kernel`, §7); the mix's kernels no longer let the next one in before their own input is there (`hc_mix.cu`, §7).
  - Tried without gain (AGENTS.md §12): block verification of the drafts, a drafting head corrected with the model's own replies, kernels for the verify graph's small copies, drafts drawn from the head's estimates, the recurrence in one chain with the products, experts held on both GPUs.
  - Where 150 stands: at 2.1 tokens a step it takes steps of 14 ms. The first GPU's reads at its full memory bandwidth, with the window between two verifies, are ~10.6 ms; the ~700 kernels that wait for one another and the waits for the other GPU and the CPU bring the best that can be expected to 13-14 ms (estimate). The dense matrices (~2.9 GB a step) cannot be shared with the second GPU over a x1 link.
  - Next, ~0.5 ms a step together: pool experts that follow the text (~0.2); the host's part between two drafts and before the first (~0.2); the few-token expert kernels for the MTP head (~0.06) and `draft_draw` (~0.04); a step's later drafts reusing the first one's index cells (~15 MB each).

[ ] - commit `1acd405` | `Dspofu` - `Claude` | Qwen4 Flash-Next IQ3_S on two RTX 5060 Ti (PCIe 4.0 x8 and 3.0 x1), `serve -c 248144 --kv-type q4_0 --draft 6 --mtp <head file>`: goal 120 tok/s of decode with the context full, and faster prompts, without lowering the quantization. Decode at ~122 tok/s, 119-128 by run
  - Stands at, with ~232k tokens of context and thirty unlike requests of 400 tokens (Portuguese, English, code; temperature 0.7): ~122 tok/s over four runs of the thirty (119.2, 119.3, 122.6 and 127.8; one run is good to about 1.5 tok/s, a text's 100-140), 17.7 ms a step, 2.1-2.3 tokens a step. The 232k-token prompt itself: ~790 tok/s. The web UI's settings (temperature 0.4, top-p 0.9) on a short conversation with `--mmproj`: a game in one HTML file, 19.9k tokens, 151.8 tok/s (~126 while it thinks, ~168 in the code).
  - How it works is in AGENTS.md §9 (the pool of experts, moves, passes of a few tokens) and §10 (a step, late states, the head on two GPUs, the drafts' words and how many); every part has its own switch in docs/FLAGS.md.
  - To measure: the server alone on the machine and the log saying that the n-gram table is in RAM. A text's wording moves its speed by 10 tok/s and prompts are not bit-reproducible with experts on the CPU, so compare builds by ms a step and tokens a step over the same ten requests and seeds, alternated; differences under 1% need more of them. Let the conversation only grow: the server resumes at the end of the last prompt, and a request that leaves it earlier reads all 232k tokens again (5 minutes). `AIRUN_SPEC_TIMING=1`, `AIRUN_HOST_TIMING=1` and `AIRUN_MOE_CPU_STATS=1` print where the time goes.
  - Next for decode, in this order: (1) a draft takes ~600 us, of which its ~187 MB of reads explain ~470 (the head file's large matrices are Q8_0; its launches already overlap): the drafts after a step's first could use its index cells instead of searching again, ~15 MB each; (2) the pool's GPU could score part of the head's other rows after the drafts' own (`head_share.rs`), and not hold the rows the first GPU scores: room for ~4 experts a layer; (3) the pool's experts never change: letting them follow the text is worth ~0.2 ms a step (`expert_moves.rs` moves only the first GPU's); (4) the pool's part of the routings (`POOL_SHARE`), measured once; (5) the first GPU reading layer 0's matrices into its L2 cache while the drafts run (`l2_ahead.rs`); (6) launches to fuse: the n-gram block's small ones, the router with the choice of experts; (7) the CPU's answers as self-validating lines (`lines.cuh`); (8) `save_expert_profile` on a thread of its own; (9) KV loans with several slots: `--parallel` above 1 turns them off, which costs experts in VRAM.
  - Next for prompts: the MTP head's pass over the prompt on the GPU of the layers, faster grouped MoE kernels, 10-bit lines for the prompt's rows over the slow link, `PARTS_A_BATCH`.
  - With `--parallel 4 --mmproj <file>` added: one request alone ~98-139 tok/s by text, 2 at once ~110 summed, 4 at once ~126 (short texts, prompts included).
  - Not checked: saving and restoring slots, `--draft` above 7, each off switch by itself, Windows (the code was only compiled on Linux), GPUs other than sm_120 (their kernels compile, none was run).

[ ] - commit `78c2562` | `Dspofu` - `Claude` | Qwen4-35B-A3B NVFP4 decode on one RTX 5060 Ti 16 GB (163 of 256 experts a layer in VRAM, the rest in pinned RAM): the step ran at ~half of what its bytes allow
  - Done: Q6_K decode kernel gives a row pair lanes for its halves only (narrow matrices left up to 62 of 64 lanes idle), decode ~+14%; `--draft`: the commit pushes each convolution history from the stashed rows instead of re-running the convolution (~1 ms a step) and runs after the drafts, so the last draft's PLE rows are read beside it (with the Q6_K kernel, `--draft 3` ~+12-17%); hc inject matrices and exactly-BF16 routers/alpha as BF16 at load, opt-in (`AIRUN_HC_INJECT_BF16=1`, `AIRUN_BF16_EXACT=1`; they lower MTP acceptance, see Warn). Then (commit `f234e1c`, see Fixed): the RAM experts on the CPU instead of PCIe, same-input Q6_K matvecs in one launch, fewer expert swaps with CPU experts; a `--draft 3` step ~18.7 -> ~14.0 ms, ~114/115/104 -> ~157/137/158 tok/s (chat/story/code, temp 0.7). Left (GPU idle ~0.7 ms a step): graph piece boundaries in the verify (~21 us each, 5 a step; `AIRUN_GRAPH_LAYERS`); the sampling top-k is launched after the verify's sync, one more host round trip: put `topk_rows` and its copy in the verify graph (`verify_candidates`, `verify_sharded`); memcpy nodes in the drafts' advance graph (~15 us gaps); six stash copies (memcpy nodes) per delta-net layer in the verify (~4 us a layer): one kernel; expert swaps still on the step's path on one GPU (~0.85 ms a launch); MoE: router + expert scale + count in one launch (-80 launches), down kernel ~300 GB/s; the draft head (64k Q8_0 rows, ~0.34 ms a draft, at bandwidth); top-64 sampling (~120 us).

[ ] - commit `1acd405` | `Dspofu` - `Claude` | Qwen4 Flash-Next over two RTX 5060 Ti, what is left beside MTP: prompt batches and conversations side by side
  - The wait for the CPU's experts and the turns the two GPUs took are gone (the pool of experts, see Fixed). Left: integer grouped kernels for the remaining expert types in prompt batches (`mmq_decode` lacks IQ4_NL and Q2_0); KV loans and learned draft words in batched steps (`--parallel`), where 4 slots of 248k tokens also leave fewer experts in VRAM.

## Fixed

[X] - commit `e421a3c` | `Dspofu` - `Claude` | `--draft` with a repeat, presence or frequency penalty (`serve` and the web UI send repeat 1.1): drafts were drawn without it, so the check refused words the text had just used; Flash-Next at 232k tokens of context +3.1 ± 1.3 tok/s over 90 alternated pairs of requests
  - `draft_draw` applies them over the text's last 128 tokens and the step's earlier drafts; the text's distribution is the same (`sampling_against_drawn_drafts_keeps_the_distribution`). Over 1,626 recorded positions a step's first draft is taken 64% of the times instead of 60%. No gain without a penalty. `AIRUN_NO_DRAFT_PENALTY=1`.

[X] - commit `d66e477` | `Dspofu` - `Claude` | `serve` could not be stopped with Ctrl+C while a reply was being written: the first one waits for the reply and every later one was ignored
  - tokio keeps its SIGINT handler after the first signal, so people suspended the server with Ctrl+Z, and a suspended server goes on holding the GPUs' memory. The first Ctrl+C now says what it waits for and a second one ends the process at once (`stop_on_ctrl_c`).

[X] - commit `1acd405` | `Dspofu` - `Claude` | Qwen4 Flash-Next IQ3_S on two RTX 5060 Ti (PCIe 4.0 x8 and 3.0 x1), the same file and quantization: decode ~54 -> ~117 tok/s, with 232k tokens of context too, and that prompt at ~707 -> ~784 tok/s
  - The GPU behind the slow link computes experts of every layer, the output head and the drafts while the first GPU runs the layers (`expert_pool.rs`; it took whole layers and the GPUs took turns); passes of a few tokens send their rows to the CPU and the pool before the experts are known (`moe_few.rs`); experts move between RAM and VRAM beside the steps (`expert_moves.rs`) and fill VRAM left over (`spare_vram.rs`) and unused KV rows, now with QSA too; AVX-VNNI expert kernels that decode ahead; a verify's head, index searches and n-gram products shared with the pool's GPU; delta-net states that take accepted tokens late. Selftest 633/633. Qwen4-35B-A3B NVFP4 on one GPU, `--draft 3`, gained from the same kernels: a step ~14.0 -> ~11 ms, ~157/137/158 -> ~180/181/186 tok/s (chat/story/code).

[X] - commit `1acd405` | `Dspofu` - `Claude` | `serve --parallel 4 -c 248144` with experts in RAM and two GPUs never got the pool of experts, and once it did it loaded the model again and again with ever smaller batches
  - The plan counted the KV caches of slots 1.. as if they took VRAM from the pool (they go to RAM first: `other_slots_kv`), and left out the first GPU's part of the output head (`head_share_bytes`). A load whose buffers do not fit after the plan now keeps 512 MiB more free on the next try, which it says, instead of halving the batch.

[X] - commit `1acd405` | `Dspofu` - `Claude` | With the pool of experts a request right after a load could stand still and fail with "GPU 1 did not hand GPU 0 its share of the experts in time"
  - Ending the capture of a graph for the pool's GPU waits until that GPU is idle when the driver lacks memory for it, and a kernel there was already waiting for the host's n-gram rows. The pool's graphs are captured before that kernel starts now (`Runtime::pool_ready`). When GPUs lose each other the log says what did not come.

[X] - commit `1acd405` | `Dspofu` - `Claude` | A step with drafts did not notice experts the CPU had failed to compute, and a failed pass left the conversation's caches half written
  - Every reader of a pass's results asks for both (`experts_ok`), the message says why the CPU failed, and after a failure the slot is emptied, so the same request sent again starts over. What it uncovered: passes of a few tokens told the CPU the row count of the last prompt instead of their own, and a pass wider than that got zeros for its experts in RAM.

[X] - commit `1acd405` | `Dspofu` - `Claude` | `--draft`: each step decides draft by draft whether one more pays, from how sure the head is and what a draft costs (`draft_pace.rs`, instead of a length tuned every 16 steps); drafts are drawn as the sampler would and accepted so that the text keeps exactly its distribution; they choose among 16k rows of the head and up to 8k learned words, also likely ones that were not taken (`draft_words.rs`)
  - The words made drafts work for texts unlike the ones before: of a Portuguese reply's tokens a third lie past the first 24k rows.

[X] - commit `1acd405` | `Dspofu` - `Claude` | Linux: bringing the n-gram table into RAM after a load could have the process killed by systemd-oomd (the copy pushed out file cache as fast as the drive reads) or stop at ~35% where the table did not fit beside the pinned experts; and with rows still on a SATA SSD some steps took 20 ms more
  - The weights' cached pages are dropped first, and a table that does not fit whole stays in the system's file cache, looked after every 10 s (`PleTable::warm`). The 20 ms were the drive's link waking up: one page read every 50 ms while rows are wanted keeps it awake (`drive_awake.rs`).

[X] - commit `46868a3` | `Dspofu` - `Claude` | qwen4exp at a long context ran out of VRAM on any prompt over one batch (`serve --parallel 4 -c 248144`, Flash-Next on two RTX 5060 Ti: HTTP 500, then short prompts too): the chat-turn snapshot copied every QSA layer's pooled keys (~30 MiB each), which the plan did not count and a rewind does not need
  - 370 -> ~108 MiB of snapshot on the first GPU. Qwen4-35B-A3B, two-turn chats of ~3.9k tokens with the snapshot restored: texts and top-5 logprobs identical to HEAD.

[X] - commit `46868a3` | `Dspofu` - `Claude` | Qwen4 Flash-Next IQ3_S on two RTX 5060 Ti (PCIe 4.0 x8 and 3.0 x1), default context: decode ~48 -> ~54 tok/s, prompts of 2.0k-2.6k tokens ~630 -> ~760, of 3.5k ~480 -> ~760
  - Expert swaps ask for a lead of 4 routings everywhere (16 with CPU experts froze the resident set); a slow-link GPU fills to the planner's budget (one more whole layer, which also leaves the RAM for the n-gram table); prompts from 1.5 batches run layer by layer with two partial expert areas, if the span repays their copies (`span_plan.rs`); the n-gram table's copy into RAM rests while requests run. Qwen4-35B-A3B NVFP4 on one GPU: 2.4k-3k tokens ~1870 -> ~2350 tok/s, 8k and decode level; behind PCIe x1, 3.3k tokens ~405 -> ~760, the rest level. Logits identical under `AIRUN_NO_MOE_CPU_PROMPT=1`.

[X] - commit `8a173fb` | `Dspofu` - `Claude` | `serve --parallel`: a plain batched step put a conversation's MTP head out for the rest of its reply, alone included; the heads now follow plain steps and catch up 8 tokens at a time, and the scheduler measures whether drafts pay instead of always using the table's count
  - Qwen4-35B-A3B NVFP4, `--draft 3`, HEAD vs this, alternated twice: `--parallel 6` with conversations joining and leaving ~181 -> ~200 tok/s; 2 and 4 steady conversations level (first ~400 steps of 2 short chats ~1.5% slower: the comparison). With drafts made to miss (`AIRUN_DRAFT_VOCAB=500`) it drops them. Left: two ~9k-token conversations on the x1 GPU still run ~5% faster without drafts (one run), about the tuner's 4% margin.

[X] - commit `8a173fb` | `Dspofu` - `Claude` | With `serve --parallel` a panic in the scheduler thread ended every later request while `/health` still said ok; it now fails the running requests, empties the slots and goes on, and when the panic came from inside a pass it stops and `/health` answers 503
  - Checked with panics injected in both places. Without `--parallel` a panic still only fails its own request, and `/health` does not follow the runtime.

[X] - commit `8a173fb` | `Dspofu` - `Claude` | The memory plan left out the QSA indexer's scratch that grows with the context on Qwen4 GPUs (block scores, cell masks or lists: ~80 MB a GPU at 248k context and `-b 2048`); the runtime and the plan now size it by the same `Config::qsa_extent`

[X] - commit `f234e1c` | `Dspofu` - `Claude` | `airun perplexity --chunk 8 --batched` on Qwen4-35B-A3B NVFP4 reported a NaN perplexity; no longer seen over 176 chunks of three texts on two GPUs, probably fixed with the NaN on texts starting with `#`

[X] - commit `13f38f2` | `Dspofu` - `Claude` | `serve --parallel` with `--draft` on Qwen4-35B-A3B decoded slower than without drafts: the batched verify and draft heads read the output head once a token, and 8-token passes took the grouped MoE kernels where the per-pair int8 ones are faster
  - One product for all the rows in `verify_rows` and `head_rows_body`; the grouped MoE kernels start at 9 tokens where the per-pair int8 kernels take the types. NVFP4, `--parallel 4 --draft 3`, summed, 4 streams: two GPUs ~180 -> ~306 tok/s (without batched drafts ~264), x8 GPU ~183 -> ~257 (~231), x1 GPU ~123 -> ~152 (~134); one stream and no `--draft` level; a one-draft verify's logits equal the plain batched step's. Left: two ~9k-token streams on one GPU still decode a little faster without drafts (`ROWS_DRAFT_PLE` is fixed; choose by measured cost); Q6_K matvecs of 9-31 tokens inside a graph run the tiled kernel (~31 ms a 12-token step); the KV of slots 1.. goes to RAM whatever the link (`AIRUN_KV_VRAM_SLOTS=1` ~+6% on the x1 GPU).

[X] - commit `970550b` | `Dspofu` - `Claude` | On one GPU behind a slow host link (PCIe x1, ~0.9 GB/s), adaptive expert residency made decode 3-4x slower: prompt passes fed the swap scores, so the first decode rebalances copied ~900 experts across the link on the step's path
  - Prompt passes stay out of the swap scores (still in the routing profile and hit stats); a swap needs a score gap that pays its copy at the measured swap bandwidth against a miss's measured cost (CPU or link), the old margin as a floor. Qwen4-35B-A3B NVFP4 on the x1 GPU: code prompt decode ~27 -> ~89 tok/s, `--draft 3` ~50 -> ~118-139, `serve --parallel 4` ~71 -> ~100; the x8 GPU ~80 -> ~92 (code), chat and two GPUs level. `AIRUN_PROMPT_SCORES=1 AIRUN_NO_SWAP_COST=1` restore the old rule. Left: a last prompt chunk of <=16 tokens counts as decode; the ~10 ms rebalance waits on the running step (`counts.to_vec`), make it an async copy.

[X] - commit `b512ad1` | `Dspofu` - `Claude` | Every rebuild took minutes: `release` runs fat LTO on one codegen unit (a one-line Rust edit ~100 s) and `build.rs` recompiled every `.cu` when any kernel file changed (~75 s, bound by `matmul.cu`)
  - `dev-fast` profile (no LTO, 16 units, incremental): a small Rust edit ~8 s, prefill ~1% and decode ~4% slower than `release`; `build.rs` recompiles only changed units (stamp of the nvcc command beside each object): `ssm.cu` ~3 s, `moe.cu` ~32 s, a `.cuh` still rebuilds all. Left: split `matmul.cu`.

[X] - commit `4374f6d` | `Dspofu` - `Claude` | Qwen4-35B-A3B NVFP4 on one RTX 5060 Ti behind a PCIe x1 link (~0.9 GB/s host-to-device): prompts prefilled at ~97-155 tok/s with the link saturated, because grouped prompt batches (16+ tokens) read every routed RAM expert across it and the CPU expert path took only passes of up to 16 tokens; grouped passes now hand RAM experts to the CPU, chosen per expert on the GPU from the measured link bandwidth (now measured with one GPU too) and the CPU's measured cost per pair and per expert
  - Code prompts, serve, A/B alternated: x1 card ~500/2k/8.7k tokens 97/154/717 -> ~888/981/1028 tok/s; x8 card 991/1324/2185 -> ~1863/1992/2277; two GPUs holding the model whole unchanged; decode unchanged; perplexity within noise. Prompt scratch capped (~32 MiB) and counted by the planner; prefill with CPU experts is not bit-reproducible across runs (`AIRUN_NO_MOE_CPU_PROMPT=1` restores the old path bit for bit). Left: the span path does not weigh the CPU, and `airun bench` prefill skips `layered_take`.

[X] - commit `f234e1c` | `Dspofu` - `Claude` | Qwen4-35B-A3B NVFP4 on one RTX 5060 Ti 16 GB: the experts missing from VRAM crossed PCIe (~4 ms of a ~19 ms `--draft 3` step) because the CPU expert path refused NVFP4 and scaled stacks; they run on the CPU now (NVFP4 in the expert kernels, the gate's per-expert scale posted with each request)
  - Perplexity unchanged (README head, 1060 tokens: 3.58 -> 3.60). Also: a layer whose misses the CPU computes swaps only for a lead of 16 routings, not 4 (the swaps sit on the step's path on one GPU: step ~14.8 -> ~14.0 ms); the pass after the CPU's answer runs on the float kernels and its down launch returns when no slot is left. With the next entry, HEAD vs this, alternated (temp 0.7): `--draft 3` ~114/115/104 -> ~157/137/158 tok/s (chat/story/code), without drafts ~88/93/80 -> ~105/106/102.

[X] - commit `f234e1c` | `Dspofu` - `Claude` | Q6_K matrices that read the same input in decode and verify go in one launch (hc down + inject, delta-net qkv + gate + beta, attention q/k/v, the shared expert's gate + up): ~200 fewer launches a Qwen4 step, bit-identical (selftest); Qwen4-35B-A3B NVFP4 `--draft 3` step ~15.7 -> ~14.1 ms

[X] - commit `f234e1c` | `Dspofu` - `Claude` | Qwen4-35B-A3B NVFP4 gave NaN for every token of a text starting with `#` (`perplexity -f AGENTS.md`): up's per-expert scales (~1e-4) rode only on the routing weights, so the SwiGLU output was ~1e4 times its size and a first-token activation (2e7) overflowed the f16 scale of its quantized blocks; the power of 2 nearest their middle now goes in up's global scale, applied before the SwiGLU (exact)

[X] - commit `f61407f` | `Dspofu` - `Claude` | With `serve --api-key` the web UI had no prompt for the key and its requests failed with 401: it now asks in a dialog when `/props` reports `auth_required` or a call returns 401, keeps the key in the browser and sends it as a Bearer token on every call

[X] - commit `318a380` | `Dspofu` - `Claude` | On Windows the pin cap was 2/5 of the installed RAM, so Qwen4 Flash-Next on 64 GB read 2.3 of its 27.8 GiB of RAM experts from the file (~16 tok/s); it is now 4/5 of the free RAM, past which Windows refused (46 of 54.6 GiB free, `pcie_bench pin_limit`)

[X] - commit `56bd5bf` | `Dspofu` - `Claude` | An expert rebalance held the decode ~15-25 ms every 8 tokens: the swaps are one in-place exchange kernel (both PCIe directions, 4 blocks: ~11 GB/s each way where 16 gave 7.9), an eighth of them run after each step, while the first GPU waits for the second
  - Qwen4 Flash-Next on two RTX 5060 Ti, the user's `serve -c 248144 --kv-type q4_0 --mmproj` command, all fixes of this commit, alternated twice with HEAD (Edge and Roblox open): 34.0 -> 40.5 tok/s.

[X] - commit `56bd5bf` | `Dspofu` - `Claude` | The vision encoder's VRAM was reserved on every GPU though it runs on one; with `--mmproj` the first of two RTX 5060 Ti now holds 120 experts a layer instead of 110 (39.0 -> 40.5 tok/s, alternated)

[X] - commit `56bd5bf` | `Dspofu` - `Claude` | Split decode attention with more than 8 query heads per KV head (Flash-Next: 12) ran all 256 splits at any position (50-90 us a layer at positions 24-324); now only those the position fills (24-32 us)
  - Also: the grouped RMSNorm of a decode step in 1024-thread blocks (5.4 -> 2.6 us); the IQ2_S/IQ3_XXS/IQ3_S CPU expert kernels load their codebooks without AVX2 gathers (4-10% faster).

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
  - Qwen4-35B-A3B on an RTX 5060 8 GB at `-c 262144 --kv-type q8_0`: fails -> ~55 tok/s (37.5 at position 32768), same tokens as all-VRAM.

[X] - commit `47e0391` | `Dspofu` - `Claude` | Sampling: top-k in one blocked pass (~0.55 -> ~0.15 ms a token on a 248k vocabulary); plain sampled decode samples from the GPU's top 64 logits
  - Qwen4-35B-A3B ~64 -> ~66 tok/s; same tokens per seed.

[X] - commit `47e0391` | `Dspofu` - `Claude` | `AIRUN_DENSE_Q6K=1`: dense Q8_0 matrices converted to Q6_K at load; steadier when other apps hold VRAM, same peak, perplexity +0.5%

[X] - commit `47e0391` | `Dspofu` - `Claude` | MoE layers with Q4_K/Q5_K experts never used the CPU expert path; Qwen4-35B-A3B Q4_K_M on an RTX 5060 8 GB: ~35 -> ~66 tok/s

[X] - commit `47e0391` | `Dspofu` - `Claude` | Qwen4-35B-A3B GGUFs load: fused `attn_qkv_gate`, `ssm_beta_alpha` and `hc_*_down_inject` tensors read as their parts; the template's `{% generation %}` tag parses
  - `--draft` on qwen4exp is ignored with a note (its MTP head is not implemented).

## Warn

- commit `1acd405` | `Dspofu` - `Claude` | With `--mmproj` on Flash-Next the first image after a load takes ~30 s, the next ones ~0.7 s
  - The encoder's file is read from the drive on first use, beside the n-gram table that is being copied into RAM. Next: read it at the load, or have the table's copy wait.

- commit `1acd405` | `Dspofu` - `Claude` | A request without `stream: true` whose client hangs up goes on being computed to its end, holding up the next ones
  - Streams stop at the first token they cannot deliver. Next: watch the connection while a whole reply is being generated (`serve.rs`).

- commit `46868a3` | `Dspofu` - `Claude` | Qwen4 Flash-Next IQ3_S at the default context: while the n-gram table is copied into RAM after a load (~85 s), the first prompt, and the first after a pause, takes ~2-4 s where a short one takes ~0.3 s later
  - Qwen4-35B-A3B, table cold, does not show it. Suspect: the copy also goes through the file cache, and with ~25 GiB pinned beside the 26.8 GiB table the free RAM runs out, so every new page waits for one to be reclaimed. The copied range is dropped from the cache behind the reader now (`PleTable::warm`): with `--parallel 4 -c 248144` replies from the first second after a load on pause for at most ~0.9 s. Next: measure the default context again.

- commit `78c2562` | `Dspofu` - `Claude` | With `AIRUN_HC_INJECT_BF16=1 AIRUN_BF16_EXACT=1` Qwen4-35B-A3B NVFP4's MTP drafts are accepted less often (~38% -> ~30% of drafted tokens at `--draft 3`, temperature 0.7, same binary and seeds), while plain decode stays level and token-by-token perplexity holds (5.45 against 5.48)
  - Both are off by default until explained. Suspects: the fused hc mix (`rmsnorm_grouped_fused`) or the BF16 router at the verify's 4 tokens, or the MTP layer's IQ4_XS inject turned BF16 (the perplexity check feeds one token at a time and never runs the head). Next: each flag alone against both off, several seeds, alternated.

- commit `76bf586` | `Dspofu` - `Claude` | Qwen4 Flash-Next IQ3_S with experts streamed from disk decodes at ~3-12 tok/s, bound by the drive: ~35 experts (~70 MB) missing from VRAM per token, read at 400-800 MB/s
  - Predicting the next layers' experts and reading them ahead was slower (AGENTS.md §12). More RAM, a faster NVMe or a smaller quant is what helps.

- commit `-` | `Dspofu` - `Claude` | 27B chat replies on two 5060 Ti decode at 59-65 tok/s (`--draft 4`/`6`); the layer split keeps each GPU idle while the other runs
  - Step 49 ms where the weights allow ~33: verify matvecs at 80-86% of DRAM bandwidth, the 4 drafts ~4.5 ms serial on the head GPU. Code replies reach 71-80.

- commit `-` | `Dspofu` - `Claude` | A slot with 2 of 16 KV caches in RAM decoded at 20 tok/s at 128k, slower than one with 8 (37.8); not explained
  - 27B q4_0 `--draft 4`: ~280 ms a verify pass, where copying 2 x 151 MB should cost ~15 ms. The current plan avoids it for slot 0.
  - Two 5060 Ti (second on PCIe x1), `serve -c 248144 --draft 6`, 16k chats: `--parallel 4` (26 of 64 slot caches in RAM) 10-14 tok/s off slot 0, `--parallel 2` (all in VRAM) 54-67. Measured before `a278cc5` (slots swap conversations); not rerun since.

- commit `-` | `Dspofu` - `Claude` | At long context `fill_fastest_first` leaves the prefill pipeline unbalanced
  - 27B q4_0, `-c 131328`: 55 of 64 layers on the faster card, 128k prefill 1790 t/s; `--tensor-split 40,24` gives 2434 (its decode cost not measured).

- commit `772e19c` | `Dspofu` - `Claude` | MoE kernels cannot apply per-expert NVFP4 scales nor read gate/up of different types; such files are refused at load (`--expert-cache` included)
  - Qwen3.6-35B-A3B-NVFP4-MTP-HQ needs both: layers 32-39 have gate NVFP4 and up Q4_K.

- commit `-` | `Dspofu` - `Claude` | 35B-A3B Q4_K_M decode measured 63.6 tok/s (natural text, q8_0 KV) where 73-75 was recorded; not bisected
  - Different prompt from the earlier measurement; rerun the same way before calling it a regression.

- commit `631bba0` | `Dspofu` - `-` | Stream-K MMQ under 32 tokens brought a 5070 Ti down (TDR); cause not found
  - Stream-K now starts at 32 tokens. If a card is lost again, try `AIRUN_NO_MMQ_STREAMK=1` first.

- commit `-` | `Dspofu` - `Claude` | A 5070 Ti dropped off the PCI bus under sustained load (three times, 9.6k-87k context, no driver event); it stayed absent until a reboot, which points to the card or its power, not to software

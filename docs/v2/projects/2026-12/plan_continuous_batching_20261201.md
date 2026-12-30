# Continuous batching: plan and status

This file describes the commit that changed it last. Whoever lands a step
updates it in the same change.

- What the system must do: [design](design_continuous_batching_20261201.md).
- Why: [decision log](decisions_continuous_batching_20261201.md).
- This file: which cases run on the new system, what is left, in what order,
  and what gets deleted.

Nothing here is a qualification. A case is done when it meets design §15.
Unless a line says otherwise, a result comes from one host: a Linux arm64
container on a Mac, with ten CPUs, four threads per process and no GPU.

## 1. Where the PR stands

The new system is the serving session (`ServingSession`) with the page pool
(`PooledServingSlotOwner`). "Old" is `SingleRequestSession`, which drives the
scalar runner calls with a KV cache of the whole context: one request at a time,
and a server that is asked for more is refused at startup. The HTTP layer drives
both through one interface (`IServingSession`).

| # | Case | Path today |
|---|---|---|
| 1, 2 | `serve` on one CPU participant: every model. Every KV codec, MTP on or off, prefix cache on or off, image prompts | **New** |
| 3 | `serve` on CUDA or ROCm | One CUDA GPU with the whole model, Qwen3.5-MoE and **Qwen4-35B-A3B (`qwen4exp`)** with and without MTP (`fp16` and `q8_1` KV, RAM/disk lower tiers, off-GPU mmap n-gram lookup for Qwen4): **New**, without images. Otherwise old. Dense Qwen2, Qwen3 and Qwen3.5 have the code for the pool, but start on neither path while the kernel limit per layer stands: decode has 462 kernels for Qwen2.5-0.5B (224 allowed) and 558 for Qwen3.5-4B (288 allowed) |
| 4 | `serve` with more than one participant in a rank (TP, PP), or with an ExpertOverlay plan | DeepSeek-V4 Q8 on two CUDA cards that hold all experts: **New**, with RAM and disk below, and with DSpark (dense matrices BF16 or Q8_0) or **LearnedNextN** (`21976ec1e`: `v4flash-nextn-q8kxl-bf16`, `-c 8192 --parallel 4 --mtp --mtp-depth-policy fixed --mtp-draft-tokens 2`, 92 MiB graphs vs 128 MiB planned, 0 errors/warnings/new Xids, **5/5 byte-identical** vs `--no-mtp`, `single` 0.416 → 0.295 s [1.41×], `prefix_reuse` 0.340 → 0.219 s [1.55×], 3 concurrent 0.777 → 0.887 s). With load-dependent dynamic block-drafter cap (`cd4bfc5c8`, `v2_unit_serving_step_rules` 34/34), **BF16 DSpark `--mtp-depth-policy dynamic`** (`-c 1048576 --parallel 8`) delivers `n=1` **240.3 total / 265.2 per req**, `n=4` **282.2 / 80.0** (+22.7% vs fixed `k=5`, matching vLLM ~283 total), `n=8` **422.3 / 60.3** (**+79.4%** vs fixed `k=5` [235.4], **+39.9%** vs fixed `k=2` [301.9], within 5% of `--no-mtp` [444.4], acceptance **70–80%** vs 36–46%, 0 errors/new Xids). Both DSpark drafters split their MXFP4 routed experts across the two cards and serve **8 concurrent requests** on a shared ~1M KV pool with prefix cache enabled: BF16 gives 8,268 pages × 128 = 1,058,304 tokens (3,936 MiB/card, 102 MiB graphs at `drafts=5` vs 128 MiB planned, 0 warnings; 8 × ~16.9K concurrent prompts = 135,208 prompt + 512 gen tokens in 42.6 s, 16,901-token repeat hits 16,901/16,901 cached in 0.346 s, SSD restart restores 4,293/4,293 in 0.357 s, `n=1` decode `k=2` hits **276.2 tok/s** per req / **247.0** total vs 186.0 / 173.2 `--no-mtp`; with `kMaxRows=8` and waved residual/heads in `376bd3843`, `n=8` `--no-mtp` hits **444.4 tok/s** total / **63.1** per req (up from 410.3 / 57.6 at `kMaxRows=6`, +8.3%) vs 301.9 `k=2` and 235.4 `k=5`; in-kernel Gate/Up pair-dedup was measured and reverted: -11.2% at `n=8` even with parallel pointer snapshot); Q8_0 gives 8,622 pages × 128 = 1,103,616 tokens (4,104 MiB/card; `k=2` decodes 167.9 / 189.0 / 188.5 tok/s at `n=1/4/8`; with `--moe-overlay-prefill-segment-rows 4096`, auto-fits `resident_rows=2048` on 1,052,160 tokens and reaches **13,219 tok/s** cold 17K / **13,202** 69K / **12,369** 4×17K / **9,788.5** 224K with `/health` 46/46 OK max 0.9 ms; `--no-mtp` at `4096` reaches **16,189 tok/s** cold 17K / **16,049** 69K / **15,587** 4×17K / **12,131.7** 224K with `/health` 38/38 OK max 0.9 ms). Full-vocab logit panel (`v2_serving_logit_panel`, `--parallel 8`, 7 cases, 129,280-entry FP32 logits): **534/534 rows bitwise identical** to the old path (`KL 0.00e+00`, `max diff 0.000`). With `--mmproj --vision-tower-device cpu` (`d7df2240e`, 891 MiB host FP32 tower + 435 MiB host workspace), Q8_0 serves 8 concurrent at `-c 1048576` (**9,254 pages × 128 = 1,184,512 tokens** on `kMaxRows=8`, 106 MiB graphs vs 128 MiB planned, 0 warnings, `red != blue`); default GPU `VisionDeviceTower` takes 1.29 GB on `CUDA:0` only (`-c 524288` fits 808,192 tokens). Server API parity (`72eefac3b`): `--served-model-name` aliases & `--api-key` Bearer auth (`v2_test_server_mode` 40/40, live HTTP smoke 401/401/200/200). 61/61 serving/pool unit tests pass on `376bd3843`, plus `v2_unit_serving_draft_scheduler` 6/6 (`687629466`), `v2_unit_hosted_serving_ticket_poller` 4/4 (`8a2542ddf`), and `v2_unit_serving_step_rules` 34/34 (`cd4bfc5c8`). Otherwise old. A GPU server with a DSpark drafter refuses to start where the pool does not serve it |
| 5 | `serve` with more than one MPI rank | CPU ranks: **New** for attention and hybrid models. Tensor parallelism with MTP and the disk tier, pipeline stages without them. Routed experts, models with their own state, several stages on one rank, a stage without attention layers: old. Image prompts: refused, also on the old path |
| 6 | `oneshot`, single-shot and interactive chat | One CPU participant, the GPU of case 3, and the ranks of case 5: **New**. Elsewhere `SingleRequestSession` |
| 7 | `benchmark` | One CPU participant, the GPU of case 3, and the ranks of case 5: **New** (`BenchmarkSession`). Elsewhere the scalar runner calls and the fixed-group batch calls, with ring KV |

Target for every row: the new system, and the other paths deleted (design
§1.1, §1.2).

### What case 1 does

- One HTTP route for JSON and SSE. `--parallel N` requests run together and
  32 more wait; the next one gets 503.
- Prompts are reused from running and from finished requests, in RAM and on
  disk, across restarts, and between servers with the same model and KV
  layout. An exact repeat computes no prompt token. Hybrid models restore
  pages and recurrent state from one saved boundary. With MTP both histories
  and the waiting hidden state come back together.
- A full pool moves cached prompts to disk first, and then the pages of the
  youngest running request. Nothing is moved while there is room, and never
  more than is missing.
- `/stats` and every response report reuse, tiers, suspensions and MTP.

### What has been run

| Evidence | Result |
|---|---|
| Complete Unit suite and complete device-free `ProductionTestPreflight` | Pass (1,192 and 2,626 tests) at `0c742cb23`, on ARM64 |
| The same on x86 (Ryzen AI Max+ PRO 495, AVX-512 with VNNI, one NUMA node, build without CUDA) at `743c8ac35` | 1,097 of 1,101 and 2,373 of 2,378. Three causes are in tests and code that equal master. The fourth was a test of this PR that expected the last bits of an ARM machine; it passes since `05f6d8030` |
| Models on x86 at `743c8ac35` | Qwen2.5-0.5B Q4_0: all 37 tests. Generated models: 21 of 22; the other test did not wait for the disk and passes in 10 of 10 runs since `042134a88`. Server E2E: Qwen3-8B 42 of 44 and Qwen3-0.6B 36 of 44, the latter as on ARM64. What fails is the chat template of Qwen3 after a tool call, a defect of master, and sums that the small model gets wrong |
| Real models: tokens and logit digests of every request equal its run alone, grouped, from cached prefixes in RAM and on disk, and after a suspension | Qwen2.5-0.5B Q4_0 and Q4_K_M, Qwen3.5-4B Q8_0, Qwen3.5-35B-A3B UD-IQ2_XXS (no suspension). Again at `62ee3d0d4` |
| `fp16`, `q8_1`, `tq4` and `tq`: logits of the pool equal those of the same codec in a ring cache, and a full pool changes nothing | Qwen2.5-0.5B Q4_0; Qwen3.5-4B Q8_0 for `fp16` and `q8_1`. Hybrid models refuse `tq4` and `tq` |
| FP32 weights: logits of a request do not depend on the requests decoded beside it | Qwen2.5-0.5B, widened from FP16 |
| With MTP, against MTP off as well | Qwen3.5-0.8B Q8_0 (`fp32`, `q16_1`, `q8_1`); Qwen3.6-35B-A3B UD-IQ2_XXS (`q16_1`). Both also from disk and after a suspension |
| Models with their own state, images, `benchmark`: small generated models with the real graph and kernels | Qwen4exp, DeepSeek-V4, NemoChonk: 22 tests |
| Server killed and started again with the same store | Prompts come back from disk with equal answers: Qwen2.5-0.5B, and Qwen3.5-0.8B with MTP |
| Eight clients on a pool that is too small, with and without the disk tier (Qwen2.5-0.5B) | Two suspensions, equal answers |
| Server E2E suite, `--parallel 4` | Hybrid (Qwen3.5-4B) and dense (Qwen2.5-3B, one line of its chat template corrected): all 44 checks. With MTP (Qwen3.5-0.8B): 43 of 44; the model answers one of four tool requests in text, also without MTP |
| Two and three CPU ranks on one node, small generated models (Qwen3, Qwen3.5 with MTP): requests together, with shared prefixes, in a pool of little more than one context, with and without the disk tier, after a restart | Tokens equal those of the same ranks over a ring cache, one request at a time and without MTP |
| Server E2E suite over two CPU ranks, `--parallel 4` | Qwen3.5-4B: all 44 checks. Qwen3.5-0.8B with MTP: 43 of 44, the same one as on one rank |
| Ranks whose disks have different speeds, lose transfers on one rank only, or find different files at the start | All ranks decide alike and every answer is right (three ranks, random conversations) |
| Throughput with 1 to 16 clients at `209ba82e1`, against the pool as it was at `e2c1079ed` (llama-benchy, Qwen2.5-0.5B) | 0.98 to 1.02 times the output rate, lower median time to first token at every level |
| The same at `3d309b416` (grouped rows computed as if alone), against the commit before it | 1.00 to 1.01 times the output rate with one client, 1.09 to 1.23 times with 2 to 16 |
| MTP with grouped drafts and verifiers, against one forward per request (Qwen3.5-0.8B) | 1.00, 1.10, 1.17 and 1.26 times the output rate with 1, 2, 4 and 8 clients; equal answers |
| ROCm-only unit suite on `gfx1151` (`HAVE_ROCM=ON HAVE_CUDA=OFF`, `a71129408` → `2df3aa507` → `14648bdfe`, 2026-12-28) | `llaminar2` builds with 0 failed steps and 0 memory spills. After the fixes, `V2_Unit_` is 1,124 of 1,130: `2df3aa507` clears the three failures of `376bd3843`/`a71129408` (`PersistentBanksKeepTheirAlignment`, `LocalGeometryAndPublicationBankContract`, `ServingSessionOnTwoCardsHasOneSize`) and the `PooledPrefixStore` wakeup race; `14648bdfe` omits the 47 pooled-immutable replays on ROCm-only (they drive CUDA; ROCm coverage is a follow-up). Remaining: `QwenSparseAttentionStage` CUDA case (guarded since), the release-selection inventory (corrected since), `MoEOverlayCapacityResolver` (fails identically on `master` with ROCm; test hardcodes `DeviceType::CUDA` under `#if defined(HAVE_CUDA) || defined(HAVE_ROCM)`), the two RCCL proof files (RCCL patch), and `MPIOwnedSharedBacking` (fails on this Arch container only, passes on the x86 EL8 pod). *Note: `hp-laptop` is now out of commission for Llaminar; no further updates are expected from that host.* |
| x86 CPU-only pod validation (`ab82dc7fb` → `1ed300a86`, 2026-12-28, `HAVE_CUDA=ON` build without GPUs, `LLAMINAR_FORCE_CPU_ONLY_STARTUP=1 LLAMINAR_MPI_PROCESS_IDENTITY=proc-directory`) | PR #67 CPU `Unit` suite: **171/171**; CPU serving lifecycle/metadata: **11/11**; `ChatCompletion\|ToolCall\|Reasoning`: **8/8**; `Test__ServerMode.OpenAI*`: **3/3**; `V2_Unit_Static_*`: **7/7** (re-verified at `1ed300a86`); `DeviceFree` `ContinuousBatching\|Serving\|Prefix`: **120/120** (`V2_Integration_PooledOwnStateContinuousBatchingE2E`: **Timeout 601 s → Passed 209.58 s** after `9dc25a8b7`; `NemoChonk`: 76.6 s / 71.4 s sys → 9.3 s / 8.6 s sys); `PhysicalPagePool`, `PagedKVInstance`, `MoEOverlayCapacityResolver`, `MPIOwnedSharedBacking.GuardianRetiresAfterChildEnumeratesInheritedDirectoryLoans`: **all passed**. `llaminar2_core` + `llaminar2` build cleanly at `1ed300a86` (215/215, `BUILD_EXIT=0`). Environment-only: `ServingOverRanks_{2,3}` (pod cgroup `Mems_allowed_list: 0`), `MPIOwnedSharedBackingRetirement` (Python lacks `os.pidfd_open`) |

Not run for case 1, and needed to close it (design §15): native NUMA and more
than one socket, AVX2 without AVX-512, frozen-history KLD panels, and Release
measurements on a dedicated host. Ten checks of the preflight label need NUMA hardware or
processes that this container cannot provide.

### Known gaps of case 1

- On this host MTP pays with one client at most. Each verified row costs nearly
  as much in a group as a decoded one, and rejected rows are lost. Tokens/s
  with 1, 2, 4 and 8 clients: Qwen3.6-35B-A3B 5.5, 5.8, 6.3 and 6.7, without
  MTP 5.1, 6.4, 7.6 and 8.2; Qwen3.5-0.8B 28.7, 31.5, 34.1 and 36.9, without MTP
  35.4, 47.9, 54.7 and 59.2. `--no-mtp` turns it off. The load never changes
  the draft depth of a request (design §8.2).
- Qwen4exp, NemoChonk and DeepSeek-V4 share a verifier only between requests with equal numbers of drafts (decision 92).
- The pool chooses draft depths with the general CPU costs, also where `master` has measured ones for the model width: a
  single request passes the width to the policy, the pool does not. With Qwen3.6-35B-A3B a printed choice showed entries 8
  and 9 instead of 14 and 15. The GPU pool passes neither backend nor model class, so by reading it plans with CPU costs too.
  This changes depths and speed, not tokens. The correction follows.
- The predictor of Qwen4exp drafts for one request at a time. Its verifiers
  are grouped.
- The graph of a serving forward is rebuilt at every step. This takes 0.8 ms,
  3 % of a step of Qwen3.5-0.8B with one client and 1 % with eight.
- Encoding an image on the host stops the other requests while it runs.
- With FP32 weights the last bits of the logits depend on where a prompt is
  split, because BLAS chooses its blocks by the number of rows. A reused prefix
  can therefore give other bytes than a cold prompt. All sampled tokens were
  equal (Qwen2.5-0.5B, widened from FP16). Quantized weights give the same
  bytes at every split.

## 2. Steps

### What is left, in this order

The PR is ready when no request of any front end runs on the old path and §3 is empty (decision 94).

1. Code that this PR added and nothing uses (§3) is deleted.
2. DeepSeek-V4 on the GPU pool. The operator chose it as the next architecture. Only its Q8 model counts, and that needs two
   H100, so the window over several CUDA cards of one rank comes with it (decisions 79 and 80), which is the first part of case 4.
   The GPU-only expert form is delivered and measured (§1 case 4). Verified on 2× H100 NVL at `42af5a548`→`fdf301237` (merged `origin/master` `c238f2ca3` AMX #137, `LLAMINAR_CPU_ISA=AMX`): `5ad9664bd` retires host source weights after CUDA drafter upload — **BF16 DSpark** (993 MiB/card retired): **`RssAnon` 17.85 → 8.48 GiB (-9.37 GiB, -52.5%)**, **`VmRSS` 37.5 → 21.69 GiB (-15.81 GiB, -42.2%)**; **Q8_0 split + CPU vision tower** (141 MiB/card retired): **`RssAnon` 17.10 → 9.45 GiB (-7.65 GiB, -44.7%)**, **`VmRSS` 36.0 → 28.27 GiB (-7.73 GiB, -21.5%)**, 9,254 × 128 = 1,184,512 tok (106 MiB graphs vs 128 MiB planned). `9dc25a8b7` leaves CPU `PhysicalPagePool::backing_` uninitialized until written (`V2_Integration_PooledOwnStateContinuousBatchingE2E`: Timeout 601 s → Passed 209.58 s, `NemoChonk`: 76.6 s / 71.4 s sys → 9.3 s / 8.6 s sys). `7fdd7655a`–`990dd48a8` round-robin `CUDAServingWindowGroup::Impl::wait()` + `Limits::poll` (abort drain) verified live (BF16: 8,242 × 128 = 1,054,976 tok, 90 MiB graphs, single 64 tok in 0.350 s, 3 concurrent in 0.936 s, SSD persist 4/4, `tier=device` 128/148, `tier=ram` 148/148 in 292.9 ms, 0 errors, 0 new Xids). Full-vocab logit panel (`v2_serving_logit_panel`, `--parallel 8`) re-verified at `fdf301237`: **534/534 rows bitwise identical** (`KL 0.00e+00`, `max diff 0.000`, `top-1 534/534`). `vision-exp-mxfp4-ggml-org` refuses cleanly at `ServerMode.cpp:936` (`Q8_0` dense/HC encodings vs decode dataflow). `1ed300a86`/`c022c0f0d` add `MoEOverlayDispatchTicketStorage::pollCapturedPublication()` (43/43 unit tests); `0fe19c50a`/`bd3ea71e1` add `postAttentionHostedRowsFlowKernel` (0 B spills on `sm_90`) with canonical route fold and entry selection. Still open in case 4: wiring Step 3's hosted serving gates at
   expert tiers include CPU shards (`moe_hosted_dispatch_cuda` exists for the one-request path; the serving gates at
   `MoEOverlayLocalCapacityPlanner.cpp:1244` and `ResolvedRankOrchestration.cpp:901` restrict the session to CUDA-only
   domains, and the row flow hands live rows to CPU experts via `publishHostedTicket` / `materializeHostedTicket` / `retireHostedTicket`, which is not yet built in `CUDADeepSeekV4PostAttentionRowsFlow.cuh`; needs GPU work). Single-GPU DeepSeek-V4 (`paged_gpu_kv` in `ModelCapabilities.h`) is a known unverified item: multi-GPU is required on 80 GB H100s, not by model architecture.
3. The other models of one CUDA GPU: **Qwen4-35B-A3B** (delivered and measured on L4 `sm_89`, see step 5), NemoChonk, and image prompts. Then the old path has no caller there. After
   that the rest of case 4: other models over several GPUs, several participants in one rank, and ExpertOverlay plans.
4. The rest of case 5: routed experts and models with their own state over CPU ranks, the disk tier and MTP with stages.
5. ROCm (case 3).
6. `oneshot`, chat and `benchmark` move with each of these. When the last case has moved: `SingleRequestSession`, the ring caches,
   the prefix storage that owns copies, the scalar and the fixed-group request calls, and the choice between old and new are deleted.
7. Qualification (step 9).

The faults of `master` in the table of step 5 are corrected beside this, each with a test. Dense Qwen models on a GPU stay out
(decision 76); they start on neither path.

Rules for every step:

- It replaces and deletes in one change (design §16). Its row in §3 goes away
  with it.
- README, help text and tests change in the same commits as the code.
- Its tests drive the production path. Each defect it fixes gets a focused
  regression.
- New code and help text do not cite design section numbers.

| Step | Delivers | State |
|---|---|---|
| 0 | These documents | Done |
| 1 | The decided flag surface on case 1 | Done, except two defaults: `--prefix-cache-storage device` waits for step 8, the VRAM budget for step 5 |
| 2 | The pool correct on a real model, case 1 complete | Done but for the runs and gaps named in §1 |
| 3 | Every CPU codec on the pool | Done, except the measurements on x86 named below |
| 4 | Hybrid, MTP and MoE state on the new system (CPU); case 2 | Done |
| 5 | The pool on CUDA and ROCm | **In work.** One CUDA GPU serves several requests from the pool, with RAM and disk below it. Next: MTP and the remaining models. ROCm has the page layout and its proof |
| 6 | More than one participant, rank and host | Done for tensor parallelism and pipeline stages on CPU ranks; the rest is open |
| 7 | `oneshot`, chat and `benchmark` on the session; response custody | Done where `serve` has a pool; the rest with steps 5 and 6 |
| 8 | Cutover: §3 emptied, defaults switched | Not started |
| 9 | Qualification and economy | Not started |

Order: step 5 is next, on CUDA and ROCm. The open parts of step 6 and the gaps
of case 1 follow, then step 8.

### Step 3: every CPU codec on the pool

Done: every codec a user can select on CPU runs on the pool, with the bytes of
the same codec in a ring cache. At one thread and 2,048 rows on ARM64,
attention over pages costs at most 1.14 times as much as over the ring for
`q16_1`, 1.08 times for `fp32`, and 1.01 times for the others.

Done: the CPU attention and codec kernels fix their own arithmetic order (design
§6.3, decision 38). Every fused operation is written in the source, so bytes do not
depend on inlining or on unrelated edits, and not on workers, chunks or batch.
`V2_Integration_CPUAttentionArithmeticOrder` compiles the kernels with and without
contraction by the compiler and requires the same code. The key of the prefix cache
goes to version 20, so state from before is not restored.

On ARM64 nothing changes in the results: for `fp32`, `fp16`, `q16_1`, `q8_1`, `tq4` and
`tq` with two small models, 784 complete rows of logits have the same bytes as before.
Time of attention in prefill there, new against old, geometric mean over the model
widths of the benchmark, median of 8 rounds in turn, 4 threads, `fp32` KV:

| Rows | 32 | 128 | 256 | 512 |
|---|---|---|---|---|
| New / old | 1.03 | 1.01 | 1.01 | 0.99 |

Two halves of the old measurements differ by up to 0.01 in these means. With `q16_1` the
mean is 1.00. The 3 % at 32 rows are 3 to 7 µs for each call.

On x86 with AVX-512 the test passes too: 1,677 and 351 functions of the two files have the same code. Before
the change 307 and 5 of them left the rounding to the compiler. The results change only where a head width
leaves a remainder after the full vectors. The text of `6966e2e4a` says more than that and is wrong there.
Reported by cb@pcai, `018221feb` against `6966e2e4a`, Release:

- Logits of 784 rows have the same bytes, so KLD is unchanged: Qwen2.5-0.5B and Qwen3-0.6B with all six KV codecs,
  with AVX-512 and with AVX2. The head widths of these models are 64 and 128, so this comparison cannot show the change.
- Attention alone, random `fp32` keys and values, 96 rows: widths 64, 128 and 256 keep their bytes. Widths 67, 68
  and 100 change with both instruction sets, 40 and 72 with AVX-512 only. Old and new are 1.5e-8 to 1.0e-7 apart
  (relative RMS), and the error against FP64 is between 3.4e-7 and 7.3e-7 for both.

Time of attention in prefill for the same two commits, Release, 32 threads on one socket, median of 10 rounds in turn, new
against old, with the 95 % interval:

| Codec | AVX-512 | AVX2 |
|---|---|---|
| `fp32` | 0.90 (0.76 to 0.98) | 1.04 (0.99 to 1.11) |
| `q16_1` | 1.04 (0.89 to 1.12) | 1.07 (0.99 to 1.11) |
| `fp16` | 1.03 (0.95 to 1.06) | 1.00 (0.97 to 1.03) |
| `q8_1` | 1.06 (0.98 to 1.09) | 1.03 (0.99 to 1.09) |
| `tq4` | 1.00 (0.98 to 1.00) | 1.00 (1.00 to 1.01) |
| `tq8` | 0.98 (0.91 to 1.02) | 1.02 (0.95 to 1.08) |

No slowdown is shown. One of 5 to 10 % is not excluded for several codecs; `tq4` is unchanged within 2 %. The old program was
not measured against itself, so the size of the noise is not known.

Open on x86: such widths with the other codecs, and a second measurement of time with that control.

### Step 4: models that own their attention state

Design §6.6 has the rules. Done: Qwen4exp, DeepSeek-V4 and NemoChonk (with its
MTP) serve from the pool, also with image prompts and with the MTP of Qwen4exp,
with prefix reuse, the disk tier and suspension.

The published files of these models do not fit the test host. Their tests build
small models with the real graph, layout and kernels. For Qwen4exp the widths
are the published ones, with 8 layers and 16 experts; a separate test program
accepts them. Real models, KLD panels and throughput are open for all three.

NemoChonk runs on CPU with floating point weights only:
its CPU kernels have no path to prepared quantized weights, with or without the
pool.

### Step 5: the pool on CUDA and ROCm

- **5.0** The feasibility proof of design §10.4 before the layout is final.
  The rules of a step (grants, held requests, registered readers, storage
  completions, live work) are written once and run on host and device. On the
  host they hold under random traffic (`V2_Unit_PagedKVFeasibilityRules`). The
  captured CUDA step equals the host state byte for byte
  (`V2_Integration_CUDAPagedKVFeasibility`): 11 of 11 runs on an RTX 3090
  (`sm_86`, WSL2) at `9a6b9af28`.
  A HIP graph cannot change its launches. There the device plans the step and
  names the retained graph to submit in a ticket (§10.2), and lets that graph work
  once (`V2_Integration_ROCmPagedKVFeasibility`). Both use the same rules and
  kernel bodies. The HIP proof passes on a `gfx1151` at `9a6b9af28`, 11 of 11 runs
  with 1,600 steps each: state equal to the host byte for byte, equal attention
  bytes for every order of frames, wrong and repeated graphs without effect. The
  small pool retains one graph for each of 328 combinations of two grid sizes, and
  a selector. Each takes 2 MiB of GPU memory there, 658 MiB together, and the
  traffic used 75 of them. Serving therefore needs grids that follow from few live
  numbers; a catalogue of all products is too large.
- **Layout.** Final, by design §10.2 (decisions 51 to 55). To be measured with the
  kernels: 63, 64, 255 and 256 units with the grids that HIP would use; prefill
  chunks of 17, 64 and 512 rows at a long context against the old path; the bank
  of stored summaries together with the crossover. HIP kernels for GEMM and FFN
  have to loop over rows; which of them do so already is not checked yet.
- **5.1** Device-owned pool, tables and grants; paged append and attention for
  every codec; captured serving with output windows; the clarifying sentence
  on the host boundary in `AGENTS.md` and the architecture instruction, and a
  source check for the closed list of exchanges (design §10.1). Retained
  attention kernels that append KV also advance the row count of their
  request on the device. There is no ring head on the pool.
- **5.2** Tiers under a GPU: GPU memory → RAM → disk through
  `TransferEngine`, and suspension.
- **5.3** Hybrid, MTP and MoE on GPU.
- **5.4** Unified memory (design §4.5): observe the physical memory domain and
  omit the RAM tier there.

**What starts on one CUDA GPU.** Every recorded graph may hold at most 1,024
kernels, and a model that is not declared as fragmented at most 32 plus 8 per
layer. At `48e95cfdd` no published model that fits one RTX 3090 passed that on the
old path; the same is expected on master, not run. For a prefill chunk of 512 rows:

| Model | Kernels | Limit |
|---|---|---|
| Qwen3.5-35B-A3B UD-IQ2_XXS | 1,407 | 1,024 |
| Qwen3.5-4B Q8_0 | 679 | 288 |
| Qwen2.5-0.5B Q4_0 | 487 | 224 |

The limit stays. The small kernels of the MoE and recurrent layers are fused
instead (decision 56), which the pool needs as well. Dense models are out
of scope on GPUs (decision 76).

Qwen3.5-35B-A3B starts with the default settings since then. Counted at startup:
1,018 kernels for a chunk of 64 rows, 978 for 128, 878 for 256 to 512, and 996 for a
decoded token. Two steps led there: bookkeeping of MoE and recurrent layers moved into
neighbouring kernels, and norms and gates write the INT8 rows that the next projection
reads (decision 60). The 64-row graph has 6 kernels to spare and decode 28. That is too
few for the controller and the append of the pool, so more fusions come first.

Qwen3.6-35B-A3B UD-IQ2_XXS (a file with an MTP layer) starts only on the pool, as of
decision 75: 1,019 kernels for 4 requests, where one kernel now prepares the queries and
keys of an attention layer and four did before. The old path has 1,038 without MTP and 1,055
with it, and 1,026 in both cases with buckets chosen by hand, and starts with none of them. So
this model does not run on this GPU on the old path, and a CPU run is its reference with MTP. Without MTP,
the pool gives 16 requests in groups of 4 the tokens of their runs alone, also from reused
prefixes. After the merge of `master` at `c5bea61ad`, new prompts run at 172, 233, 350 and 423 tokens/s
for 1, 2, 4 and 8 clients (means of four rounds; one round before the merge gave 174, 242 and 333 for 1, 2 and 4).

With MTP the same model gives the answers that it gives without it, 8 requests at once against each one alone and also
from reused prefixes. Tokens/s for new prompts, `--parallel 8`, three rounds in turn with one program
(RTX 3090, UD-IQ2_XXS, Integration build, 128 tokens per answer, greedy; no Release build was measured):

| Clients | Without MTP | With MTP | Difference |
|---|---|---|---|
| 1 | 172, 172, 173 | 260, 266, 270 | +54 % |
| 2 | 239, 242, 255 | 276, 279, 281 | +13 % |
| 4 | 342, 344, 360 | 317, 323, 323 | -8 % |
| 8 | 425, 425, 429 | 342, 344, 354 | -19 % |

About 75 % of the drafts are accepted. From 4 clients on MTP costs more than it gives, and it is on by default for this
file; `--no-mtp` turns it off. The load does not change the drafts of a request (design §8.2).

The same on one H100 (`sm_90`) at `40e521699`, UD-IQ3_S, otherwise the same setting, medians of three rounds in turn:

| Clients | Without MTP | With MTP | Difference |
|---|---|---|---|
| 1 | 170.6 | 274.9 | +61 % |
| 2 | 228.1 | 280.1 | +23 % |
| 4 | 345.2 | 322.5 | -7 % |
| 8 | 487.3 | 374.8 | -23 % |

Fixed depths there with 8 clients, in one session with both of the others, medians of three rounds. The time of a round is the
wall time times 8, divided by the verifier runs:

| Drafts | Tokens/s | Against none | Time of a round | Tokens per round | Drafts accepted |
|---|---|---|---|---|---|
| none | 486.3 | | 16.4 ms | 1.00 | |
| 1 | 431.4 | -11 % | 36.1 ms | 1.88 | 88 % |
| 2 | 405.5 | -17 % | 51.0 ms | 2.53 | 79 % |
| 3 | 388.7 | -20 % | 63.9 ms | 3.03 | 72 % |
| by policy | 377.2 | -22 % | 64.1 ms | 2.93 | 72 % |

With 8 clients every depth costs more than it gives. The cost of the verified rows is not the main reason: a step without MTP
takes about 4.3 ms and 1.5 ms more for each row there, and that alone predicts a loss of about 3 %. The rest is roughly 5 ms
for each round and 3 ms for each draft position, a rough split of a line through two points. Its cause is not known yet.
Both tables were measured with the wrong costs in the policy (see the known gaps of case 1); the fixed depths do not use
them. The policy drafts at least one token, and the GPU pool cannot run with a smallest depth of 0: such a server is refused
at startup with that reason.

With `--parallel 8` this server did not start at first: the memory plan had one bank of recurrent state for each verified
row, as the old path keeps them, and added the workspaces of graphs that run one after another. The pool has neither.

Qwen4-35B-A3B came with that merge (decision 81). It starts on this GPU on the old path, with its MTP on
by default. Baseline of UD-IQ3_S there, with `--context-length 8192 --ngram-storage mmap`, two rounds:

| Clients | Tokens/s, new prompts | Median time to first token | Tokens/s, repeated |
|---|---|---|---|
| 1 | 87 and 119 | 0.24 and 0.19 s | 141 and 139 |
| 2 | 113 and 96 | 1.21 and 1.42 s | 145 and 131 |
| 4 | 120 and 111 | 3.14 and 3.40 s | 148 and 141 |
| 8 | 116 and 113 | 7.74 and 7.88 s | 143 and 137 |

The rounds differ much; the cause is not known. The pool does not serve this model on a GPU yet.

**Baseline of the old path** on the RTX 3090: Qwen3.5-35B-A3B UD-IQ2_XXS, context
4,096, Integration build, greedy, 128 tokens per answer, streamed, at `517ba2b41`. That commit started only with
`LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES=256,384,448,512`. JSON and SSE
requests are answered, three greedy answers are equal, and four requests at once
equal their runs alone.

Speed, measured again on the same day with prompts that begin with a unique text, so that
no prefix is cached (the server reports none). The first table here was wrong: 46 of its 59
requests were answered from prefixes that an earlier server had left on disk. "Repeated"
sends the same prompts a second time; the ring then has them in its cache.

| Clients | Tokens/s, new prompts | Median time to first token | Tokens/s, repeated |
|---|---|---|---|
| 1 | 163 | 0.15 s | 176 |
| 2 | 167 | 0.85 s | 180 |
| 4 | 168 | 2.36 s | 183 |
| 8 | 169 | 5.38 s | 183 |

These are means of two rounds with the INT8 rows and default settings, the fastest state of
the old path. `517ba2b41` itself with its buckets gives 160 tokens/s for 1 and 2 clients,
and 0.17 s to the first token. With the INT8 rows the same prompts give the same text.
The complete logits have the same bytes as at `517ba2b41`: 52 rows of 248,320 values,
from four prompts of 256, 448, 700 and 1,500 generated token ids with 12 forced decode
steps each, with the restricted and with the default buckets. That covers the INT8 rows.
The code before the fused route grouping never started this model, so that fusion is
proved by a serial pass over generated routes, and the prefill router by the two old
kernels on generated input, not by a real model.

**Complete Unit suite on this host** (x86-64, AVX-512, CUDA build): all 1,186 tests pass at
`19660f5e5`. The run at `04e83fef7` had four failures, and those four tests were repeated
after their correction: three stated details that the kernel fusions changed on purpose, and
one, of the CPU policy cache, fails on master as well because it compared source codebooks 20
and 21 with the table of the wrong codebook. At `19660f5e5` the 35B answers JSON and SSE with
default settings and gives the texts of the baseline.

On ARM64 the complete Unit suite (1,194) and the complete device-free preflight (2,629)
pass at `20cb93f3e`. So do all 129 runs of real and generated CPU models, restart and
pressure included. The server E2E suite gives 44, 44 and 43 of 44 checks. The last is
`auto_sse`: with `tool_choice` "auto" Qwen3.5-0.8B answers in text instead of calling the tool, in 8 of 8
runs, with and without MTP, streamed or not, with the default KV codec and with `fp32`. The 3B and 4B
models call it.
With the fixed arithmetic order on top of `27dfc64e8` the Unit suite has 1,198 of 1,199 there and the
device-free preflight 2,634 of 2,635. Both failures are one old expectation of the planner test, corrected
since. All generated and real CPU models, restart and pressure pass, and the server E2E suite gives the
same numbers.
At `5f157a650` (milestone 4 of the GPU pool) the Unit suite has 1,199 of 1,199 there, and
all generated and real CPU models, restart and pressure pass. The server E2E suite again
gives 44, 44 and 43 of 44. The device-free preflight has 2,633 of 2,634: once
`PooledServingRanks.DisksOfDifferentSpeedAndHealthDecideAlike` failed, and 10 repeats
passed. The search for the reason found that the disk reads of cancelled requests could
take the page records of running ones (decision 74). That fault was real, but not the
reason. The reason was the same fault with the writes of suspended requests, which took the
roots of the page table (decision 77): a stress run failed after about 300 cases before that
correction, and passes 3,000 of 3,000 after it.
`40e521699` (MTP on the GPU pool and the corrections after the merge) has not run on ARM64: the machine is not
available at the moment. Its Unit suite, preflight and generated models are open there. The last complete run is this one.
After the merge of `master` at `c5bea61ad`, with the corrections of decisions 86 to 88 on top of
`a414454eb` (reported by the ARM64 session): 1,201 of 1,203 Unit tests and 2,649 of 2,651 of the device-free
preflight; the five cases behind the failures fail on `master` too. The generated models pass (24 of 24), as do
the real dense, hybrid and MoE models, both restarts, and the server E2E suite with 44, 44 and 43 of 44, the
same case as before. Two things are open since the merge:

- Two of 15 tests with MTP failed (`PooledCPUBatchingMTPQ8` and `PooledCPUBatchingMTPMoE`,
  `RoundsMatchSoloGroupedAndMTPOff`). Tokens and logits were right, but the requests shared too few verifiers: 43
  forwards for 60 rounds, and 26 for 38. Only equal numbers of drafts shared a verifier (decision 47), each request ends its
  drafts by its own policy, and `master` had changed the costs of this policy for CPUs. Decision 92 lets all requests share
  one verifier. Eight clients with Qwen3.5-0.8B on x86 (4 threads) then take 119 and 120 s instead of 188 to 190 s, with
  655 and 665 instead of about 1,700 verifier forwards and the same answers, and `PooledCPUBatchingMTPQ8` passes. With only
  the old costs it was 159 and 160 s. ARM64 has not run it yet; there the loss since the merge was 6 % (228 s against 216 s).
- With `--threads 4` eight clients take longer: 63.9 s against 42.8 s before the merge, also on a pool that holds
  them all, and 113.6 s against 57.0 s on a small pool without the disk tier (Qwen2.5-0.5B, 10 cores, one run each).
  `master` now lets `--threads N` reserve only N cores for the whole server, so its other threads share them with the
  compute threads. The same program shows it without `mpirun`, two runs each: on 4 cores 64 s for the pool that holds
  them all and 113 to 115 s for the small one, on all 10 cores 43 s and 58 to 59 s. `master` has a test that asks for this
  reservation. Decision 93 changes it; the patch follows after a measurement on x86.

**Kernels over pages** (`src/v2/kernels/cuda/paged`): append, decode in two kernels
and prefill in one, for `fp32`, `fp16`, `bf16`, both forms of `q8_1`, `tq4` and `tq`.
They compile without spills or stack for `sm_80`, `86`, `89`, `90` and `120`.
`V2_Integration_CUDAPagedAttention` compares them with a host reference over the same
page bytes, and decode with prefill, company, frame order and grid byte for byte. No
graph uses them yet. Milliseconds for one layer on the RTX 3090, `fp16`, 16 query
heads, 2 KV heads, width 256 (Qwen3.5-35B-A3B):

| Keys | 512 rows, pages | 512 rows, old | 1 row, pages | 1 row, old |
|---|---|---|---|---|
| 4,096 | 1.91 | 3.20 | 0.032 | 0.029 |
| 16,384 | 6.6 | 11.6 | 0.063 | 0.055 |
| 65,536 | 26.9 | 47.1 | 0.206 | 0.175 |

"Old" is the direct FA2 and Flash Decoding entry with its best number of splits. The
tensor and context-parallel prefill of the old path is not compared yet. One row is
slower here by 10 to 20 %, at most 0.03 ms per layer; with 14 heads of width 64 it is
faster from 4,096 keys on. What counts is the comparison of whole requests.

**First serving from the GPU pool.** Qwen3.5-35B-A3B UD-IQ2_XXS answers from pages, with
one graph per server: 985 kernels in the largest step with `--parallel 1` and 996 with 4,
captured in 0.5 s. Sixteen requests with prompts of 30 to 1,428 tokens, greedy and
sampled, half of them with a common start, give the same texts alone, repeated from a reused
prefix, with 2, 4 and 8 at once, and with 8 at once after a restart with nothing cached.
Against the ring, four of five
greedy answers of 64 tokens are equal and one differs after 200 characters: attention
sums in another order (decision 53). The same
prompts and rounds as the baseline above, in turn with it, `--parallel 8`:

| Clients | Tokens/s, new prompts | Ring | Median time to first token | Ring | Tokens/s, repeated | Ring |
|---|---|---|---|---|---|---|
| 1 | 172 | 163 | 0.06 s | 0.15 s | 182 | 176 |
| 2 | 244 | 167 | 0.12 s | 0.85 s | 223 | 180 |
| 4 | 341 | 168 | 0.23 s | 2.36 s | 334 | 183 |
| 8 | 418 | 169 | 0.38 s | 5.38 s | 420 | 183 |

Qwen3.5-35B-A3B UD-IQ2_XXS, FP16 KV, prompts of about 33 tokens, answers of 128 tokens,
two runs of each, with RAM and disk below the GPU.

**RAM and disk below the GPU, and suspension.** The same model, one client, time to the first
text; "restart" is a new server that finds the prompt on disk:

| Prompt tokens | New | Repeated | After a restart | Repeated, GPU memory only |
|---|---|---|---|---|
| 21 | 46 ms | 13 ms | 21 ms | 41 ms |
| 118 | 149 ms | 14 ms | 21 ms | 85 ms |
| 468 | 276 ms | 15 ms | 23 ms | 36 ms |
| 1,919 | 864 ms | 16 ms | 30 ms | 110 ms |

Storing a new prompt costs 5 to 13 ms before its first text. With GPU memory for 135 pages, 16
requests of 27 to 2,822 tokens, 8 at a time, give the texts that they give alone, with two
suspensions. A generated Qwen3.5-MoE gives the same bytes of all logits under pressure, from RAM
and from disk (`ContinuousBatchingCUDA`); a model of a few kernels does it for FP16, FP32,
Q8_1 and TurboQuant pages, with recurrent state, and across a restart (`CUDAServingWindowDevice`).

What a client saw at milestone 4, before windows ended with a prompt: streamed, greedy, FP16 KV,
no prompt reused, two runs of each server; for the ring the better one, with an empty disk
cache. Median and worst time to the first text:

| Clients | Prompt tokens | Pool | Ring |
|---|---|---|---|
| 1 | 23 | 59, 62 ms | 78, 79 ms |
| 1 | 83 | 103, 103 ms | 169, 176 ms |
| 1 | 255 | 237, 242 ms | 287, 292 ms |
| 1 | 511 | 331, 356 ms | 403, 409 ms |
| 8 | about 25 to 550 | 1.21, 1.40 s | 6.74, 7.36 s |

With 8 clients and these mixed prompts one request of 128 tokens runs at 42 tokens/s from
start to end, the slowest at 38; on the ring 17 and 16. The first text on the pool comes with
the first window of 8 steps; how long that window should be is still to be measured.

State of the conditions from the review:

- Grid updates in a `SWITCH` inside a `WHILE`: proved (`CUDADeviceCases`, `CUDALiveSummaries`).
- Bodies for 2 to 8 requests give the bytes of the body for one: all logits of a generated
  Qwen3.5-MoE with the real graph (`ContinuousBatchingCUDA`), and the texts of the 35B model.
- Each request alone equals the request in company: the same tests, and 16 requests on the 35B
  model, new, reused, and after a restart.
- A prompt is cut by the request only: replay tests of the step rules.
- The memory of the session and an estimate for its graphs are part of the plan that is admitted
  before the server is ready. The estimate is an upper bound: for 1, 4, 8 and 16 requests the
  plan has 484, 616, 792 and 1,144 MiB, and the driver takes 252, 304, 372 and 508 MiB. Startup
  reports both, and warns if the driver takes more.
- Startup: 0.85 s to capture all bodies for 8 requests and chunks of 512.

On this path MTP and images are missing; servers with `--mtp` and models without serving bodies
keep the ring.

**KLD of the pool and the ring.** Qwen3.5-35B-A3B UD-IQ2_XXS, four texts of this repository
(prose, code, documentation, mixed) with 592 to 3,821 tokens, then 48 forced tokens each: 196
rows with all 248,320 logits, scored in FP64. The hybrid cache has no TurboQuant, and the ring
does not start with `q8_1` (1,028 kernels).

| Reference | Compared | KL after the prompt | Mean KL in decode | Largest | Top-1 equal | Top-5 overlap |
|---|---|---|---|---|---|---|
| Ring `fp32` | Ring `fp16` | 6.3e-3 | 2.5e-3 | 1.9e-2 | 96.9 % | 95.4 % |
| Ring `fp32` | Pool `fp32` | 3.6e-3 | 2.9e-3 | 1.9e-2 | 99.0 % | 94.3 % |
| Ring `fp32` | Pool `fp16` | 4.8e-3 | 2.7e-3 | 1.9e-2 | 98.5 % | 94.3 % |
| Ring `fp32` | Pool `q8_1` | 9.2e-3 | 3.1e-3 | 2.8e-2 | 96.9 % | 94.5 % |
| Pool `fp32` | Pool `fp16` | 4.4e-3 | 2.7e-3 | 2.7e-2 | 98.5 % | 94.7 % |
| Pool `fp32` | Pool `q8_1` | 8.2e-3 | 3.3e-3 | 3.8e-2 | 98.0 % | 94.3 % |

The new order of sums moves the logits as far as `fp16` does on the ring, and pairs across the
two paths (2.7 to 3.1e-3) are hardly further apart than pairs inside one (2.5 and 2.7e-3). So
the layout and the order of sums stay.

The same rows against CPU `fp32` of this engine, computed by the Mac session at `120e50424` on
ARM64 (1,024 logits of each row and the sum of the rest, which loses 2 % of the KL):

| Compared | KL after the prompt | Mean KL in decode | Largest | Top-1 equal | Top-5 overlap |
|---|---|---|---|---|---|
| Ring `fp32` | 8.1e-3 | 3.1e-3 | 2.9e-2 | 98.0 % | 94.0 % |
| Ring `fp16` | 8.1e-3 | 2.8e-3 | 1.9e-2 | 97.4 % | 93.8 % |
| Pool `fp32` | 7.4e-3 | 3.3e-3 | 4.3e-2 | 99.0 % | 93.9 % |
| Pool `fp16` | 7.1e-3 | 3.3e-3 | 4.4e-2 | 98.5 % | 92.8 % |
| Pool `q8_1` | 5.4e-3 | 3.3e-3 | 3.2e-2 | 98.0 % | 94.0 % |

Pool minus ring for each of the 192 decode rows, with a 95 % bootstrap interval: `fp32` +1.6e-4
(-2.9e-4 to 6.1e-4) and `q8_1` against ring `fp32` +1.6e-4 (-3.4e-4 to 6.9e-4), so no difference
is found. `fp16`: +5.5e-4 (0.3e-4 to 11.5e-4), which just excludes zero. Rows of one text depend on
each other, so the true interval is wider, and `fp32` and `fp16` of the ring already differ by
3.0e-4. Four texts do not settle it.

The run that settles it was fixed on 2026-12-25, before any of its results existed: 16 other
texts (`qwen35moe_35b_16_texts.json`: code, documentation, tables, prose in four languages; 325 to
3,800 tokens) with 48 rows each. The one comparison that decides is pool `fp16` against ring
`fp16` in the decode rows, with CPU `fp32` as the reference. The unit is the text: its mean KL,
pool minus ring, with a bootstrap over the texts. The pool passes if the upper end of the 95 %
interval is below 20 % of the mean of ring `fp16`; otherwise it is "not settled", and the order of
sums is examined again. Ring `fp16` runs twice, to show whether the path itself is exact. All
other comparisons are additional. The PyTorch panel of the
design stays open as well. TurboQuant pages have tested kernels but no model (decision 76).

**The captured serving step** (agreed with the Mac session). One body
is captured for each exact number of rows: decode for 1 to N requests, prefill for
512, 256 and so on down to 1. A prompt chunk of up to 512 rows is one step and runs as
such pieces, cut by where its computation starts and by its length, never by load. So
no body has padded rows, and launches that depend on rows fit by construction. Only
grids that depend on history or on routing are set on the device. Design §10.2 changes
with the code.

- Measured with empty kernels on the RTX 3090: a parent with 22 bodies of 1,000 kernels
  takes 0.08 s to instantiate and 150 MiB, one with 40 bodies 280 MiB, and the time per
  kernel does not grow. A controller outside a `SWITCH` inside a `WHILE` sets the grids
  in the bodies correctly while they rise, fall and reach zero.
- Required of every decode body: the logits, KV and recurrent state of the same
  request alone. Where a cold prompt and a prefix hit are cut differently, equality is
  tested, and the exceptions are written down.
- Controller, append, sampling and the largest body stay within 1,024 kernels together.
- To measure before it is final: time to the first token for 23, 83, 255 and 511 rows
  against the old path. If it is worse, more piece sizes come first.
- The bodies are priced by PMA before the server is ready.
- Open: an MTP verifier needs a body for requests times width. For HIP, exact rows and
  classes of attention units multiply to about 82 graphs for 16 requests instead of 40;
  that is decided with a number from an AMD machine.

**Complete suites on this host** (one RTX 3090, WSL2, x86 with AVX-512), with RAM and disk
below the GPU, for the merge of `master` at `c5bea61ad`: 1,194 of 1,195 Unit tests passed in the complete
run. The other one asked for a tensor name that no model has; it is corrected and passes. The CUDA
preflight passes 682 of 867 tests; before the merge it was 674 of 860. No test that passed before the merge
fails now. The other 185:

| Tests | Reason |
|---|---|
| 131 | They need a group of GPUs on one NUMA node; there is one GPU. |
| 44 | They need a second GPU, by their own check or because they build `CUDA:1`. One of them is skipped because it copies between two GPUs. One, `PipelineMTPStateOwnership_CUDA_OrdinaryRequests`, also has a case that is red on one GPU, on `master` too (see below). |
| 1 | It needs `sm_90`. |
| 3 | Three `CanonicalRouteTicketAckRace_CUDA` tests, and in earlier runs also `CUDACountedCanonicalReturnReplay`, pass with `CUDA_DEVICE_MAX_CONNECTIONS=32`. They run copies in 32 streams beside a stream that waits for the host. With the default number of hardware queues 2 or 3 of the copies wait behind it; a program without Llaminar shows the same. |
| 5 | They fail in the same way on master (`884655e52`), built and run on this host: `GPURamPrefixArena_CUDA` and `MappedTransferProgressEpoch` reach their time limit, cases of `CUDAGraphCapture` find that waiting graphs hold up the copies of others, and `CUDA_MoEArrivalNativeGraphPool` and `CachedGraphReplayExecution_CUDA` fail in one check of a native graph pool. |
| 1 | `CUDA_MoEOverlayPrefixRestoreArrivalBOM` ends with "Retained-parent ticket transaction failed" and then waits for a graph that never finishes. A graph of the GPU waits for an answer of the CPU there, as in `MappedTransferProgressEpoch`. That is ExpertOverlay, which the page pool does not use. On master the test ends earlier, because the GPU has no NUMA node there. |

At `40e521699` all 1,195 Unit tests pass, all 18 tests of serving on the GPU, and 683 of 869 of the CUDA preflight. The
other 186 are the 185 of the table and `CUDACountedCanonicalReturnReplay`, which passes with 32 connections.

At `6c13d556b`, with MTP on the pool: 1,194 of 1,195 Unit tests and 680 of 869 of the CUDA preflight. Of the 189 others,
185 are those of the table. `CUDACountedCanonicalReturnReplay` is named there for earlier runs. The remaining three, and
the Unit test, were faults in new tests of this branch: a helper started several GPU runners in one process, and a mock
gave a request no prompt. The generated CPU models, the tests over two and three CPU ranks and those of the two-row
output head pass (7 of 7).

The planning tests among them pass since a GPU without a NUMA entry gets the only node of its
host (`7253ee387`).

**Two H100 NVL** (native Linux, kernel 4.18, `sm_90`), reported by the session on that host for
`ac401bdc8`: 168 of the 170 preflight tests that need two GPUs pass. `CUDANoPeerGPUExpertBlobTransfer`
cannot run there. `CapturedFixedRankGather_CUDA2` fails, with 166 MiB of graph memory where 132 are
admitted: NCCL takes memory once, with its first collective, and the graph that records it is charged
with that. A new communicator now runs one sum and one gather before any graph exists, and what NCCL takes is an item of the
memory plan, once for each card. The test passes in 3 of 3 runs, and so do the new tests of real starts (5 of 5) and of the
launch size of an FP32 sum over FP16 (3 of 3). Limits: the room is checked and not reserved; the bounds, 1,024 MiB for the
first communicator of a process and 512 for each other one, come from two H100 (710 and 292 MiB measured); RCCL is not covered.
`CUDA_MoEOverlayPrefixRestoreArrivalBOM`, which never finishes here, passes there in 3 of 3 runs.

At `d4a60787d` one of these cards runs 688 preflight tests and passes 673. Of the other 15, 9 are
for another architecture, one failed because of an old report file, and two were faults of this branch
that are corrected: the disk tier did not recognise its files without a build ID, and a sweep of prefill
tiles missed one shape on a card with 132 SMs. The last 3 fail in the same way on `master` (`c5bea61ad`), see below.

At `40e521699` all 16 tests of serving on the GPU pass there, with small generated models, and 167 of 171 preflight tests that
need two GPUs. The other four: `CapturedFixedRankGather_CUDA2`, corrected since as described; `CUDANoPeerGPUExpertBlobTransfer`,
which needs cards without a direct link; and two that fail on `master` too, see below.

**Private memory of kernels.** ptxas warns about spilled registers and not about local arrays, and an
object with relocatable device code always reports a stack of zero. Only the linked module tells. For `sm_86`
119 of 10,317 kernels had one, 4 of them from this branch: the two that plan a step, the one that sizes
live summaries, and the candidate selection. They have none now, and `V2_Integration_CUDAServingKernelStack`
checks it. For `sm_90` it was 149 of 10,191 kernels on `master` and 154 of 10,344 on this branch: the same
four, and one kernel of `master` that is a template with two variants here. At `40e521699` it is 150 of 10,351: the four
have none any more, and the test passes for `sm_90` too.

**Faults of `master` at `c5bea61ad`** that the runs for this branch have shown. This PR corrects them (decision 94). Open unless the table says otherwise:

| Where | What |
|---|---|
| ARM64 | Five cases that ask for equal bytes fail: `RetainedCPUMegakernelReplay` (2) and `CPUMTP0SidecarReplay` (3). The first program does not compile there without a correction that this branch has. The checks that fail are the same on both; the bytes of the sparse attention case are not compared yet. |
| `sm_90` | The retained GDN prefill kernel keeps 48 bytes in private memory and is refused at run time; a loop is not unrolled for this architecture only. One case of `CUDARetainedGDNCodebookReplay` does not end. `CUDAMappedGroupedVerifierHCFFNReplay` finds 14 recorded nodes instead of 1, and 2 blocks per SM instead of 3. |
| `sm_90` | `LocalTP_BackendBehavior` fails; it is in no preflight list. |
| CUDA | `CUDAGroupedVerifierGDN` with a tree in which a row has two children: one block writes the key and the decay of a row and other blocks read them without an order. 32 of 40 runs gave other bytes. No code passes such a tree. A root and a chain for each request is right in 40 of 40. |
| CPU | Without `--threads` a server does not start where fewer cores are allowed than the socket has: MPI is asked for 8 of 6 cores. Corrected here. |
| `gfx1151` | 11 tests: seven `ROCmNativeQ8N320` tile tests, `ROCmRouterHalfOperands`, `MoELiveArrivalGridStride`, `NemoChonk_MegakernelReplay_ROCm` and `ROCmRetainedPrefillCodebookReplay`. The last one gives other values in each run of the same program. |
| CUDA | `PipelineMTPStateOwnership_CUDA_OrdinaryRequests`: the graph of the test writes full logits where the sampler asks for pairs of value and token, so the second token is refused (`InvalidOrdinarySample`). Red on `master` in 3 of 3 runs, on one RTX 3090 as well. A second case of the program fails for the same reason; it was seen on this branch only. A corrected test graph makes both pass and comes with the next push. The serving code is not concerned. |
| CUDA | `StaticExpertProjectionPreparationGPU_CUDA` asks that a cut at 128 is refused. `master` allows it since #130. That the values of such a cut are right on the GPU is not shown. |
| All CUDA | The option that forbids private memory reads the object before the device link and can never fail. |
| `sm_86`/`sm_89` | **Corrected here**: `ptxWarpBarDyn()` in `CUDARetainedPrefillCommon.cuh` emitted dynamic-register `bar.sync %r, 32;`, forcing `ptxas` to set `EIATTR_NUM_BARRIERS = 0x10` (16/16 SM barriers -> physical 1 CTA/SM cap) on all 41 specialized Qwen4Exp prefill shards while `cudaOccupancyMaxActiveBlocksPerMultiprocessor` reported 2 CTAs/SM, deadlocking cooperative `piece >= 32` prefills whenever `grid > sm_count`. Replaced with CTA-uniform `bar.sync 0;` (`max_bars <= 5`, 0 B spills, `STACK: 0` across `sm_80/86/89/90/121`). |

**Qwen4-35B-A3B (`qwen4exp`) on one CUDA GPU** (Colab NVIDIA L4, `sm_89`, 23,034 MiB VRAM, 58 SMs, 300 GB/s nominal / 259.8 GB/s RO & 233.1 GB/s RW measured, 72 W TDP, CUDA 13.0.88, `Qwen4-35B-A3B-UD-IQ3_S`, 17.10 GB GPU weights + 11.52 GB host mmap PLE n-gram table, Integration `-O3 -DNDEBUG` build, decisions 108–109):

- **Pool, BOM, & captured graphs**: `MemoryPlanner` prices single-GPU CUDA QFN decode/small-piece serving bodies as `BoundedMegakernel` (4 MiB/slot) and 1L predictor bodies as `BoundedFlatHelper` (2 MiB/slot) while reserving `LMHeadShadowAdmission` (`CertifiedQ4_0L2Opt`, 273 MiB slab in `AdditionalModelWeights`) ahead of greedy KV pool sizing (`CUDAServingWindowDevice` subtracts non-`NativeGraphExecutable` PMA growth during capture). Live startup has `0` `GeneralCompat` warnings and `0` graph-reserve warnings: `--parallel 4 -c 65536 q8_1 --mtp` serves 1,342 pages × 64 (85,888 KV tok, 1,142 MiB), 184 kernels/step, 400 MiB graphs vs 622 MiB planned; `--parallel 8 -c 8192 fp16 --mtp` serves 410 MiB vs 746 MiB planned (`--no-mtp` 286 MiB vs 426 MiB).
- **Full-vocab logit panel** (`v2_serving_logit_panel`, 4 cases: 32, 192, 640, and 2,304 tokens crossing the `>2,051` QSA top-512 sparse ranking threshold × 16 forced rows = 64 × 248,320 FP32 rows): `--parallel 8 --no-mtp` and `--parallel 8 --mtp` are **64/64 bitwise identical** to `--parallel 1 --no-mtp` (`KL 0.000e+00`, `max diff 0.000e+00`, `top-1 100.0%`). `--kv-cache-precision q8_1` vs `fp16` scores `KL 2.164e-02` after prompt, `1.213e-02` mean decode (`top-1 82.8%`, `top-5 88.8%`).
- **Track 112 optimal batched dynamic MTP & hardware-roofline tuning** (decision 109, formal proof `Llaminar/ml-research#7`; specialized `ShardIQ3S`/`ShardQ4All`/`Q4AllFast` kernels + `EarlyPrefix` overlap + `CertifiedQ4_0L2Opt` compact argmax + warm OS page cache with `--ngram-mmap-window-bytes 16777216 --ngram-mmap-window-count 1024`; `0` server errors, `0.0 MiB` VRAM drift, 70–72 W TDP saturation):
  - `mtp_dyn_p8` (`fp16` KV, `--parallel 8 -c 8192`): warm `N=1/2/4/8` **102.7 / 145.9 / 175.7 / 188.6 dec tok/s** (**104.1% / 91.5% / 75.4% / 60.8%** of strict no-MTP L4 roofline; **+79.5%** at `N=1` and **+81.3%** at `N=8` over baseline `57.4 / 104.0`; `ITL p95` down 6.8× at `N=4` `342 -> 50.0 ms` and 3.65× at `N=8` `364 -> 99.7 ms`; cold `N=1` TTFT 2.32× faster `994 -> 428 ms`); beats `--no-mtp` (`64.5 / 105.5 / 145.7 / 163.7`) at every concurrency `N=1..8`.
  - `mtp_dyn_p16_q8kv` (`q8_1` KV, `--parallel 16 -c 8192`): warm `N=1/2/4/8/12/16` **98.3 / 140.3 / 165.7 / 201.7 / 198.8 / 190.8 dec tok/s** (`1,113.8` total tok/s at `N=8`, riding 70–71 W / 72 W TDP) vs `--no-mtp` (`69.3 / 145.9 / 189.2 / 209.1 / 201.2`), with Track 112 smoothly gating to `k=0` at `N=12..16` (within ~5% of `--no-mtp`, zero MTP collapse). Under Poisson mixed-length arrivals (`QPS=1.0/2.0/4.0`), `mtp_dyn_p16_q8kv` reaches **78.3 / 148.2 / 204.4 Out tok/s** (**476.9 / 902.3 / 1,244.7 Total tok/s**, `1.76 req/s`, `TTFT p50 202 ms`, `TPOT p50 25.9 ms`, `ITL p95 69.8 ms`, **`100% / 100%` SLA goodput at QPS 2.0 and 4.0** vs `--no-mtp` `181.3 Out / 1,104.1 Total`).
- **Lifecycle, parity, & 4× simultaneous OpenCode stress**: 4/4 batched greedy parity and steady parity through in-flight late admission (`346–403 ms` TTFT) and mid-batch TCP RST disconnect across every mode; mixed `>2,051`-token QSA sparse ranking (`long0_batched_equals_solo=True`). Under a **74-minute 4× simultaneous OpenCode stress marathon** (`opencode_tool_stress.py` `1.18.34-llaminar.1`, `--parallel 4 -c 65536 --kv-cache-precision q8_1 --mtp --mtp-depth-policy dynamic --prefix-cache-storage tiered` 16 GiB RAM / 16 GiB disk, 4 sessions × 5 webapp phases): `complete=True` (20/20 phases), `coverage_passed=True` (7/7 tools), **529/530 tool calls succeeded (`0.189%` error rate < 5%)**, **494/494 HTTP 200 OK**, `0` server errors, **`0.0 MiB` VRAM drift** (`20,688 MiB` flat across 872 samples), `95.9%` avg GPU util, `70.4 W` avg power, **10.86M prompt tokens (`82.2%` prefix reuse, up to `98.4%` at 25K tok)**, **465K completion tokens**, **78.30% dynamic MTP acceptance (`272,452 / 347,939`, `0` rollbacks, depths `1..5`)**, and **22 live KV suspensions/resumes** (`3/4` protocol pass, `2/4` full task pass; 1 session hit a single 32,768-token thinking-length cap in the UD-IQ3_S quant + 1 `edit_match_not_found`, zero engine/HTTP/SSE/CUDA errors). This stress run caught and verified the fix for the multi-turn shared-checkpoint leak in `PooledPrefixCache::dropImage()` / `GPUServingPooledTier::writeState()` (decision 109).
- **Tests & build gates**: `V2_Integration_CUDAServingKernelStack` passes (`0` kernels with stack); 9/9 runnable `V2_Integration_ContinuousBatchingCUDAQwen4Exp_*` CUDA tests pass (10th `HostProviderRamNgramEqualsSingleTokens` blocked only by Colab container seccomp on `get_mempolicy()` -> `EPERM`); multi-arch zero-spill / `gpu_text_guard.py` / `STACK:0 LOCAL:0` checks pass across `sm_80;86;89;90;121`; local Docker AVX2 passes 15/15 (`V2_Integration_PooledServingSlotOwner` incl. `MultiTurnSharedCheckpointsEvictCleanlyUnderImagePressure`, `V2_Unit_OrchestrationPlanConfig`, `V2_Unit_ExecutionPlanBuilder`, `V2_Unit_MemoryPlanner` 614/614, `V2_Unit_ServingStepRules`, `V2_Unit_GPUServingSession`, `V2_Unit_GPUServingPages`, `V2_Unit_LMHeadShadowAdmission`, and all 7 `V2_Unit_Static_*`).
- **Automatic orchestration planner continuous-batching awareness** (decision 110): `OrchestrationCandidateAdmission` now declares single-GPU CUDA (`declareSingleGPUServing`, `most_bytes=0`) and single/multi-rank CPU packed serving (`packed_cpu_serving_request`) identically to `OrchestrationRunner` (with `MemoryPlanner::planLargestFittingResidentGraphRows()` stepping strictly across power-of-two chunk sizes so `activation_seq_len == chunk_tokens == resident_graph_rows`); `AutomaticOrchestrationCandidates` filters out non-batchable placements (CPU+GPU `ExpertOverlay`, GPU `PipelineParallel`, ROCm, unsupported architectures) when `servesRequests() && !benchmark_mode && parallel > 1` with fail-closed refusal diagnostics; and `PlanningRequestCostModel` prices `OrchestrationPlanningWorkload::concurrentRequests()` with shared-weight amortization, `gpuServingKernelRows` waving, linear per-seat KV/recurrent state scaling, and calibrated Track 112 optimal batched dynamic MTP (`min_{k in 0..max_k}`). Verified live on Colab L4 without `-d cuda:0` for both `fp16` and `q8_1` KV: `llaminar2 plan` and `llaminar2 serve` select `SingleDevice` (`CUDA:0`) in ~3.5 s with `0` warnings for `q8_1 --parallel 4 -c 65536` (`CertifiedQ4_0L2Opt`, 1,342 pages × 64 = 85,888 tok), `fp16 --parallel 8 -c 8192` (`CertifiedQ4_0L2Opt`, 720 pages × 64 = 46,080 tok), and `fp16 --parallel 4 -c 65536` (clean `512 -> 256` step-down, 1,194 pages × 64 = 76,416 tok, 4/4 simultaneous HTTP 200 OK).

A test fault on `gfx1151`, low priority: `V2_Integration_ROCm_MoELiveArrivalGridStride`
computes the slots of one resident wave from the thread limit and gets 167, but the kernel
has 8 blocks per compute unit there, 320 in all. It should ask for the real occupancy.

ROCm code compiles
for `gfx906` and `gfx1100` under the spill guard (`f66333e54`, on a laptop with
a `gfx1151`). That GPU is not among the shipping targets. A native build for it
needs one line in the RCCL patches, which is not in the repository; with it
`llaminar2` compiles without errors or spills (`042134a88`). A server with
Qwen2.5-0.5B stops there at startup: its prefill graph has 559 kernels, and the
budget for 24 layers is 224. No server of this branch has answered a request on an
AMD GPU yet.

**ROCm preflight** on that laptop (`gfx1151`), without `HIPGraphBatchPublication`, 613 tests at
`60c384076` and 706 at `20cb93f3e`: 650 passed, 615 were skipped (323 need a second GPU, 270 need
`gfx906` or `gfx1100`), 52 failed and 2 reached their time limit. 41 of the failures counted only
free RAM, which `65bddc10c` changes; they run again. 7 are `ROCmNativeQ8N320` tile tests that did
not capture the cooperative kernel they ask for, 2 are the planning tests fixed in `5f157a650`,
1 is `MoELiveArrivalGridStride`, and in `ROCmRouterHalfOperands` one word differs in its last
bits. `ROCmRetainedPrefillCodebookReplay` and `NemoChonk_MegakernelReplay_ROCm` took too long.
The 11 that stayed open fail on `master` (`c5bea61ad`) too.

At `20cb93f3e` the same laptop compiles `llaminar2` and the native GEMM test for `gfx1151`
without spills; the shipping architectures were not built there. The Q6_K fix
`0e8713910` passes `V2_Integration_ROCm_Q6KPrefillLiveRows` on it. Qwen3.5-35B-A3B gets past
that stage and stops at the hard limit: one prefill graph has 1,457 kernels, 1,024 are allowed.
760 of them are 19 kernels of the MoE part that run once per layer. The Mac session estimates
from the names that the fusions CUDA has by now save about 450: routes into one kernel (200),
its bookkeeping (80), router (80), and INT8 rows written by norms and gates (90). That
would leave 1,007, for a prompt bucket that is not known.

Done when case 3 meets design §15 on both vendors, including all shipping
architectures under the spill guard.

### Step 6: more than one participant

Rank-local TP and PP, node-local and global TP, ExpertOverlay tiers, more than
one rank and host, by design §11. Device-free tests cover counts beyond the
local hardware; native tests report what they could not run as unqualified.

Done: tensor parallelism over CPU ranks (`ServingRanks.h`, design §11.1). It runs
wherever the engine can split the model at all. That excludes a head count that the
ranks do not divide, and weights whose blocks they would cut (Q4_K_M of
Qwen2.5-3B over two ranks).

Done: pipeline stages on CPU ranks, also when several ranks share a stage. The
engine could not start such a pipeline before. The memory plan left out the
buffer in which a stage receives its input, and the progress window of weight
loading waited for ranks that never open it.

Open, in this order:

1. The disk tier and MTP with pipeline stages. The disk tier needs one slot count
   for ranks whose stages have pages of different sizes.
2. Models with their own attention state, and image prompts, over ranks.
3. Routed experts over ranks. The engine wants a CPU of its own for every rank
   there, so this needs a host with two sockets.
4. Several forwards under way at once, one per stage, so that stages add speed.
5. Several participants in one rank, and GPUs. Tensor parallelism over two CUDA cards of one
   rank with DeepSeek-V4 Q8 (all experts on GPUs) is **delivered and measured** (§1 case 4:
   8 concurrent requests, ~1.06–1.18M KV with BF16 or split-MXFP4 Q8_0 DSpark and CPU vision
   tower, RAM/SSD prefix tiers, 534/534 bitwise logit parity). Still open: GPU+CPU hosted
   expert tiers (`--mpi-procs 2`; host-side round-robin polling, `Limits::poll` with abort
   drain, and `MoEOverlayDispatchTicketStorage::pollCapturedPublication()` landed in
   `7fdd7655a`–`1ed300a86`; GPU `Hosted` row flow and admission/lowering remain).

A rank waits for the disk of the slowest one: the session installs a transfer
when its own rank has finished it, and the others wait for theirs.

### Step 7: the other front ends and response custody

Done on one CPU participant:

- `oneshot`, single-shot and interactive chat, and `benchmark` submit requests
  to the session. `benchmark` measures the installed serving path, with the
  prefix cache off so that every measured prompt is computed.
- `--batch-size` and `--mtp-max-request-batch` are gone, with their YAML keys
  and help. `benchmark --parallel N` runs N concurrent requests. The runner
  sizes behind the flags stay until step 8 (§3).
- Benchmark numbers from before and after are different measurements. A
  comparison uses a binary from before as its control.
- Response custody by design §12: a request body above the limit of the server
  gets 413 before it is parsed, and a response keeps its lease until its last
  byte is written.

Open:

- The same front ends on GPUs, several participants and several ranks move with
  steps 5 and 6.

### Step 8: cutover

- Delete what is left in §3.
- Default `--prefix-cache-storage device`.
- `README.md`, help, `.github/instructions/llaminar-v2-architecture.instructions.md`
  and `AGENTS.md` describe the one installed system.
- A source-policy test lists the deleted files and symbols and checks that
  every production file this work added has a caller outside the tests.

Done when §3 is empty and the complete Unit suite and the complete
`ProductionTestPreflight` label pass on both CPU ISAs and both GPU vendors.

### Step 9: qualification and economy

Design §15, then the ordinary PR and release gates in `AGENTS.md`.

Optional and not a merge gate: reuse of a generated answer's KV as a prefix
(design §7.2). A backend and codec gets it once a test shows that generation
and a prompt pass write identical KV. Today a prefix ends with the prompt.

After the merge, and not as a gate for it: the production evaluation that may
change the `auto` KV codec per platform (design §6.2). It measures each
candidate codec with Release builds and real models on every CPU ISA, CUDA and
ROCm architecture and topology class, and reports throughput, time to first
token, tail latency, capacity, tier-move cost and first-logit/KLD.

## 3. Deletion ledger

Old system:

| Piece | Still used by | Deleted in |
|---|---|---|
| `SingleRequestSession` | Cases 3–5, and case 6 on their runners | 8 |
| `prefill`, `decodeStep`, `forceDecodeToken` as a request path | `SingleRequestSession`, and `InferenceRunnerAdapter` (`benchmark` on cases 3–5) | 8 |
| `prefillBatch`, `decodeStepBatch`, and what sizes them: `MTPRuntimeConfig::max_request_batch` and the fixed-group use of `batch_size` | `InferenceRunnerAdapter` (`benchmark` on cases 3–5), planners, MTP request-batch scheduler | 8 |
| Ring KV caches: `kernels/cpu/*RingKVCache*`, `kernels/cuda/kvcache/*`, `kernels/rocm/kvcache/*` | Cases 3–5, and cases 6 and 7 on their runners | 5 for GPU, 8 for the rest |
| Prefix storage that owns copies: `RamPrefixStorageBackend`, `DeviceHotPrefixStorageBackend`, `DiskPrefixStorageBackend`, `PrefixHostArena`, and copy-per-hit restore | Cases 3–5 | 8. The index contract stays (design §7.1). |

Added by this PR as a transition:

| Piece | Still used by | Deleted in |
|---|---|---|
| Choosing between pool and ring (`PackedCPUServingSelection.h`) and the branches that follow it in the orchestrators, `QwenGraphBase`, `AttentionComputeStage` and `OrchestrationRunner` | One CPU participant against the rest | 8 |
| Serving virtuals with a base body in `IInferenceRunner` and `IOrchestrationRunner` | Runners that do not serve on the new system | 8 |

Code that assumes one KV partition per request, and therefore changes when
its case moves to the pool:

| Area | Files | What changes |
|---|---|---|
| Memory pricing | `planning/KVCacheMemoryEstimator.cpp`, `RankMemoryPlanInputs.cpp`, `MoEOverlayMemoryPlanInputs.cpp`, `ActivationMemoryEstimator.cpp` | KV priced as requests × context becomes a pool per participant and page class |
| KV interface | `kernels/IKVCache.h`, `kernels/IHybridKVCache.h` | A sequence index that yields contiguous or ring storage becomes typed page views |
| GPU attention and KV | `kernels/cuda/attention/`, `kernels/rocm/attention/`, `kernels/cuda/kvcache/`, `kernels/rocm/kvcache/` | Device-owned pool and tables; kernels with page indirection |
| Stages | `KVCacheAppendStage.*`, `AttentionComputeStage.*` | A row maps to a request and its published view, not to a cache sequence |
| Graph builders | `models/qwen/QwenGraphBase*`, `models/qwen35/Qwen35Graph.cpp`, `models/qwen4exp/`, `models/deepseek4/`, `models/nemochonk/` | They declare borrowed views; they do not thread sequence indices or allocate |
| Orchestrators | `DeviceGraphOrchestrator*`, `RankOrchestrator.*`, the MPI and global owners | Cache creation, prefix restore and harvest, and speculative ownership move to the pool and the index |
| MTP | `execution/mtp/` | Main and shifted cache sequences become page roles |
| Movement | `transfer/TransferEngine.*` | Moves take a source lease and an exclusive destination lease |

## 4. Working rules

- **Evidence is named.** Registration is not execution. A component test is
  not an end-to-end result. A result on one backend says nothing about
  another. What could not be run is reported as unqualified.
- **Review of every change** checks, besides correctness: it substitutes
  rather than adds; no legacy or compatibility retention inside new modules;
  no default-bodied virtual or injection setter to keep old code compiling; no
  configuration value that selects an implementation; no production branch
  that only a test takes.
- **Decisions** go into the decision log. A design question is not settled in
  a code comment.
- The PR is a draft, and draft PRs skip the PR jobs. A gate run is therefore a
  local run of the complete suites at one commit.

# Continuous batching: plan and status

This file describes the commit that changed it last. Whoever lands a step
updates it in the same change.

- What the system must do: [design](design_continuous_batching_20261201.md).
- Why: [decision log](decisions_continuous_batching_20261201.md).
- This file: which cases run on the new system, what is left, in what order,
  and what gets deleted.

Nothing here is a qualification. A case is done when it meets design §15.
Unless a line says otherwise, a result comes from one host: a Linux arm64
container on a Mac, with four CPUs and no GPU.

## 1. Where the PR stands

The new system is the serving session (`ServingSession`) with the page pool
(`PooledServingSlotOwner`). "Old" is `SerializedInferenceExecutor` with a KV
cache per request: one request at a time, and a server that is asked for more
is refused at startup.

| # | Case | Path today |
|---|---|---|
| 1 | `serve` on one CPU participant: Qwen2, Qwen2.5, Qwen3, and Qwen3.5 or Qwen3.6 with or without routed experts. KV `fp32` or `q16_1`, MTP on or off, prefix cache on or off | **New** |
| 2 | As 1, KV `fp16`, `q8_1`, `tq4` or `tq` | Session with ring KV for dense models, and for hybrid models without prefix cache. With MTP or routed experts: old |
| 3 | `serve` on one CPU participant: Qwen4exp, DeepSeek-V4, NemoChonk | Old |
| 4 | `serve` on CUDA or ROCm | Old |
| 5 | `serve` with more than one participant in a rank (TP, PP), or with an ExpertOverlay plan | Old |
| 6 | `serve` with more than one MPI rank | Old |
| 7 | `oneshot`, single-shot chat | Scalar runner calls (`prefill`, `decodeStep`) with ring KV |
| 8 | Interactive chat, `benchmark` | `InferenceRunnerAdapter`: scalar calls, and for `benchmark` the fixed-group batch calls, with ring KV |

Target for every row: the new system, and the other paths deleted (design
§1.1, §1.2).

`q16_1` is the CPU default, so a default CPU server for the models of case 1
runs on the new system.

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
| Complete Unit suite and complete device-free `ProductionTestPreflight` | Pass at `209ba82e1` (1,194 and 2,626 tests). MTP came after it; at `b78f9be16` only the affected tests have run |
| Real models: tokens and logit digests of every request equal its run alone, grouped, from cached prefixes in RAM and on disk, and after a suspension | Qwen2.5-0.5B Q4_0 and Q4_K_M, Qwen3.5-4B Q8_0, Qwen3.5-35B-A3B UD-IQ2_XXS (no suspension) |
| The same with MTP, and against MTP off | Qwen3.5-0.8B Q8_0; Qwen3.6-35B-A3B UD-IQ2_XXS (no disk tier, no suspension) |
| Server killed and started again with the same store | Prompts come back from disk |
| Server E2E suite, `--parallel 4` | Hybrid (Qwen3.5-4B) and dense (Qwen2.5-3B, one line of its chat template corrected): all 44 checks. With MTP (Qwen3.5-0.8B): 43 of 44; the model answers one of four tool requests in text, also without MTP |
| Throughput with 1 to 16 clients at `209ba82e1`, against the pool as it was at `e2c1079ed` (llama-benchy, Qwen2.5-0.5B) | 0.98 to 1.02 times the output rate, lower median time to first token at every level |

Not run for case 1, and needed to close it (design §15): x86, native NUMA and
more than one socket, frozen-history KLD panels, and Release measurements on a
dedicated host. Ten checks of the preflight label need NUMA hardware or
processes that this container cannot provide.

### Known gaps of case 1

- An MTP step runs one verifier forward per request, not one grouped forward
  over the rows of all requests (`AGENTS.md`, maxim 21).
- The graph of a serving forward is rebuilt at every step.
- For models whose wide projections stay in floating point it is not proved
  that a prompt gives the same bytes at every split.

## 2. Steps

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
| 2 | The pool correct on a real model, case 1 complete | Done but for the runs named in §1 |
| 3 | Every CPU codec on the pool; case 2 moves to it | Open |
| 4 | Hybrid, MTP and MoE state on the new system (CPU); case 3 | Hybrid, MTP and MoE done. Qwen4exp, DeepSeek-V4 and NemoChonk open |
| 5 | The pool on CUDA and ROCm | Not started |
| 6 | More than one participant, rank and host | Not started |
| 7 | `oneshot`, chat and `benchmark` on the session; response custody | Open |
| 8 | Cutover: §3 emptied, defaults switched | Not started |
| 9 | Qualification and economy | Not started |

Order: 3, then 4. Steps 5 and 6 need the hardware named there. Steps 7 and 8
follow them.

### Step 3: every CPU codec on the pool

`fp16`, `q8_1`, `tq4` and `tq` get page layout, append, attention, disk,
prefix reuse, suspension and MTP like the two codecs that are there. The keys
of `q8_1`, `tq4` and `tq` are encoded against the first key of the request in
each layer (design §6.4); a page-local basis would change them.

CPU attention over pages must cost no more than over the contiguous ring. At
one thread and 2,048 rows it costs 1.30 to 1.46 times as much for `q16_1`
today, and up to 1.13 times for `fp32`.

The CPU attention kernels that this PR rewrites also have to fix their own
arithmetic order (design §6.3, decision 38). Their traversal does so already:
bytes do not depend on workers, chunks or batch. Some scalar tails still leave
it to the compiler which products are fused, and only `noinline` keeps that
stable. Closing this changes the last bits of attention once, so it needs KLD
and throughput evidence on both CPU architectures.

Done when, on a real model, each codec gives the logits of the same codec on
the ring, and the ring rows of case 2 are deleted (§3).

### Step 4: models that own their attention state

Design §6.6 has the rules. None of these three may size a bank as requests ×
full context.

- **Qwen4exp** keeps indexer keys and separately committed partial raw keys
  beside K and V (`QwenSparseAttention.h`). They become page classes of their
  own.
- **DeepSeek-V4** runs one request per graph, without prefix archive and MTP.
  Its compressed pools grow with the context and become page classes; the raw
  window and the compressor state are snapshots.
- **NemoChonk** keeps per-token banks and recurrent state in arena tensors
  (`NemoChonkAuxiliaryState.h`).

### Step 5: the pool on CUDA and ROCm

- **5.0** The feasibility proof of design §10.4 before the layout is final.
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

CUDA code compiles in the container. ROCm code does not, and neither runs
there.

Done when case 4 meets design §15 on both vendors, including all shipping
architectures under the spill guard.

### Step 6: more than one participant

Rank-local TP and PP, node-local and global TP, ExpertOverlay tiers, more than
one rank and host, by design §11. Device-free tests cover counts beyond the
local hardware; native tests report what they could not run as unqualified.

### Step 7: the other front ends and response custody

- `oneshot`, single-shot and interactive chat, and `benchmark` submit requests
  to the session. `benchmark` then measures the installed serving path.
- `--batch-size` and `--mtp-max-request-batch` are removed without aliases,
  with their YAML keys, help and tests. `benchmark --parallel N` runs N
  concurrent requests. The benchmark and MTP matrix scripts that pass the old
  flags move to `--parallel`.
- A fixed group starts and ends together, while the session lets requests
  join and leave. Benchmark numbers from before and after are therefore
  different measurements; a comparison uses a binary from before as its
  control.
- Response custody by design §12: bounded intake before parsing, and the lease
  held until the last writer is done.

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
| `SerializedInferenceExecutor` | Cases 2–6 | 8 |
| `prefill`, `decodeStep`, `forceDecodeToken` as a request path | `ChatCompletionHandler` on the old path, `CompletionMode`, `SingleShotChatMode`, `InferenceRunnerAdapter` | 7, 8 |
| `prefillBatch`, `decodeStepBatch`, and the flags that size them, `--batch-size` and `--mtp-max-request-batch` | `InferenceRunnerAdapter` (`benchmark`), planners, MTP request-batch scheduler | 7 |
| Ring KV caches: `kernels/cpu/*RingKVCache*`, `kernels/cuda/kvcache/*`, `kernels/rocm/kvcache/*` | Every case but 1 | 3 and 4 for CPU serving, 5 for GPU, 8 for the rest |
| Prefix storage that owns copies: `RamPrefixStorageBackend`, `DeviceHotPrefixStorageBackend`, `DiskPrefixStorageBackend`, `PrefixHostArena`, and copy-per-hit restore | Every case but 1 | 8. The index contract stays (design §7.1). |

Added by this PR as a transition:

| Piece | Still used by | Deleted in |
|---|---|---|
| Ring-backed session rows (`request_kv_slots`, `restoreServingRowPrefix`, `harvestServingRowPrefix`) | Case 2 | 3 |
| Choosing between pool and ring (`PackedCPUServingSelection.h`) and the branches that follow it in the orchestrators, `QwenGraphBase`, `AttentionComputeStage` and `OrchestrationRunner` | Case 1 against the rest | 8 |
| Serving virtuals with a base body in `IInferenceRunner` and `IOrchestrationRunner` | Runners that do not serve on the new system | 8 |

Added by this PR and used by no production code:

| Piece | Evidence |
|---|---|
| `ServingWindowDecodeBridge.h` | No production file includes it |
| `ServingWindowDecode.h`, `WindowGrant.h`, `RequestIntrinsicCoordinates.h` | Reached only through `IOrchestrationRunner::decodeServingWindow`, which has a base body that returns a diagnostic and no caller |
| `PhysicalPagePool`: `closeReaders`, `registerRead`, `adoptShared`, `prepareCOW` and what only they use | Only tests, among them the recorded reader and sharing traces |

Each of these gets its first production caller in step 5, or is deleted in
step 8.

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

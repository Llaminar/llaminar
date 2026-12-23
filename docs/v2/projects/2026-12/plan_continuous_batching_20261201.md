# Continuous batching: plan and status

**Status as of `b10bf9693` (2026-12-01).** The code at that commit equals
`b9d38c866`; the commits after it change documents only. Whoever lands a step
updates this file in the same change and moves the pin.

- What the system must do: [design](design_continuous_batching_20261201.md).
- Why: [decision log](decisions_continuous_batching_20261201.md).
- This file: where the PR stands, what is left, in what order, who does it,
  and what gets deleted.

Every status line carries its evidence:

- **[source]** read in the code at the pinned commit by the docs writer;
- **[run]** executed by the docs writer, with the commit it ran at;
- **[reported]** stated by an implementer and not checked.

Nothing in this file is a qualification. Passing a step's "done when" is.

## 1. Where the PR stands

- The new system (session + page pool) serves **one case**: HTTP serving on
  one CPU participant with a dense model, MTP off and KV `fp32` or `q16_1`.
  `q16_1` is the CPU default, so a default dense CPU server already runs on
  it. [source]
- Every other case runs on one of two other paths, and the non-serving front
  ends use a fourth (§2). The PR therefore adds a system; it does not replace
  one yet. [source]
- Against develop the branch adds 81 source files and 25,809 lines under
  `src/v2` (36,108 lines under `tests`), over 283 commits, and deletes no
  file. [source]
- There is no CUDA or ROCm code for the pool. [source]
- Nothing has been run at the pinned commit by the docs writer. The last docs-writer
  run of the real-model suite was at `a099249e5`, before the page layout was
  redesigned: 11 of 14 tests passed and the three failures were the only
  end-to-end test of the pool, the only end-to-end test of suspension, and one
  ring-path prefix test. [run]
- Step 1 (flags) landed at `8306177b5`: no `--paged-kv-*` or `--serving-*`
  flag remains, `--parallel` replaces the serving flags, the pool reads the
  prefix-cache settings, and the storage, terminal-state, page/chunk and RAM
  default rules of design §13 are installed. The `device` storage default
  and the VRAM "all that is left" default are not (step 8 and step 5).
  Device-free Unit and focused preflight on the Mac ARM64 lane. [reported]
- The canonical test launcher cannot start on the PCAI host (§8), so complete
  Unit and preflight results need another host. [run], [reported]

## 2. Cases

"Path at the pin" is what `resolvePackedCPUServingRoute`,
`DeviceGraphOrchestrator::servingRowsUnsupportedReason` and
`ServerMode.cpp` select. [source]

| # | Case | Path at the pin |
|---|---|---|
| 1 | `serve`, one CPU participant, dense, MTP off, KV `fp32` or `q16_1` | **New:** session + page pool |
| 2 | as 1, KV `fp16`, `q8_1`, `tq4` or `tq` | Transitional: session + ring KV |
| 3 | `serve`, one CPU participant, hybrid model, prefix cache off | **New** for KV `fp32` and `q16_1` (step 4 slice H1): session + page pool for the attention layers, recurrent state in a request-owned bank. Other codecs: transitional, as case 2 |
| 4 | `serve`, one CPU participant, hybrid model, prefix cache on (the default) | **New** with MTP off, for KV `fp32` and `q16_1` (step 4 slice H2). Other codecs: old, serialized executor + ring KV |
| 5 | `serve`, MTP on (the default for a model with MTP heads) | Old for every real checkpoint (all are hybrid or Qwen4exp; prefix cache on, the default, also keeps it old). **New** (step 4 slice M1.a) only for an attention-only model with MTP heads, prefix cache off, KV `fp32`/`q16_1`: session + page pool with main and MTP-shifted page classes, speculative rounds per request. No supported model of that kind exists; its evidence model is a derived test GGUF |
| 6 | `serve`, routed experts (MoE), including Qwen4exp | **New** for `qwen35moe` (the registered MoE family besides Qwen4exp; it is hybrid) on one CPU participant without an ExpertOverlay plan, MTP off, prefix cache on or off, KV `fp32` and `q16_1` (step 4 slices E1 and H2): attention pages in the pool, recurrent state in the bank, every expert resident on the participant. Old: MTP on, other codecs, Qwen4exp, ExpertOverlay |
| 7 | `serve`, CUDA or ROCm, any model | Old |
| 8 | `serve`, more than one participant in a rank (TP, PP) | Old |
| 9 | `serve`, more than one MPI rank | Old |
| 10 | `oneshot`, single-shot chat | Scalar runner calls (`prefill`, `decodeStep`) + ring KV |
| 11 | Interactive chat, `benchmark` | `InferenceRunnerAdapter`: scalar calls, and for `benchmark` the fixed-cohort batch calls; ring KV |

On every "Old" row the server runs one request at a time, and asking for more
is refused at startup.

Target for every row: the new system, and the other paths deleted (design
§1.1, §1.2). A case is done when it meets design §15.

## 3. Flags: the pin against the decided surface

| Flag | At `8306177b5` (step 1) [reported] | Decided (design §13) |
|---|---|---|
| `--serving-resident-slots`, `--serving-queue-capacity`, `--serving-response-leases` | Removed; stale YAML keys refuse. `--parallel N` (default 1); 32 waiting, N + 32 response buffers, N + 34 HTTP workers. | Removed. One flag, `--parallel N` (default 1). The waiting limit of 32 and one response buffer per accepted request are code-owned. |
| `--paged-kv-pool-mode`, `-pool-cap-mb`, `-pool-cap-bytes` | Removed | Removed |
| `--paged-kv-host-tier`, `-host-cap-mb` | Removed | Removed |
| `--paged-kv-disk`, `-disk-cap-mb`, `-disk-dir`, `-disk-journal` | Removed; the pool uses `--prefix-cache-disk-*` and derives the index size | Removed; the pool uses `--prefix-cache-disk-*` and derives the index size |
| `--paged-kv-retention-ceiling` | Removed; a stale `paged_kv_tiers` YAML section refuses | Removed; client TTLs are not capped |
| Nine `--prefix-cache*` flags | The pool reads them on case 1 (budgets, directory, storage, on/off). The ring prefix cache stays off there. | Stay; the pool reads them |
| `--prefix-cache-storage` values | `device`, `ram`, `disk`, `tiered`; default still `tiered` (interim rule below); `disabled` refuses naming `--no-prefix-cache`. Ring runs keep `device`/`ram`/`tiered` as on develop and refuse `disk`. | `device`, `ram`, `disk`, `tiered`; default `device`; unsupported combinations refuse |
| `--prefix-cache-terminal-state` values | `on`, `off`; default `on`; `auto`/`always` refuse. Parsed only: the pool stores no terminal row and always recomputes the last prompt row (the `off` behaviour); the `on` consumer is step 2 item 3. | `on`, `off`; default `on` |
| Page and chunk size | Page is `--prefix-cache-block-size` (64), chunk is `--prefill-max-bucket-size` (512); a chunk that is not a whole number of pages refuses on case 1. `ServingGeometryConfig` removed. | Page size is `--prefix-cache-block-size`; prefill chunk is `--prefill-max-bucket-size`, a multiple of it. `ServingGeometryConfig` goes. |
| RAM budget default | 4096 MB, adapting on case 1 (grows to one full-context request, shrinks to what is admitted, reported at startup); an authored value is exact | 4096, adapting (§4.2) |
| VRAM budget default | 256 MB (ring) | All that is left (step 5) |

Until the default becomes `device` at cutover (step 8), the default stays
`tiered`. On case 1 that asks for a disk tier, which `q16_1` cannot use yet,
so the pool refuses at startup and names `--prefix-cache-storage ram`. This
interim rule was the docs writer's call at the operator's request. It ends with
step 3.3 or step 8, whichever lands first.

The rule is a state of the branch before the merge, not of the merged system.
Develop serves `q16_1` with a disk tier, so the merge rule (decision 23)
makes step 3.3 a prerequisite of the merge.

The lines in `OrchestrationRunner.cpp` that set `prefix_cache.enabled = false`
for case 1 are what keeps the old prefix cache from starting beside the pool.
The pool must be given the authored values while the old cache stays off
there.

## 4. Steps

Rules for every step:

- It replaces and deletes in one change (design §16). Its row in §5 goes away
  with it.
- README, help text and tests change in the same commits as the code.
- Its tests drive the production path. Each defect it fixes gets a focused
  regression that is registered in `ProductionTestPreflight`.
- New code and help text do not cite design section numbers. 96 lines in 39
  files under `src/v2` do today, nine of them in `--help` output. [source]

| Step | Delivers | Owner | State |
|---|---|---|---|
| 0 | These documents | Docs writer | Done |
| 1 | The decided flag surface on case 1 | Serving implementer (Mac) | Flags landed at `8306177b5`; open: the defaults named in §1 and the pool consumer of `--prefix-cache-terminal-state` (moved to step 2) [reported] |
| 2 | The pool correct on a real model, case 1 complete | Serving implementer (Mac) | Open |
| 3 | Every CPU codec on the pool; case 2 moves to it | Kernel and codec implementer (PCAI) | 3.1 in progress [reported] |
| 4 | MTP, hybrid, MoE and Qwen4exp state on the new system (CPU) | H2, H3: kernel and codec implementer (PCAI). M1, M2: M1 implementer (PCAI). MoE without Qwen4exp: MoE implementer (PCAI). Qwen4exp: unassigned. H1 was landed by batch-inference-eval before it became reviewer. [reported] | H1 landed (hybrid, prefix cache off, on the pool) [reported]; E1 landed (MoE, prefix cache and MTP off, on the pool) [reported]; M1.a landed (MTP rounds on the pool, attention-only models, prefix cache off; per-request verifier) [reported]; H2, H3, M1.b, M2 open |
| 5 | The pool on CUDA and ROCm | Drafted by the PCAI implementer; validated on hosts the operator provides | Not started |
| 6 | More than one participant, rank and host | Unassigned | Not started |
| 7 | `oneshot`, chat and `benchmark` on the session; response custody | Serving implementer (Mac) for HTTP custody; rest unassigned | Open |
| 8 | Cutover: the ledger emptied, defaults switched | Unassigned | Not started |
| 9 | Qualification and economy | Unassigned | Not started |

Owners are as the sessions reported them. "Unassigned" means nobody has been
named.

Implementation is reviewed and coordinated by batch-inference-eval (PCAI),
which no longer implements (decision 40). A review covers only what an
implementer has landed. The docs writer does not review implementation.

Three implementers work on the PCAI host in parallel (decision 41)
[reported]:

- Kernel and codec implementer: 3.1 → 3.1b → 3.2 and 3.3 → 3.4 → H2 and H3
  (after step 2 items 3, 4 and 6). It also drafts step 5.0.
- M1 implementer: slice M1, then M2.
- MoE implementer: MoE on CPU without Qwen4exp.

Slice 3.5 and Qwen4exp wait for the `qfn-megakernels` rebase (§4, "Merge
order and rebases"). Each new implementer sends its design to the coordinator
before it implements.

Order: 1 → 2 → 3 on CPU. Step 5.0 starts now, in parallel, because it can
still change the layout. Step 4 follows 2. Step 5.1 follows 5.0 and 2. Steps 6
and 7 follow 4 and 5. Step 8 is last before 9.

### Step 1: decided flag surface

- Remove all ten `--paged-kv-*` flags of §3 with their YAML keys, help, tests
  and README text, and the ceiling check in the HTTP handler. No aliases.
- The pool reads the prefix-cache budgets, directory, storage value and
  on/off switch with the meanings of design §4.2 and §4.3.
- `--prefix-cache-storage` takes `device`, `ram`, `disk`, `tiered`. `disabled`
  is refused with a pointer to `--no-prefix-cache`. A combination the pool
  cannot provide is refused at startup. Nothing is added to the ring path.
- `--parallel N` replaces the three `--serving-*` flags, with their YAML keys,
  help, tests and README text, and the "all three or none" validator rule. No
  aliases. Besides the N running requests the server holds 32 that wait or
  are still being delivered, and answers 503 beyond that (design §3).
- `--prefix-cache-terminal-state` takes `on` and `off`; `auto` and `always`
  are refused with a pointer to the new values.
- The page size is `--prefix-cache-block-size` and the prefill chunk is
  `--prefill-max-bucket-size`; a chunk that is not a multiple of the page is
  refused. `ServingGeometryConfig` and its code-only defaults go.
- The RAM default adapts as in design §4.2: without the flag the CPU pool is
  at least what one full-context request needs and at most what the machine
  admits, and startup reports it. An explicit value stays exact or refused.
- The interim rule of §3.

Done when the flags at head equal design §13 except for the default, every
pool test sets the storage value (and a fresh directory when disk is on)
explicitly, and one device-free test covers the interim refusal.

### Step 2: the pool correct on a real model

1. **One gate first.** A real-model test of the composed path as in design
   §15 item 3, on a model with at least 24 layers, registered, and kept failing
   visibly until it passes. Component tests against fixtures sized to pass are
   not this gate. The docs writer's runs up to `a099249e5` found every end-to-end
   test of the pool failing while its component tests passed. [run]
2. **Layout (design §5.1–5.3).** One frame per page for all layers of the
   participant and role, sized from the codec layout; append-only page lists;
   64-bit serials. The table source states that serials are 64-bit and no
   compatibility shim remains. [source] The rest is not checked.
3. **Prefix index (design §7.1–7.5).** One index with block ancestry, reuse
   between requests including a request still running, TTLs from the request,
   `cached_tokens` in the response, and the terminal-state rule of design §7.2
   (`on`: a full hit samples its first token without a terminal forward;
   `off`: no stored terminal row), moved here from step 1. At the pin [source]:
   - the HTTP lane builds the session request without the cache fields
     (`ServingBatchDriver.h:595`), so no client TTL reaches the session;
   - nothing reads `prompt_cache_options`;
   - retention is three ranked classes on a clock that counts cache
     operations, so `24h` is 86,400 operations (`RetentionOwner.cpp`);
   - a TTL is renewed only by a restore from disk
     (`PooledKVPrefixFlow.cpp:1134`), not by a hit on a prefix in memory;
   - a prefix is reused only between requests with the same
     `prompt_cache_key` (`PooledServingSlotOwner.cpp`);
   - no code reports `cached_tokens`.
4. **Disk store (design §7.6).** §6 items D1–D5, one subdirectory per
   compatible combination that is shared under a lock, entries that survive a
   restart, and no disk I/O on the inference thread.
   State on this branch: item 3 is done (TTL, sharing across keys,
   `cached_tokens`), and D1–D5 are closed. `PooledPrefixStore` is one file of
   page-sized slots per server. Its worker thread does all reads and writes,
   directly between frames and the file. `PooledPrefixCache` owns the index,
   the release order (exactly the missing pages, last page first, shared pages
   once) and both directions of movement; a request that needs the disk waits
   in its seat while the others run. Entries survive a restart. One part is
   open: servers with one identity use one subdirectory but do not see each
   other's entries.
5. **Pressure (design §9).** The completion plan decides admission, and
   pressure ends in a wait or a refusal. At the pin the plan-based admission
   calls (`tryAdmitWithWitness`, `extendWithWitness`) are not reached from
   serving (§5). [source]
6. **Suspension (design §8.6)** reachable from serving. At the pin
   `suspendServingRequest` and `restoreServingRequest` are defined on the
   runner and nothing calls them. [source]
7. **Queue.** The session lets only as many requests wait as it runs
   (`OrchestrationRunner.cpp:27022` and the comment above it), not the 32 of
   design §3. [source] At `227ab5930`, with that wiring and one running
   request, the session accepted two requests and refused the third, while
   the HTTP layer admits 32 as develop does. [run], at session level

Done when the gate of item 1 passes with first-logit and decision equality
against a cold run, the pool and its metadata are priced at equal useful KV
capacity without raising a budget to fit the test, and case 1 meets design
§15.

### Step 3: every CPU codec on the pool

| Slice | Content | State |
|---|---|---|
| 3.1 | CPU attention reads each KV block once per KV head or token row, byte-identical for every codec, on contiguous and paged operands | In progress, not pushed [reported] |
| 3.1b | Fixed arithmetic order in the CPU attention and codec kernels this PR rewrites (design §6.3, decision 38). One change to develop's attention bytes, with KLD and throughput evidence against develop; the `noinline` remedies of 3.1 that only guarded compiler choices go. Before 3.2. | Open |
| 3.2 | `fp16`: page layout, view, append, native 16-bit attention, archive section, disk, prefix attach, partial tail, copy on write, rollback | Open |
| 3.3 | `q16_1` on disk: archive section, put, import, restore. Ends the interim refusal of §3. | Open |
| 3.4 | Codecs with a request basis (design §6.4): `q8_1`, then `tq4` and `tq`. Basis record, layout, append, attention, copy on write, archive, restore. | Open |
| 3.5 | Model-defined histories of Qwen4exp as their own page classes | Open; needed by step 4 |

A slice is done when, on a real model, the pooled first logits of its codec
equal the first logits of the same codec on the ring, a codec mismatch is
refused at attach, import and restore, and nothing transcodes.

Notes for 3.4 and 3.5, from the code at the pin [source]:

- The basis of an anchored codec is the first serial key of the request per
  layer and head (`CPURingKVCacheAnchored.inl`,
  `KVKeyBasisScope::RequestFirstSerialKey`). A page-local mean, or a new basis
  for a new page, would change the encoded keys. `KVNativeStorageLayout`
  already separates page bytes from basis bytes (`pagePayload`,
  `archivePayload`).
- Qwen4exp keeps persistent indexer pools and separately committed partial
  raw keys beside its K and V (`QwenSparseAttention.h`). Paging K and V alone
  would leave a full-context history unaccounted.

When 3.2 and 3.4 are done, case 2 runs on the pool. Case 3 moves with step 4.
The ring-backed session rows are deleted when both have moved (§5).

`q16_1` gets no new features. The 4-token multi-block path and FP32-query
arithmetic are dropped.

### Step 4: request state the pool case does not have

- MTP: main and shifted page roles, tentative pages, per-request learner and
  depth, grouped verification byte-identical to serial rows.
- Hybrid models: recurrent snapshots owned by the request, checkpoints at
  prefix boundaries, prefix caching on.
- Routed experts: expert placement stays instance state and is never restored
  from a request or a prefix.
- Qwen4exp: its page classes from 3.5.
- The shifted MTP role follows the model's convention
  (`MTPShiftedCacheOrigin`: successor pairs, or visible-zero for Qwen4exp).

| Slice | Content | State |
|---|---|---|
| H1 | Hybrid model on the pool with prefix cache off: the pool holds the attention layers, `CPUServingRecurrentStateBank` holds each seat's recurrent state (priced as the `RecurrentLiveState` line, zeroed when a seat retires), the graph reads recurrent state through `IGDNLiveStateSource`. Prefix cache on keeps the ring with a reason. | Landed. External-MPI diagnostic passes (plain `mpirun`, Integration build on PCAI, §8) of the model cases behind `V2_Integration_PooledHybridContinuousBatchingE2E` on Qwen3.5-4B, `fp32` and `q16_1`: pooled owner observed, grouped bytes and C reusing B's seat while A lives equal each request alone and the ring session rows. The canonical registration has not been run. Model-free regression of the corrected pooled attention row extent: `V2_Integration_PooledSnapshotDecoderLiveRows` [reported] |
| H2 | Hybrid prefix reuse (case 4): recurrent and terminal checkpoints at page boundaries as typed sections of the pool's archive record. `PooledRecurrentCheckpointBank` holds immutable complete-seat images in one slab on the `PrefixHostTier` line, inside the RAM budget (at most a quarter). Boundaries are those of the ring route: the page-aligned tail, sparse frontiers from 4096 tokens, and the prompt end. A hit restores pages and state from one record at one boundary; images are optional, so pressure shortens reuse and never fails a request. | Landed for MTP off, `fp32` and `q16_1`. Qwen3.5-4B-Q8_0 and Qwen3.5-35B-A3B-UD-IQ2_XXS on ARM64: shared, extended, changed and repeated prompts, concurrent duplicates, and disk demotion and return give the tokens and logit digests of each request alone; the RAM cases also equal the pool with the prefix cache off. This needed one kernel fix: the narrow FP32 GDN alpha/beta projections switched to another reduction order above 64 rows, so hybrid output depended on where a prompt was split. Narrow transposed projections now keep one row order at every width. Not measured: x86, native NUMA, and models whose wide projections stay floating point (their split invariance is not proved). |
| H3 | Suspension carries the recurrent snapshot | Open; needs step 2 item 6 |
| M1 | MTP on the session, dense models: main and shifted page roles, tentative pages, grouped verification byte-identical to serial rows. Owner: M1 implementer (PCAI). Closes no case by itself: no attention-only model with MTP heads exists, so its evidence model is a test artifact, an attention-only GGUF derived from ggml-org Qwen3.5-0.8B-Q8_0 (its 6 attention blocks and its MTP block). [reported] | M1.a landed: `PagedKVPageRole` {Main, Shifted}, one pool instance per role (two priced KVCache contributions, budget split so the shifted pool never has fewer frames), seats of both roles opened and retired together; `PooledKVBlockForward::commit(visible_rows)` publishes only accepted verifier rows and a `SpeculationScope` withdraws the draft chain without a copy (pool: `commitVisible`, `returnUnassigned`); session MTP window (`ServingMTPWindow.cpp`): per-request law (greedy / authored seed serial-equivalent / unseeded rejection), depth learner, serial decide per verifier row, settle. Route: MTP + attention-only + prefix off selects the pool; MTP + prefix (the default) and MTP + hybrid keep the old path. Gaps: (1) economy, maxim 21: one verifier forward per request, not one grouped ragged forward (M1.b, after the codec owner's ragged pooled entry); (2) the completion plan sees main rows only until the per-role `PooledStepDemand` lands (shifted demand covered only by the shifted pool's sizing); (3) the unseeded rejection law has no distribution check; (4) the evidence model is a derived test model, not a supported case; (5) `IInferenceRunner::servingMTPExecutor` is a default-bodied virtual (ledgered, §5). The terminal-state setting is inert on this route (prefix reuse off stores no terminal row); its refusal question returns with MTP + prefix (H2, M2). External-MPI diagnostic passes (plain `mpirun`, Integration build on PCAI, §8) of the model cases behind `V2_Integration_PooledMTPContinuousBatchingE2E` on the derived model, `fp32` (fixed depth 3) and `q16_1` (dynamic learner): MTP rounds observed (PerfStats `serving.mtp_rounds`, `mtp.pooled_serving_verifier_rows`), tokens and decision-logit digests of greedy and authored-seed requests equal each request alone, grouped with seat reuse, and MTP off. Acceptance on the derived model is low (its GDN blocks are removed), which these oracles do not depend on. Regression of the pooled dense and hybrid cases passes on the same binary. The canonical registration has not been run [reported] |
| M2 | MTP with hybrid models (the Qwen3.5 default). Owner: M1 implementer (PCAI), after M1. This is the real-checkpoint gate for case 5; MTP graphs exist only for Qwen3.5, whose checkpoints are all hybrid, and Qwen4exp. The smallest real checkpoint with MTP heads is ggml-org Qwen3.5-0.8B-GGUF; the local Unsloth Qwen3.5-4B-Q8_0 has none, its converter dropped them. [reported] | Open; needs H1 and M1 |
| E1 | Routed experts (MoE) on the pool: `qwen35moe` on one CPU participant without an ExpertOverlay plan, prefix cache and MTP off, KV `fp32` and `q16_1`. Owner: MoE implementer (PCAI). `qwen35moe` is hybrid, so this is H1 plus the routed FFN: prefix cache on waits for H2, MTP for M1 and M2. A request carries no MoE state; placement is instance state, and one participant holds every expert, so no replica is chosen and nothing moves. The test calls `maybeApplyMoERebalance` after each step as the HTTP driver does. That proves only that maintenance is inert on one participant. Dynamic residency under concurrent requests is step 6, with open design questions Q2–Q4. Grouped decode rows use the CPU decode-equivalent expert route: the router is finalized per row and each row's top-k routes are combined in order, so the rows a completion-plan step holds do not change the bytes of the rows that run. Each routed row runs the serial decode GEMV chunks (economy gap, not profiled). The ring session rows still refuse MoE. | Landed. External-MPI diagnostic passes (plain `mpirun`, Integration build on PCAI, §8) of `V2_Integration_PooledMoEContinuousBatchingE2E`, `fp32` and `q16_1`, on a test model derived from Qwen3.5-35B-A3B-UD-IQ2_XXS: its first 8 blocks (6 GDN, 2 full attention), all 256 experts with top-8, raw bytes, by a deterministic script kept with the evidence. Pooled owner observed. Solo, grouped at four seats and C reusing B's seat while A lives give equal tokens and logit digests, and greedy tokens equal the scalar ring path. Grouped A, B, D took 3.0 s (`fp32`) and 0.8 s (`q16_1`) against 4.8 s and 3.1 s alone in sequence (24 tokens, Integration build, shared host, indicative only). The real 35B checkpoint is unqualified: it does not load in PCAI's 32 GiB memory cgroup (killed during weight preparation, peak over 3x the 9.9 GB file, while admission reported that it fits, because admission reads host RAM and not the cgroup). It stays the outstanding real-checkpoint gate on a host with more memory. The canonical registration has not been run. [reported] |

Done when cases 4–6 on CPU meet design §15 and their old path is no longer
selected.

### Step 5: the pool on CUDA and ROCm

- **5.0 Feasibility on both vendors (design §10.4).** This comes before more
  layout is built on CPU. The CPU layout is already four layers deep (pool,
  table, binding, prefix flow) without it.
- **5.1** Device-owned pool, tables and grants; paged append and attention for
  `fp32`, `fp16`, `q8_1`, `tq4` and `tq`; captured serving with output
  windows; the clarifying sentence on the host boundary in `AGENTS.md` and
  the architecture instruction, and a source check for the closed list of
  exchanges (design §10.1).
- **5.2** Tiers under a GPU: GPU memory → RAM → disk through
  `TransferEngine`, and suspension.
- **5.3** Hybrid, MTP and MoE on GPU.
- **5.4** Unified memory (design §4.5): observe the physical memory domain and
  omit the RAM tier there. The previous design note on this found no such
  observation in the tree and needs a unified-memory host. [reported]

The PCAI host has no CUDA or ROCm compiler and no root access. [run] Code
drafted there cannot be compiled there today; compiling needs user-space SDKs
or another host. Running needs the CUDA and ROCm hosts the operator will
provide.

Done when case 7 meets design §15 on both vendors, including all shipping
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
  different measurements; a comparison uses the develop binary as its control.
- Response custody by design §12: bounded intake before parsing, and the lease
  held until the last writer is done. At `227ab5930` the body was parsed
  before the lease was taken, and the lease was released while a write could
  still be blocked. [source], not rechecked at the pin.

### Step 8: cutover

- Delete what is left in §5.
- Default `--prefix-cache-storage device`.
- `README.md`, help, `.github/instructions/llaminar-v2-architecture.instructions.md`
  and `AGENTS.md` describe the one installed system.
- A source-policy test lists the deleted files and symbols and checks that
  every production file this work added has a caller outside the tests.

Done when §5 is empty and the complete Unit suite and the complete
`ProductionTestPreflight` label pass on both CPU ISAs and both GPU vendors.

### Step 9: qualification and economy

Design §15, then the ordinary PR and release gates in `AGENTS.md`.

Two items from the previous plan carry over:

- PR #73 (open) raises the prefix-cache version to fence archives written
  before its change. This PR uses one prefix and archive compatibility
  identity agreed with #73, and raises the shared version only if its own
  semantics are incompatible with that identity.
- Restored pages equal a cold prefill only if the code that produces K and V
  gives the same bytes whatever the chunking. That has to be verified for
  every producer.

Optional and not a merge gate: reuse of a generated answer's KV as a prefix
(design §7.2). A backend and codec gets it once a test shows that generation
and a prompt pass write identical KV. At the pin the pool truncates to the
prompt before it retains a prefix (`PooledServingSlotOwner.cpp`), and develop
harvests prefixes only during prefill. [source]

After the merge, and not as a gate for it: the production evaluation that may
change the `auto` KV codec per platform (design §6.2). It measures each
candidate codec with Release builds and real models on every CPU ISA, CUDA and
ROCm architecture and topology class, and reports throughput, time to first
token, tail latency, capacity, tier-move cost and first-logit/KLD.

### Coming: DeepSeek-V4

PR #71 (draft, `feat/deepseek-v4-flash-vision`, 497 commits ahead of develop
at `875931aac`) adds DeepSeek-V4 with its own attention state. Design §6.6
gives the rules it has to meet on the new system. At that commit [source]:

- CPU and CUDA kernels; no ROCm.
- One request per graph; no prefix-cache archive; MTP refused; routed experts.
- State in model-owned banks sized for the full context: a raw window ring,
  compressor state, compressed pools (one row per 4 and per 128 tokens) and an
  MXFP4 indexer pool. Only the pools grow with the context.

This PR merges after #71 (decision 39). DeepSeek-V4 is then a case on
develop, so it has to run on the new system before this PR merges (decision
23), under design §6.6. It is not yet a row of §2 and has no owner. #71 is
redone on `qfn-megakernels` first, so the facts above are re-read when that
is done.

### Merge order and rebases

The operator's intended order (decision 39) is:

1. `feat/native-quantised-file-density-storage` (PR #73)
2. `qfn-megakernels` (no PR yet)
3. `feat/deepseek-v4-flash-vision` (PR #71), redone on `qfn-megakernels`
4. this PR

This PR is rebased after each of them. The steps of §4 do not change; "works
on develop" (decision 23) means develop as it is when this PR merges. What
the first two bring, read from diffs against this branch at `31fe53c60` and
`de3c12083`, with no trial rebase [source]:

- **Two files are split.** `qfn-megakernels` splits
  `DeviceGraphOrchestrator.cpp` into 19 files and `OrchestrationRunner.cpp`
  into 7. This PR changes them by +749/−30 and +871/−230 lines, and those
  edits are placed by hand in the new files. Until then, new serving code
  goes into this PR's own files and edits in those two stay thin.
- **The ring KV cache grows.** `qfn-megakernels` adds three things to the
  ring caches, which this PR deletes. Each has to exist on the pool after
  that rebase; they are entries of §5 from then on.
  - *FP32 to FP16 conversion on append moves into the cache.*
    `KVCacheAppendStage` loses its two conversion paths and their scratch
    tensors; `CPURingKVCache::appendConvertedFP16` converts straight into the
    ring slots, for ordinary and for grouped-verifier appends (including
    head-major verifier input). The pool's `fp16` append (slice 3.2) converts
    straight into page rows in the same way and takes both geometries.
  - *Fused GPU kernels advance the KV metadata themselves.*
    `IKVCache::mutableDeviceCachedTokenCountPtr` and
    `mutableDeviceRingHeadPtr` hand the device-side count and ring head to
    the retained Qwen4exp attention stages on CUDA and ROCm, which append KV
    and advance both inside one kernel. The GPU pool (step 5.1) needs the
    equivalent: a kernel that appends also advances the request's
    device-owned row count. There is no ring head on the pool.
  - *The `q8_1` anchored append is safe inside an OpenMP team.* The basis
    capture and the cursor update run once (`OMP_SINGLE`). The request-basis
    append of slice 3.4 keeps that property.
- **Qwen4exp sparse attention on CPU is reworked** (about 1,170 lines in
  three files). Slice 3.5 and the Qwen4exp part of step 4 build on it and
  wait for that rebase.
- **`KVCacheAppendStage.cpp` and `ForwardExecutionEngine.cpp`** are rewritten
  or cut on `qfn-megakernels` where this PR also edits them.
- **PR #73** shares 27 changed files with this PR, among them the two large
  files, `AttentionComputeStage.h` and the memory planning inputs. It raises
  the prefix-cache version in `PrefixCacheFingerprint.cpp`; this PR takes
  that version as its base and raises it again with decision 38.
- **A size rule.** `qfn-megakernels` limits source files under `src/v2` to
  7,000 lines. The largest file this PR adds has 1,190.

## 5. Deletion ledger

All rows are at the pin. [source]

Old system:

| Piece | Still used by | Deleted in |
|---|---|---|
| `SerializedInferenceExecutor` (742 lines; 188 on develop) | Cases 4–9 | 8 |
| `prefill`, `decodeStep`, `forceDecodeToken` as a request path | `ChatCompletionHandler` on the old path, `CompletionMode`, `SingleShotChatMode`, `InferenceRunnerAdapter` | 7, 8 |
| `prefillBatch`, `decodeStepBatch`, and the flags that size them, `--batch-size` and `--mtp-max-request-batch` | `InferenceRunnerAdapter` (`benchmark`), planners, MTP request-batch scheduler | 7 |
| Ring KV caches: `kernels/cpu/*RingKVCache*`, `kernels/cuda/kvcache/*`, `kernels/rocm/kvcache/*` | Every case but 1 | 3 and 4 for CPU serving, 5 for GPU, 8 for the rest |
| Prefix storage that owns copies: `RamPrefixStorageBackend`, `DeviceHotPrefixStorageBackend`, `DiskPrefixStorageBackend`, `PrefixHostArena`, and copy-per-hit restore | Every case but 1 | 8. The index contract stays (design §7.1). |

Added by this PR as a transition:

| Piece | Still used by | Deleted in |
|---|---|---|
| Ring-backed session rows (`request_kv_slots` in 12 files, `restoreServingRowPrefix` and its siblings) | Case 2, and case 3 with codecs other than `fp32`/`q16_1` | 3 and 4 |
| Choosing between pool and ring (`PackedCPUServingSelection.h`) and the branches that follow it in `DeviceGraphOrchestrator.cpp`, `QwenGraphBase.cpp`, `AttentionComputeStage.cpp`, `OrchestrationRunner.cpp` | Case 1 against the rest | 8 |
| 34 virtuals added to `IInferenceRunner` and `IOrchestrationRunner`, only one of them pure, so that old implementers compile unchanged (step 4 M1.a added `IInferenceRunner::servingMTPExecutor`, ledgered with the pooled runner hooks: gone by the step 2 exit) | Old implementers | 8 |
| `PagedKVTierConfig` and the ten `--paged-kv-*` flags of §3 | Parser, planner, HTTP handler | 1 |
| Default-bodied hooks of `IServingRowExecutor` (`pooledConfigured`, `pooledAdmit`, `pooledDemote`, `servingRowError`, `exportSlotKV`, `importSlotKV`, `resumedSlotKVLength`) and `IServingTraceRecorder` (`suspended`, `restored`); the four completion-plan hooks are already pure | Executors written before the pool hooks | 2, made pure as items 3 and 6 touch them |

Added by this PR and used by no production code:

| Piece | Evidence |
|---|---|
| `AdmissionPressureGate.*`, `ServingWindowDecodeBridge.h`, `CPUFP32PagedKVAppend.h`, `AllResourceCompletionWitness.*`, `PageTableAdmission.*` (677 lines) | No production file includes them, directly or through each other |
| `ServingWindowDecode.h` (1,033 lines), `WindowGrant.h`, `RequestIntrinsicCoordinates.h` | Reached only through `IOrchestrationRunner::decodeServingWindow`, which has a base body that returns a diagnostic and no caller |
| `suspendServingRequest`, `restoreServingRequest` | Defined on the runner; no call site |
| `tryAdmitWithWitness` | Called only from `PageTableAdmission.cpp`, which nothing uses |
| `extendWithWitness`, `tryAdmitTogether`, `closeReaders`, `ServingSession::setPressureProbe` | No call site |
| `PagedKVArchive.*`, `PagedKVSection.h`, `CPUFP32PagedKVTable::Update::attachArchivedPrefix`, `PooledKVBlockForward::exportLayer`/`importPrefix` | Only tests, since `PooledPrefixStore` moves page bytes |
| `EffectiveUseOrdering.*` and the table's `touchEffectiveUse` family | Written by every prefix attach, read by nothing |

Each of these gets its first production caller in the step that needs it, or
is deleted now and returns with that caller. The check was by include and by
name; the source-policy test of step 8 makes it exact.

Code that assumes one KV partition per request, and therefore changes when
its case moves to the pool:

| Area | Files | What changes |
|---|---|---|
| Memory pricing | `planning/KVCacheMemoryEstimator.cpp`, `RankMemoryPlanInputs.cpp`, `MoEOverlayMemoryPlanInputs.cpp`, `ActivationMemoryEstimator.cpp` | KV priced as requests × context becomes a pool per participant and page class |
| KV interface | `kernels/IKVCache.h`, `kernels/IHybridKVCache.h` | A sequence index that yields contiguous or ring storage becomes typed page views |
| CPU attention | `kernels/cpu/attention/CPUFlashAttentionKernelT.*`, `CPUFlashAttentionAQ8.inl`, `CPUTQAttentionOperands.h`, `CPUQwenSparseAttention.cpp` | Operands are read through pages, with the same arithmetic order |
| GPU attention and KV | `kernels/cuda/attention/`, `kernels/rocm/attention/`, `kernels/cuda/kvcache/`, `kernels/rocm/kvcache/` | Device-owned pool and tables; kernels with page indirection |
| Stages | `KVCacheAppendStage.*`, `AttentionComputeStage.*` | A row maps to a request and its published view, not to a cache sequence |
| Graph builders | `models/qwen/QwenGraphBase.*`, `models/qwen35/Qwen35Graph.cpp`, `models/qwen4exp/Qwen4ExpPredictorGraph.cpp` | They declare borrowed views; they do not thread sequence indices or allocate |
| Orchestrators | `DeviceGraphOrchestrator.cpp`, `RankOrchestrator.*`, the MPI and global owners | Cache creation, prefix restore and harvest, and speculative ownership move to the pool and the index |
| MTP | `execution/mtp/` | Main and shifted cache sequences become page roles |
| Movement | `transfer/TransferEngine.*` | Moves take a source lease and an exclusive destination lease |

## 6. Known defects

Pool disk store, at `b10bf9693`. Probe: the real store sources compiled alone;
it exercised construction, `retire` and `retireAll`, not `put` or `get`.

| # | Defect | Evidence |
|---|---|---|
| D1 | `retireAll()` leaves extent files with a layer suffix on disk. It rebuilds the key without layer and part, so the path is wrong, and a missing file counts as removed. Every production `put` passes a layer, and teardown calls `retireAll()`. | [run] |
| D2 | Startup does not recognise file names with a layer suffix, so such files are neither counted against the quota nor removed. With D1, disk use grows across runs. | [run] |
| D3 | The store's unit tests use only names without a layer. | [source] |
| D4 | The directory must already exist. The old cache creates its directory. | [run] |
| D5 | File names carry no model identity, and no subdirectory separates models or codecs. Fixing D1 and D2 alone would let two servers on one directory delete each other's files. | [source] |

Found before the page layout was redesigned and not run since. The gate of
step 2 is their recheck.

| Defect | Found at |
|---|---|
| A cache hit restored more rows than the prompt, fed the last prompt token twice, or threw, depending on prompt length | `227ab5930`, `a099249e5` [run] |
| Under pool pressure a request died with an exception while frames were free | `227ab5930`, `a099249e5` [run] |
| Page metadata larger than the KV it described | `a099249e5` [run] |
| A prefill chunk containing a full page failed on a model with more than one layer | `a099249e5` [run] |
| Serving forwards are not cached; the graph is rebuilt every step | `227ab5930` [source] |
| Paged attention 4–32% slower than contiguous for decode; grouped decode runs the single-request kernel in a loop | `227ab5930` [run], shared host, indicative only |
| Suspension read a row after erasing it | `a099249e5` [source] |

## 7. Working rules

- **Who edits what.** The design and the decision log have one writer, the
  docs writer; everyone else sends what should change. In this plan, the owner of
  a step updates the state of that step and the affected rows of §1, §2, §3,
  §5 and §6 in the change that lands it, and moves the pin. Changes to the
  steps themselves go through the writer.
- **Evidence is named.** Registration is not execution. A component test is
  not an end-to-end result. A result on one backend says nothing about
  another. What could not be run is reported as unqualified. A result names
  the exact source, build, binary and host it came from.
- **Review of every change** checks, besides correctness: it substitutes
  rather than adds; no legacy or compatibility retention inside new modules;
  no default-bodied virtual or injection setter to keep old code compiling; no
  configuration value that selects an implementation; no production branch
  that only a test takes.
- **Decisions** go to the operator and then into the decision log. A design
  question is not settled in a code comment.

## 8. Hosts

| Host | Use | Limits |
|---|---|---|
| PCAI pod (x86, AVX-512, 32 CPUs, 32 GiB) | Docs writer; kernel and codec implementer | No GPU and no GPU toolchain. Kernel 4.18 has no `pidfd_open`, so the canonical MPI session owner and CTest launcher cannot start; runs through plain `mpirun` are diagnostics. [run] |
| Mac (arm64, Docker) | Serving implementer | No GPU [reported] |
| CUDA host, ROCm host | Step 5 validation | To be provided by the operator |
| CI runners | Unit, host preflight and hardware-qualified preflight | The PR is a draft, and draft PRs skip the PR jobs |

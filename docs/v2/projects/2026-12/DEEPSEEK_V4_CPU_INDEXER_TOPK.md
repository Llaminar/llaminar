# D4: byte-exact faster forms of the CPU indexer top-k (test-only)

TEST-MODEL CAVEAT FIRST: everything here is measured on the 6-layer TEST model
`dsv4-real-first6.gguf` (the first 6 real layers plus the real embedding and
head, sliced from the released split GGUF by
`scripts/deepseek4/slice_gguf_layers.py`; 24,379,339,840 bytes, SHA-256
`9f1959f5...1bbb6`). Its logits and its timings are NOT the released model's.
The benchmark runs on synthetic QAT-rounded data, not engine traffic: no engine
run was made in this milestone. Only synthetic indexer top-k calls are timed.

Question: how much faster can `CPUDeepSeekV4Kernels::indexerTopK`
(`src/v2/kernels/cpu/deepseek4/CPUDeepSeekV4Kernels.cpp:534-585`) produce the
SAME bytes? D1 showed this stage is the only decode stage that grows with
context (3.35 ms/token at 882 tokens = 3.7 %, 20.80 ms/token at 6,467 =
18.7 %) and that at decode it runs on ONE thread while 31 wait
(`forTasks(rows)`: 1 row = 1 task, :545). Everything below is a test-only
benchmark (`tests/v2/performance/kernels/cpu/deepseek4/Perf__DSV4IndexerTopKByteExactCandidates.cpp`,
target `v2_perf_dsv4_indexer_topk_candidates`); nothing under `src/` changed,
nothing is selected in production, no dispatch or default changes.

## Format and shapes

Real model format, taken from the test-model GGUF metadata and the graph
(commits: HEAD of this milestone):
- heads = 64 (`deepseek4.attention.indexer.head_count`, DeepSeekV4Config.cpp:125)
- headDim = 128 (`deepseek4.attention.indexer.key_length`, DeepSeekV4Config.cpp:126)
- topK = 512 (`deepseek4.attention.indexer.top_k`, DeepSeekV4Config.cpp:127)
- ratio = 4 (DeepSeekV4Graph.cpp:953), poolRows = ceil(context/4)
  (DeepSeekV4BufferLayout.cpp:166)
- key record = PackedIndexerKeyFormat{128}: 64 E2M1 nibbles + 4 E8M0 scale
  bytes, 68 bytes (DeepSeekV4KVFormat.h:87-108)
- weightScale = 1/sqrt(128*64) (DeepSeekV4Graph.cpp:952)
Queries are QAT'd through `qat::apply(HadamardFP4)` and pool entries through
`qat::hadamard` + `qat::packIndexerKey` — exactly the production indexer path
(`DeepSeekV4Graph.cpp:946`; `CPUDeepSeekV4Kernels.cpp:466-468`).

Per row production does: visible = min((position+1)/ratio, poolRows); for each
visible block decode key+scales, then score = sum over heads (ascending) of
`indexerAccumulate(score, dot_h, w_h, weightScale)`, dot_h = sum over 32-element
blocks (ascending) of `fmaRn(partial, scale_j, dot)`, partial = sum over the 32
elements (ascending) of `fmaRn(q, key, partial)` — exactly `qat::indexerDot`'s
order; then `partial_sort` (score desc, block asc) and republish ascending with
-1 padding (keep = min(topK, visible)).

Benchmark cases: decode = 1 row at position 4*visible-1 with 221 / 1,617 /
8,192 / 32,768 / 262,144 visible blocks (contexts of about 0.9k / 6.5k / 32k /
131k / 1M tokens at ratio 4); prefill = 882 and 6,467 contiguous rows from
position 0; the two decode sizes 1,617 and 32,768 also at 1 and 8 threads.
Equality set: rows {1,2,5,17,130} x last-row visible {1,3,221,1617,8192} x
threads {1,8,32} plus the two prefill shapes, all candidates, scores AND
selected ids compared over the full buffers plus guard words.

Data: finite by construction and certified by the test — the production score
output is censused and the test fails unless >= 99 % of the published score
words are finite and non-zero and (with >= 2 words) not all equal. Measured
100.00 % everywhere (144 census lines across the full equality,
null-scores and boundary sets, e.g. `CENSUS prod case=prefill6467 ...
words=5226144 finite_nonzero=5226144 (100.00 %) zero=0 inf=0 nan=0
distinct>=2=yes`). A separate case forces exactly equal scores (identical pool
records) to exercise the tie-break `(score desc, block asc)`, ties across the
top-k boundary (visible > topK) and visible < topK (the -1 padding) over the
same matrix.

## Results (best of 5, ms; every timed row memcmp-verified against production,
printed as real yes/no; all "yes")

Decode, 32 threads, 1 row:

| case | visible | prod | T1 | ratio | T2 | ratio | T3 | ratio |
|---|---|---|---|---|---|---|---|---|
| decode-v221 | 221 | 1.425 | 0.116 | 12.3x | 1.439 | 0.99x | 0.452 | 3.2x |
| decode-v1617 | 1617 | 8.658 | 0.651 | 13.3x | 9.754 | 0.89x | 3.279 | 2.6x |
| decode-v8192 | 8192 | 36.032 | 2.819 | 12.8x | 40.510 | 0.89x | 13.080 | 2.8x |
| decode-v32768 | 32768 | 138.594 | 10.674 | 13.0x | 150.752 | 0.92x | 45.818 | 3.0x |
| decode-v262144 | 262144 | 1134.956 | 78.040 | 14.5x | 1259.240 | 0.90x | 364.527 | 3.1x |

Decode at 1 and 8 threads:

| case | threads | prod | T1 | ratio | T2 | ratio | T3 | ratio |
|---|---|---|---|---|---|---|---|---|
| decode-v1617 | 1 | 6.722 | 7.185 | 0.94x | 7.224 | 0.93x | 2.186 | 3.1x |
| decode-v1617 | 8 | 7.422 | 2.084 | 3.6x | 10.551 | 0.70x | 3.186 | 2.3x |
| decode-v32768 | 1 | 136.531 | 145.278 | 0.94x | 145.323 | 0.94x | 42.063 | 3.2x |
| decode-v32768 | 8 | 136.089 | 20.067 | 6.8x | 146.691 | 0.93x | 43.166 | 3.2x |

Prefill, 32 threads, rows from position 0:

| case | rows | prod | T1 | ratio | T2 | ratio | T3 | ratio |
|---|---|---|---|---|---|---|---|---|
| prefill-882 | 882 | 31.402 | 34.561 | 0.91x | 28.453 | 1.10x | 12.170 | 2.6x |
| prefill-6467 | 6467 | 1701.671 | 1842.090 | 0.92x | 1445.211 | 1.18x | 581.729 | 2.9x |

Spread (max-min) per row is in the receipts; the largest relative spreads are
the 8-thread and 32-thread pod-disturbance cases (up to 51.2 ms on T2
decode-v32768-32t) — best used, as in M7.

Interpretation per candidate, with production's structure:
- T1 (share the pool-block loop over the team when rows < threads): the big
  decode win, 12.3-14.5x at 32 threads, 3.6-6.8x at 8, no win at 1 thread
  (0.94x: the fallback row-parallel branch is production's own shape plus
  per-thread indexing). At prefill rows >= threads it falls back to row
  distribution and is slightly slower (0.91x at 882, 0.92x at 6,467).
- T2 (decode each pool key once per call instead of once per row): a pure
  hoist; it only helps when rows > 1 (prefill 1.10-1.18x). At decode rows = 1
  it is structurally identical to production and slower (0.89-0.99x at 32
  threads, 0.93x at 1) from the extra single decode pass and indirection.
- T3 (16 heads per AVX-512 register, per-lane FMA order kept): consistent
  2.3-3.2x everywhere, decode and prefill, 1/8/32 threads.

## Why the bytes are equal

Production scores each block independently; the block score is a pure
function of (query row, block record), and per row the only shared state is the
sort.
- T1 changes nothing about arithmetic: each (row, block) score is the same
  function; work is only distributed differently. The per-row `partial_sort`
  with the total tie-break `(score desc, block asc)` sees the same pair vector
  (same values, same order) and the republish (ascending ids, -1 padding) is
  unchanged.
- T2 only hoists the key decode (pure data movement; decodeE2M1/exp2i are
  deterministic per record) out of the row loop. The per-block arithmetic is
  unchanged.
- T3 keeps per-head chains independent and each chain in the exact production
  order: per head, partial over element i ascending within each 32-element
  block, then `fmaRn(partial, scale_j, dot)` per block ascending — realized as
  16 lanes (heads), each lane an independent AVX-512 FMA chain; the reduction
  over heads is ONE sequential chain (`qat::indexerAccumulate` in ascending
  head order). The row's query is transposed once per row (pure movement, no
  arithmetic) so lanes load contiguously.
Independent chains never touch each other, so the compiler cannot reassociate
(one loop-carried dependency per lane; no fast-math flags); vector FMA lanes
round like scalar `std::fma`.

Candidate defects found and fixed by the equality gate (like M7's tail-stride
finding): T1's first revision shared its key/scale scratch across threads and
its second revision shared the pair buffer between consecutive rows without a
boundary after the sort — the gate caught a `selected` mismatch at
`r17-v8192` 32 threads (scores stayed equal: the publish of selected raced).
The shipped T1 moves the sort into an `omp single` whose barrier ends only
after both the read of this row's pairs and the write are complete, and keeps
per-thread key/scale. After the fix the enlarged equality set (with the
top-k boundary and T1 branch cases) and the null-scores set passed. T3's
first revision had the same shared-scratch
class of bug (key/scale/scored shared across the row-parallel loop); fixed with
per-thread scratch. No production code was ever touched.

## perf attribution (production, 32,768 blocks, 1 row, 32 threads)

One `perf record -g -e cycles:u` attach (never timed, heavy lock,
`ds-4/d4/perf-32768.data`; 258K samples, 0 lost): 55.5 % of user-space cycle
samples in the indexerTopK row lambda and 44.4 % in
`gomp_team_barrier_wait_end`. One thread executes the whole stage; the other
31 threads do none of it, and their 44.4 % is the share of user-space cycle
samples they burned SPINNING at the region barrier — `cycles:u` cannot see
sleeping time, so it is not a time fraction (the barrier wait itself is
wall-clock idle). Within the worker's 55.5 %: 80.6 % of its local samples in
the dot FMA loop, 14.0 % in the E2M1 key decode, 3.7 % in
accumulate/sort/publish. The candidate speedups line up (T1 recovers the idle
threads, T3 shortens the chains).

## What production would need

- T1: replace the `forTasks(rows)` outer loop by a team-shared pool-block loop
  when rows < threads (or flatten (row, block)), keep the per-row
  `partial_sort` + tie-break + ascending republish; a preallocated per-row
  pair buffer (production allocates a `std::vector` per row inside the call,
  and that allocation IS inside the timed production call; the candidates'
  per-call allocations are inside their timings as well; a production change
  would preallocate). Byte-exactness is proven here by
  candidate-vs-production memcmp.
- T2: a decoded-key cache [maxVisible, headDim] plus scales, sized once per
  call (at 1M context: 262,144 * 132 floats = 138 MiB, versus the 17.8 MiB
  pool; only pays off for rows > 1).
- T3: per-row query transpose (rows x 64 x 128 floats, one pass, no
  arithmetic) and an AVX-512 head-lane loop with the reduction left scalar;
  AVX2 (8 lanes) and ARM (4/2 lanes) counterparts, and the engine
  serial-row/verifier byte gates rerun.

## Estimate of the decode effect (arithmetic, not a claim)

D1's stage times are 3.35 ms/token (both indexer layers, 2 calls) at 882 tokens
of context and 20.80 ms/token at 6,467 (D1 table; the benchmark's synthetic
prod times at the same visible counts 1.43/8.66 ms per call are in the same
ballpark, so only the RATIO is used). Using the measured 32-thread ratios:
- 0.9k: T1 3.35/12.3 ~= 0.27 ms/token (from 3.7 % of the ~90 ms/token decode
  wall to ~0.30 %); T3 3.35/3.2 ~= 1.05 ms/token (to ~1.2 %).
- 6.5k: T1 20.80/13.3 ~= 1.56 ms/token (from 18.7 % to ~1.4 %; about 17 % of
  the ~111 ms/token decode wall); T3 20.80/2.6 ~= 8.0 ms/token (to ~7.2 %;
  about 11 % of the wall).
Estimate limits: the benchmark's data and cache state are synthetic and the
timing is a standalone call, not the engine's stage; real decode also carries
the other 14+ stages with their own memory traffic.

## Production configuration: no score publication on CPU

The CPU graph calls indexerTopK with scores == nullptr: the score buffer is
bound only on GPUs (`DeepSeekV4Graph.cpp:951-952`), and
`DeepSeekV4PrimitiveStage.cpp:407-409` forwards nullptr on CPU. All timing
rows and the dedicated null-scores equality test run that configuration
(selected ids + guards compared, the score-buffer interior asserted
untouched); the main equality set publishes scores as an optional diagnostic
so per-block bytes can be compared too.

## Not measured

No engine run (none allowed this milestone); AVX2/ARM builds; the GPU indexer;
grouped verifier rows; combined T1+T2+T3 candidates; the 12-layer model; the
43-layer model; MTP lanes; real-model accuracy; non-finite inputs (the
equality data is finite by construction — inf/NaN behaviour is not certified);
non-contiguous positions (production's touched path is contiguous chunks; the
benchmark's rows are contiguous).

Receipts: `ds-4/d4/` (perf-32768.data, perf-attach-*.log, timing-*.log,
default-run-*.log, launch-env.sh, run-default.sh, run-timing.sh, run-perf.sh);
build `builds/llaminar-ds-4/tests-<commit>`, Integration, AVX-512, `taskset -c
0-31`; all timings under the exclusive timing lock, equality under `heavy`.
## Source-only plan: T1 at one-row CPU decode (D4c, 2026-12-08)

Pinned commit: `d1aad88c5769e33a3c803f2052ab6d3ed14b682f` (src/ unchanged to new parent, verified). Scope: T1 only, rows == 1 ordinary CPU decode; T2/T3/combined excluded. Codes (basenames under src/v2/): K=CPUDeepSeekV4Kernels.cpp, PS=DeepSeekV4PrimitiveStage.cpp, G=DeepSeekV4Graph.cpp, L=DeepSeekV4BufferLayout.cpp, VF=DeepSeekV4KVFormat.h, VK=DeepSeekV4Kernels.h, OU=OpenMPUtils.h, DE=DeviceGraphExecutor.cpp, PC=PerfStatsCollector.cpp, R=QwenGraphBaseResidual.cpp, CM=tests/v2/CMakeLists.txt.

Limit check: no `tests/` test enforces a byte limit on this note (searched 15000/15_000/"dashboard"; unrelated only); 15,000 B is an AGENTS.md convention. Limit: 9,800 B.

**1. SELECTION.** rows = liveRows(a.extent) (K:538; K:46-51); stage wiring PS:407-410; rowExtent() PS:323-326; rows = modelExtensionRows(seq_len, device) G:753, CPU count via the request slot R:114-141. Call sites: production ONE — PS:407-410, per ratio-4 layer G:953-956; GPU sibling separate impl (GPUDeepSeekV4Kernels.cuh:2279); MTP/verifier use the DIFFERENT runCPUDeepSeekV4VerifierIndexer (K:804-850 via DeepSeekV4VerifierBankStage.cpp:357; CUDA :292); tests: Test__DeepSeekV4CPUKernels.cpp:277-280, Test__DeepSeekV4CPUVerifierTargetArithmetic.cpp:272, Perf__DSV4IndexerTopKByteExactCandidates.cpp:332. Unchanged: prefill (rows > 1 → guard false); multi-row decode (none today: L:79, R:121; rows > 1 keeps today's path). rows == 1 is sufficient and truthful for byte equality at one live row: the only other one-live-row case (single-token prefill, positions[0]==0 → visible 0, K:546) is idempotent (all -1). NOT a phase label: phase-exact needs phase/role in IndexerTopKArgs (VK:256-271) — owner decision. No topology/thread-count selector.

**2. ONE BODY.** Factor K:556-580 into one TU-local scorePublishBlock(...): decode + chains K:557-577, VF:177/428-430; scored write K:579-580. Both paths call this one body; multi-row keeps K:545-591 semantics (body + factored sortPublishRow K:582-591); one-row = ONE work lambda { omp for over visible writing scored[b] = {score,b}; omp single { sortPublishRow(...) } } passed to ONE OMP_WORKSHARE_REGION: one fork; the sort runs while the team waits. The scored buffer is ONE call-owned object via IndexerTopKArgs (no per-thread copies); all pre-worksharing statements per-thread-safe. Per-thread scratch key/scale — today's arrays K:550-551 (kMaxHeadDim VK:149, kFP4BlockSize VF:52), stack locals. Disjoint: per-thread frames touch only their own key/scale; the ONE scored instance is written at b by one omp-for partition; sort after that for's barrier.

**3. DETERMINISM (scores == nullptr).** Score values are a pure chain (item 2): no cross-block reduction, no shared state — bit-identical for any team/schedule. scored[b] = {score, b} (K:579, one writer per b). omp for schedule(static), no nowait (forTasks K:58-59): its implicit barrier ends all block writes; sort + republish run in omp single (1 thread). Comparator (K:583-586) is TOTAL (score desc, block asc): no equal pairs → unique prefix; keep = min(topK, visible) (K:582) and the republish (i < keep ? selected : -1, ascending std::sort K:589-591) follow it — identical every team size. scores == nullptr (G:951-952, PS:409): nothing is written.

**4. OPENMP.** forTasks (K:55-62) = omp for schedule(static) in OMP_WORKSHARE_REGION. Outside a lexical workshare (today standalone: cpuRetainedTeamMode() default None, IComputeStage.h:1292, DE:3638): OU:247-259 → inLexicalWorkshare() false (OU:198) → noteOpenMPTeamFork() (OU:256; authority OU:125) + one omp parallel — ONE fork per call; T1 keeps the same macro, fork count unchanged. In-team (retained/fused): inLexicalWorkshare() true → work_fn() on the exact retained team (OU:250-253): no new region/nested fork. CAUTION: CollectiveTeam runs execute(ctx) once PER THREAD (IComputeStage.h:1276-1279; DE:3256-3262) — harmless today (row lambda thread-local); the one-row path keeps all shared state outside the call (pair buffer via IndexerTopKArgs, item 2) and pre-loop statements thread-safe. omp single: both placements sit inside an active region (standalone or retained): one thread, others at its barrier; orphaned single: excluded. teamPlacement (OU:188-196): Active/Retained/Standalone; num_threads(1)/if(false) = lexical teams. One-thread team: all iterations on that thread (barrier no-op), omp single immediate — no fork, no structural cost. D4's T1 branch (rows < threads) was never taken at 1T (1<1 false); with rows == 1 production WOULD run it on a 1-thread team — its cost NOT DETERMINED (never timed). No new runtime; no extra fork per call.

**5. SCRATCH OWNERSHIP.** Today per-row heap vector (K:547) — inside the timed call. Pair buffer = visible pairs (8 B/entry); max visible = poolRows = ceilDiv(contextTokens, 4) (L:166): 2,048 = 16 KiB at -c 8192; 262,144 = 2 MiB at 1M context. Existing owners: (a) DSV4_IDX_SCORES (fp32 {indexerScoreRows, csaPoolRows} Scratch: L:56, L:128-129, L.h:46; BOM L:296-320; PMA BufferArena.h:56,447-450) — float-only, no int32 half, unbound on CPU (G:951-952); (b) no generic CPU scratch bank (RetainedCUDAGDNStage.cpp:371, CUDA-only). BLOCKER — no existing owner fits; owner decision, not invented here: (i) new declared arena scratch ({csaPoolRows, 2} int32 + formula + extension bytes, same BOM/PMA admission); (ii) DSV4_IDX_SCORES on CPU (float + int32 halves) — binding-contract change; (iii) per-call vector / stack array — INCORRECT in-team (per-thread private copies; the single sorts one incomplete copy); correct only Standalone (today's — stage does not override cpuRetainedTeamMode, None); also violates no-hot-path-allocation (status quo).

**6. SMALLEST REGRESSION.** IndexerOneRowTeamDispatch in tests/v2/integration/kernels/deepseek4/Test__DeepSeekV4CPUIndexerOneRow.cpp. Replays one row on the production path (query qat::apply(HadamardFP4), pool qat::hadamard + qat::packIndexerKey; heads 64/headDim 128/topK 512/ratio 4; scores == nullptr every run); cases: top-k boundary {511,512,513}, tie case (identical records → equal scores). Asserts: team sizes 1/2/8/32 selected ids (topK int32 + guards) BYTE-EQUAL to the serial row path; score interior untouched; PLUS in-team cases — kernel called from INSIDE an enclosing omp parallel region by every thread (2/8/32), same equality; PLUS one rows == 2 case (multi-row path unchanged). Registration: add_v2_test(V2_Integration_DeepSeekV4CPUIndexerOneRow ... LABELS "V2;Integration;ProductionTestPreflight;DeviceFree;CPU;DeepSeekV4;Indexer;ByteExact;Replay;Regression" MPI_PROCS 1 NO_MODELS NO_MPI) beside the existing DeepSeek-V4 CPU blocks (CM:1104-1123) + list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS ...): inventory CM:27-30, deferred gate requires label set == inventory.

**7. MATCHED ENGINE CONTROL (follow-up).** One comparison: control = Release at the pinned commit; candidate = Release + T1; same model dsv4-real-first6.gguf (6-layer TEST model); same prompt/context as D1's 6,467-token row; same CPU set (taskset -c 0-31, --threads 32); same huge-page conditions (no shim: engine's MADV_HUGEPAGE advice, on both arms; D3b's effect matched, not removed); same env/argv (D1's launcher, ds-4/d1/run-benchmark.sh:20-49). Measured SEPARATELY (two ab/ab-run.py comparisons, same arm scripts, one METRIC, --rounds 2/--floor 0.10; ab-run.py takes the exclusive lock; throttling flagged): (a) indexer stage — per-token mean of stage_cpu.type.DEEPSEEK_V4_INDEXER_TOPK / stage_cpu_detail.<node> (DE:3396-3406; PC:361-368, 787-790); (b) whole decode — wall ms/token (D1's method). Verdicts per metric; leaf ratios NOT aggregated; no 43-layer / real-model prediction.

**8. VALIDATION BUDGET (follow-up; every invocation counted).** Hard caps counting ALL invocations incl. retries, diagnostics, aborted starts (stops and asks): builds = 2 (control + candidate; shared build-cpu.sh, trees outside worktree; cap 3); focused-test launches = 1 (+1 = 2); engine runs = 20 (2 comparisons x [warm-up A + warm-up B + 2 rounds x 4] = 10 each); per-run reality at -c 8192: ~11-14 min (D3b: 369/562 s setup, 238-247 s prefill + 256 tokens) — 20 runs ≈ 4-5 h EXCLUSIVE (ds-3 cannot time meanwhile); CHEAPER OPTION (owner decision): ONE comparison (10 runs, decode = METRIC, indexer stage from the same perf JSON, stage timers on both arms) vs TWO (20 runs, two verdicts). PLUS ONE ab/check-exact.sh launch (candidate build, heavy lock, ~2 min, ~25 GiB), counted; limit: histories have 15-127 prompt tokens → visible ≤ 32 < topK 512 → all visible selected: proves byte-unchanged engine path, NOT selection order (item 6). diagnostics = 0. All argv/env as scripts (engine launcher + arm scripts, host-local ds-4/d4c/), reviewed by ds-perf BEFORE the first launch.

**9. VERDICT.** GO (conditional) — implement T1 for rows == 1 after the scratch-owner decision. Basis: byte exactness (0 NOT_EQUAL; ds-perf rerun OK); determinism (3); fork count (4) unchanged; decode-effect estimate above (arithmetic-only). Blockers: 1. BLOCKER (hard) — pair-buffer scratch owner (item 5; stronger: must be call-owned outside the call, (iii) incorrect in-team): (i) declared arena scratch, (ii) DSV4_IDX_SCORES on CPU, (iii) status quo — standalone only; NO-GO without a decision. 2. OPEN — item 7's comparison is the acceptance gate (not run by D4c). 3. OPEN (minor) — phase-exact selector (phase/role in IndexerTopKArgs) vs rows == 1 + idempotent zero-visible case. 4. OPEN — regression placement (new binary, recommended). 5. OPEN — budget approval (item 8).

NOT DETERMINED (how): one-row path cost on a 1-thread team — never timed (item 4); needs a standalone 1-thread run. Production decode-wall (item 7). 43-layer / real-model (not in scope); engine-level effect at team widths other than 32 (leaf: 1/8/32).

## In-team equality of the T1 form (D4d)

Ran (ONE launch, no timing): filter `DSV4IndexerTopK.InTeam*:ByteEqualityFullTestSet:NullScoresEquality:TieBreakEqualScores`; 7/7 OK. Built commit 11da705d4 (pre-rebase; final test source byte-identical, sha256 ae04502f..., binary 97e7763f..., core 059bb138..., script 72d52d2e...). rows == 1, visible 511/512/513/600/1617 x W 1/3/7/32: actual omp_get_num_threads() == W every run, all tids entered, forks_delta 0 measured, byte-equal to standalone production (scores == nullptr; guards + full selected memcmp), interior untouched. Ties at 600: all-equal s = 0.00129283, nsg 0, nge 600; straddle source = block 128 (rank 350), s = -0.00540341, nsg 349, nge 550 (cut 512 inside; helper == published for all 600; independent expected selection memcmp == reference). Negative control: winner 599 (owner 31, actual 32), winner_score 5.46281 (e 0), second_max 0.281738, guards ok, production selected 599, private view lost it, memcmp 1.

Limits: synthetic QAT data; harness body, not production code; AVX-512 pod, one host; no timing/engine/GPU/production integration; widths 1/3/7/32 only; float == bitwise only for finite non-zero (tie score asserted finite non-zero; >= 99 % finite-non-zero census asserted); CTest entry not run through ctest; 10/20 engine runs on hold; upstream 79e31ef36/e847df0c5/dd5ee68ac unrelated.

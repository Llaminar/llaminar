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

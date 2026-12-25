# DeepSeek-V4 on CPU: findings and open proposals

CPU-only results for DeepSeek-V4 and the proposals they support. Implemented: the
[dense and grouped products](#dense-products-implemented-without-packed-weights) and the
[attention and index scores](#attention-and-index-scores-implemented-in-tiles), and a better schedule for the
[experts of a few rows](#routed-experts-of-a-few-rows). The other proposals are not, and further CPU optimization is deferred
until the GPU-only lane approaches vLLM; designs elsewhere keep CPU compatibility.

## Test model and conditions

The released model (about 157 GiB) cannot be admitted on the single-node PCAI CPU pod (about 146 GiB), so the
measurements use `dsv4-real-first6.gguf`: the first six real main layers plus the real embedding and head,
cut from `UD-Q8_K_XL` by `scripts/deepseek4/slice_gguf_layers.py` (24,379,339,840 bytes, SHA-256
`9f1959f55ad070d5659a6e98edad359d51767b237fc5a58d9a92549a4da1bbb6`). Its logits and timings are **not** the
released model's. Layers 2 and 4 are its ratio-4 indexer layers, 3 and 5 ratio-128, 0 and 1 window-only.

Unless noted: AVX-512 Release builds of early December 2026, `--device cpu:0 --threads 32`, `taskset -c 0-31`,
`--no-mtp --no-prefix-cache --temperature 0 --seed 42`, memory node 0 only, one shared pod with co-tenant
load and cgroup throttling in every run. Single timings are good to about 10%. Cold prefill and setup
figures are additionally inflated by the huge-page stall below. No hardware counters were available except
one `perf` attach.

The engine output on the test model is byte-reproducible across days, and the reference bank from
`scripts/ci/deepseek4_frozen_panel.py collect` too. Against the PyTorch reference, 9 of 10 frozen rows agree
on top-1 (KL 9e-7 to 5.5e-3 nats; the disagreeing row has a 0.015 logit reference margin). No accuracy limits
exist for this model.

## Where the time goes

All times in this section predate the kernels below. They speed up the LM head, the dense GEMMs, the shared expert, `wo_a`,
sparse attention and the indexer, which were most of both phases.

| | Short prompt (882 tokens) | Long prompt (6,467 tokens) |
|---|---|---|
| Prefill, `-c 1024` / `-c 8192` | 32.0–35.7 s | 198–224 s |
| Decode, 256 tokens (`-c 2048` / `-c 8192`) | 89.8 ms/token | 111.1 ms/token |

Prefill grows sub-linearly (7.3× tokens, 5.7× time). Sparse attention (12.7×) and indexer top-k (46×) on the
indexer layers grow faster than linearly; everything else is at or below linear.

Prefill stage walls (`LLAMINAR_PERF_STATS_CPU_STAGE_TIMING=1`, long prompt, 73% of wall attributed): dense
GEMM stages 51.3 s (q_b 21.0 s, wo_b 20.6 s), grouped `wo_a` projection 50.1 s, sparse attention 19.7 s
(6.9–7.2 s per indexer layer, 1.2–1.7 s elsewhere), shared expert 16.2 s, indexer top-k 3.2 s, routed experts
2.6 s. gdb stack sampling agrees: 49% of worker samples in `run_fp32xbf16_skinny_matmul`, 26% in
`groupedProjection`, 17% idle inside stages (load imbalance, never an all-idle snapshot).

Decode stage table (99% of wall attributed): LM head 29.5 ms/token, dense GEMM 29.6–30.1, shared expert 9.3,
grouped `wo_a` 8.3, indexer top-k 3.4 → 20.8 (the only stage that scales with context), routed experts
3.6–5.5 (content-dependent), sparse attention 2.7–4.0. The LM head, dense GEMM and shared expert all run
`run_fp32x16_skinny_matmul`: one scalar FMA chain per output column per thread, about 32–36 GB/s, no
vectorization. Indexer top-k runs one task per row, so at decode one thread works while 31 wait. 47% of
worker time is barrier or idle across 157 parallel regions per token. Arithmetic estimate for 43 layers:
460–620 ms/token at 0.9K–6.5K context (1.6–2.2 tokens/s).

CPU prefill runs the whole prompt as one graph: the CPU activation arena and bucket ladder end at the full
context (`planning/ActivationBufferSizing.h`), so `--prefill-max-bucket-size` has no effect on a plain CPU
placement, and the chunk-invariance diagnostic (`scripts/ci/deepseek4_chunk_invariance.py`) cannot run there:
the CPU publishes no `prefill_graph_phase` records, so the observer refuses every arm.

## Huge-page stall at first touch

The engine calls `madvise(MADV_HUGEPAGE)` for anonymous allocations of at least 2 MiB
(`tensors/AlignedVector.h`) and for the Q8 grouped-MoE roots. With the host's `defrag=madvise` and almost no
free 2 MiB blocks, each first-touch fault enters direct compaction. Dropping only that advice with an
`LD_PRELOAD` shim, with identical allocations and byte-identical output:

| Comparison | With advice | Advice dropped | Speed-up |
|---|---:|---:|---:|
| Setup, `-c 8192` | 369 s | 74 s | |
| Prefill, long prompt, `-c 8192` | 242.3 s | 157.3 s | 1.54× |
| Prefill, short prompt, `-c 1024` | 38.2 s | 20.9 s | 1.83× |
| Decode, `-c 2048` | 98.6 ms/token | 92.8 ms/token | no measurable difference |

Host-wide compaction stalls dropped from about 10,700 to 0 and the cost was system time; peak huge pages
were about 0.15 GiB in both arms, so production pays the stall without getting huge pages. The earlier
"one-time serial workspace materialization" (69% of worker waits in a sampled long prefill) is this phase.
Options, none chosen: (A) do not request huge pages for these CPU roots; (B) request only where a measurement
shows a gain; (C) an explicit typed host page policy. All keep the exact-node `MADV_NOHUGEPAGE` binding and the
`PhysicalMemoryAuthority` ledger unchanged. Unmeasured: hosts with plentiful free huge pages, GPU and mixed
lanes, `MADV_NOHUGEPAGE` versus no hint.

## Dense products: implemented without packed weights

`src/v2/kernels/cpu/gemm/CPUSerialColumnDot.h` computes sixteen outputs at a time on AVX-512 and eight on AVX2. Every
vector lane runs the ascending-K chain of one output, so no bit changes, and one weight read serves up to four activation
rows. The row-major GGUF weights are transposed in registers: no matrix is stored twice and nothing is packed at load. It
serves every product of FP32 activations with BF16 or FP16 weights (dense projections, LM head, floating shared experts)
and the grouped `wo_a` projection in FP32, BF16 and Q8_0.

`Perf__DSV4DenseSkinnyByteExactCandidates.cpp` with the previous and the present header, 32 cores of one socket, AVX-512,
exclusive host lock, best of five, December 23. C3 is the packed layout of the earlier proposal:

| Product (N × K) | Rows | Before | Now | C3 |
|---|---:|---:|---:|---:|
| q_b, 32768 × 1024 | 1 | 2.2–2.8 ms | 0.18 ms | 0.16–0.17 ms |
| wo_b, 4096 × 8192 | 1 | 2.0–2.1 ms | 0.16–0.19 ms | 0.15–0.16 ms |
| LM head, 129280 × 4096 | 1 | 32.0–32.2 ms | 4.1–4.5 ms | 4.5–5.0 ms |
| q_b | 882 | 928 ms | 60 ms | 55–66 ms |
| wo_b | 882 | 927 ms | 63 ms | 53–55 ms |

A packed copy would gain nothing at decode and at most 15% at prefill, for 9.79 GiB of moved weights and a new typed
binding, so that proposal is withdrawn.

Evidence that the bits are unchanged: the complete logits of a V4-Flash Q8_0 and a Vision-Exp Q8_K_XL slice (six layers,
three frozen histories, original and after a reset) equal the previous build's. `V2_Integration_CPUSerialColumnDotReplay`
compares every format, partial tile and instruction set with the scalar chain. The chain's rounding is part of the contract:
the 16-bit products use a fused step, `wo_a` rounds each product before adding it. Unmeasured: AVX2 speed. NEON still runs
the scalar chain.

## Attention and index scores: implemented in tiles

`src/v2/kernels/cpu/deepseek4/CPUPackedKeys.h` decodes sixteen packed keys and turns them into channel order. Every vector
lane runs the ascending-channel chain of one key, and one decoded tile serves several heads. Softmax still folds one key
after the other; only its value sums use vectors. Index scores work the same way on the FP4 keys. So no bit changes, whatever
the instruction set, the tiles or the number of threads. Every reader uses it: ordinary rows, verifier rows and both drafters.

One decode row used one worker for its index scores while the others waited. Its blocks are shared among them now. The
scores live in the admitted `DSV4_IDX_SCORES` scratch, which the CPU did not bind before, and a prompt chunk is scored in
passes of that scratch's rows.

Release build, published geometry (64 heads of 512 channels, window 128, index of 64 × 128) with synthetic keys, 32 cores of
one Xeon Gold 6530, AVX-512, exclusive host lock, best of 15, December 23:

| Work of one layer | Rows | Context | Before | Now |
|---|---:|---:|---:|---:|
| Index scores and selection | 1 | 884 | 1.4 ms | 19 µs |
| Index scores and selection | 1 | 6,468 | 10 ms | 50 µs |
| Index scores and selection | 1 | 131,072 | 142 ms | 481 µs |
| The same, verifier | 4 | 6,468 | 11 ms | 133 µs |
| Attention, window | 1 | 6,468 | 247 µs | 55 µs |
| Attention, window and pool | 1 | 6,468 | 342 µs | 64 µs |
| Attention, window and 512 blocks | 1 | 6,468 | 1.2 ms | 247 µs |
| Attention, window and 512 blocks | 4 | 6,468 | 4.7 ms | 504 µs |

Evidence that the bits are unchanged: the outputs of 242 kernel cases (122 MB) equal the previous build's. So do the complete
logits of a V4-Flash Q8_0 and a Vision-Exp Q8_K_XL slice (six layers) for six histories of 15 to 3,900 tokens, original and
after a reset; beyond 2,048 tokens the index has to choose. `V2_Unit_DeepSeekV4CPUKernels` compares every instruction set
with the loop over one key: all FP8 codes at all scales, partial tiles, groups of heads, ties, passes, thread counts and calls
inside a team. Unmeasured: AVX2 speed. NEON runs the scalar chain.

## Routed experts of a few rows

A verifier evaluates two to six rows, which activate about 11 to 27 experts. The schedule for few rows splits Gate from Up to
get enough tasks out of small experts, and hands all their values to other cores. Experts of at least 1,024 columns now run
Gate, Up and SwiGLU as one task whenever that gives every worker four tasks. Smaller experts keep the split, and ordinary
one-row decode has its own kernel (`CPUNativeQuantisedStandaloneMoE.cpp`).

Median time of the stage per layer inside running servers (Release, six-layer slices with MXFP4 experts, 32 cores), with the
two schedules alternating from call to call, about 560 calls each, December 23:

| Rows | Active experts | Before | Now |
|---:|---:|---:|---:|
| 2 | 11 | 768 µs | 739 µs |
| 3 | 15 | 1,244 µs | 1,072 µs |
| 4 | 20 | 1,627 µs | 1,385 µs |
| 5 (DSpark's draft block) | 21 | 2,043 µs | 1,413 µs |

Six rows used the fused tasks already. `V2_Integration_RetainedCPUMegakernelReplay_*` compares every weight format with the
serial projections on both sides of the boundary.

## Other byte-exact candidates

- One OpenMP team per decode forward instead of one parallel region per stage (single-digit percent).
- Balanced static row partition of the active rows in the dense GEMM loops, at unchanged per-element K
  order (at most 17% of prefill, realistically single digits).

## Host-local evidence

`~/ds-perf-findings/prefill-lane/` on the PCAI host: `ds-3/m2`–`m11` (baseline, chunk control, attribution,
idle census, dense benchmark, M11 attempt), `ds-4/d1`–`d4d` (decode attribution, huge-page A/B, indexer
benchmark, plan and in-team proof), `cpu-fit/`.

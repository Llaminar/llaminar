# DeepSeek-V4 ordinary decode on two H100 NVLs — Dec 23

Both [90% targets](DEEPSEEK_V4_ROOFLINE.md) remain open. Decode takes 5.06 ms per step, 39.3% of
the sustained bound for the bytes it now reads.

## Decode dataflows with exact FP8 projections (Dec 23)

Each layer still runs one pre-sum and one post grid per card. No arithmetic changed:

- Both grids are dataflows: a block waits for the named results it needs instead of a whole-grid
  barrier, and the grids carry the FFN sum. The decode graphs have 98 to 100 nodes per card.
- Decode reads the attention projections as FP8 planes. In the Vision-Exp file these BF16 matrices
  are exactly E4M3 codes times one power of two per 128 × 128 block (q_a, q_b, kv, Wo-A, Wo-B in 43
  of 43 layers; indexer q_b in 21 of 21). The load fails for a BF16
  matrix that is not, as it already did for q_b and the shared experts on SM90. Useful reads fall
  from 8.891 to 6.295 GB per card and step.
- The vocabulary head is split across the two cards by default and streams its one-row projections.
- `ptxas` 13.0 dropped comparisons in the last step of the shortlist cutoff in one build; the source
  now keeps them in every context.

One exclusive round, two services per build, protocol as [below](#exclusive-release-timing):

| Build | ms/step | Of 2.8085 ms (BF16 reads) | Of 1.988 ms (FP8 reads) |
|---|---:|---:|---:|
| Branch before (`93760d55f`) | 9.441 (9.424, 9.457) | 29.75% | n/a |
| Dataflows, FP8 planes | 5.060 (5.076, 5.044) | 55.51% | 39.30% |

The bound follows the bytes read: 6.295 GB at the sustained 3,165.8 GB/s is 1.988 ms (90%: ≤2.209 ms);
at the burst rate it is 1.754 ms (34.7%). TTFT for 6 / 130 / 256 IDs: 2,074.9 /
3,234.5 / 4,478.6 → 2,053.6 / 2,671.2 / 3,367.7 ms. Cold 32K prefill is unchanged (1,982–1,996 ms).
Admission grows by 0.65 GB per card to 98,949,134,864 B (planes +1.71 GB, split head −1.06 GB); 1M
positions are still admitted. A server starts in 47 s instead of 37 s: the planes are packed on the
CPU at load.

Checks (timed build `effac48e2`; this commit builds a byte-identical `libllaminar2_core.so`): 18 kernel replay
cases and the capture identity test on one H100; 19 endpoints with the control's token IDs; 330
full-vocabulary rows including reset equal to Cache279 at 512- and 16,384-row chunks; mixed 2 CUDA +
2 CPU, static and dynamic, 56 completion IDs each as before, with 172 / 172 pre and post nodes in
decode and 1,118 / 1,118 in prefill per card; both flows in an emulator that faults on misaligned
accesses, buffers shifted by 4 and 16 bytes; all 193 CUDA objects compile for sm_80, 86, 89, 90,
120 and 121 without spills.

Rejected: the same flows with the projections on tensor cores (each input as two E4M3 limbs).
−2.9% in one round beside a compile, but decode mean KL 0.0155 and top-1 0.95 against Cache279
on 160 frozen-history rows; rounding exchanges shortlist entries.

Limits: with `--mtp-terminal-head-policy mirrored-full-vocabulary` the 16,384-row prefill graph no
longer fits beside the planes (largest graph 4,096 rows, logits identical). Not measured: 2K, 64K,
512-row timing, movement profit. The step is 2.85 ms above the 90% limit: about 0.4 ms lie between
the last and the first layer (12 small kernels and the head), and a layer takes about 108 µs where
90% needs about 41.

## Earlier checkpoints (Dec 21)

Peer236 (`f30e1b318`) matched TC8 on [all 1,152 answers](DEEPSEEK_V4_ACCURACY.md). General216
contracts ingress through Wo-B for [fixed TP](DEEPSEEK_V4.md#dense-tensor-parallel-partition)
outside the Hopper specialization. Small FP32 peer sums issue both tagged 64-bit loads before
checking either epoch and add in ascending rank order. The reduced-HC post path overlaps route
selection, the remaining HC matrix and shared Gate/Up; its regional replay equals TC8 on 23 formats
× four widths. Dynamic mixed replay retired 86 promotion/demotion pairs in 17
waves, which tests movement, not profit.

## Exclusive Release timing

UD-Q8_K_XL GGUF, TP2, 1,048,576 positions, 16,384-row prefill, 256-token cache blocks, greedy, MTP
off. Fresh servers under exclusive CPU and GPU locks in balanced order, 18 requests each: three 32K
prompts; requests 1, 11 and 18 are uncached, the others restore the whole prompt. Per server, subtract
the median two-ID decode time from the median 130-ID time and divide by 128.

**Dec 22, `52804a963`**, PerfStats unset, four rounds. The router CTA resolves the placement epoch once
and publishes checked expert descriptors with the routes. Four projection loops issue all loads of a
step before the first store. No new arithmetic.

| Build | Services | ms/step (min–max) | Of 2.8085 ms |
|---|---:|---:|---:|
| Cache279 (control) | 8 | 10.754 (10.743–10.777) | 26.12% |
| Loads before stores | 4 | 10.260 | 27.37% |
| Route publication | 4 | 9.917 | 28.32% |
| Both, as committed | 4 | 9.432 (9.415–9.446) | 29.78% |

TTFT for 6 / 130 / 256 IDs: 2,086.8 / 3,416.4 / 4,821.8 → 2,087.1 / 3,248.8 / 4,477.9 ms. Cold prefill
is unchanged (about 1,996 ms). The committed build passes 16 kernel replay cases and equals Cache279 on
330 full-vocabulary rows including reset, at 512- and 16,384-row chunks. It returns the control's token
IDs on 19 endpoints and on mixed 2 CUDA + 2 CPU (static and dynamic, 56 IDs each), with one pre-sum and
one post grid per layer, and compiles for sm_80 to sm_121 without spills. Not measured: 2K and 64K,
512-row timing, movement profit. Still 6.31 ms above the 90% limit.

**Dec 21, Window191 → Stripe227**, PerfStats on, [diagnostic only](DEEPSEEK_V4_BENCHMARK.md): 10.667 →
10.771 ms/token, slower in all four pairs, TTFT +0.32–0.70%, 144 completions equal (recount
`199b59cf4dba7879`). [Later TP2 trials](DEEPSEEK_V4.md#tp2-candidate-comparisons-dec-21). Earlier:
TC8 → Pairs1601 19.7845 → 10.6425 ms/token.

## Machine calibration and useful-work model

Separate exclusive calibration runs, both cards submitted, no clock or power changes.
Use the slower of the two best burst medians across grid sizes. For HBM, scalar FP32
and DP4A use nine repetitions per geometry (2, 4, 8, 16 blocks/SM); for tensor throughput
use fifteen 8192³ multiplies with FP32 accumulation. One FMA counts as two operations.
Opposing peer copies used 128 MiB and 1 GiB, eleven repetitions per size. The latency
proxy halves a dependent word round trip, including polling, with directions reversed.

| Resource | Burst per card | Useful work per card per forward | Time (ms) |
|---|---:|---:|---:|
| HBM (8 GiB streaming reads) | 3.588 TB/s | 8.891 GB | 2.47777 |
| Scalar FP32 | 54.61 TFLOP/s | 6.522 GFLOP | 0.11943 |
| DP4A | 119.77 TOP/s | 6.493 GOP | 0.05421 |
| BF16 tensor | 791.15 TFLOP/s | 1.401 GFLOP | 0.00177 |
| E4M3 tensor | 1,541.63 TFLOP/s | 3.906 GFLOP | 0.00253 |
| Peer bandwidth, each direction | 264.93 GB/s | 87 × 16 KiB | 0.00538 |
| Peer latency proxy | 0.691 µs | 87 ordered exchanges | 0.06010 |

Average marginal positions 32,769–32,896 (zero-based). Count unique active operands:
43 layers, local 32 × 512 heads, 127 prior raw entries plus selected or exhaustive
compressed keys (584 bytes/record), 132-byte index keys, six routed expert shards
(17 bytes per 32 weights) and one shared expert. Count only half the vocabulary head
as useful even when mirrored. Exclude padding, extra representations, reloads,
intermediate activations and protocol overhead. These are **not observed DRAM bytes**.
Add BF16 and E4M3 times on the shared tensor engines; take the maximum across resources,
not their sum. The useful bound is 2.47777 ms; 90% requires **≤2.75308 ms/token**. With the FP8
planes of Dec 23 the HBM row is 6.295 GB and the bound 1.754 ms (90%: ≤1.949 ms).
Small dependent operations cannot necessarily attain a streaming bound.

## Where TC8 spends the time

Separate instrumented run, block 0/thread 0 device-local timestamps, never subtracted
across cards. Three requests × five steps × 43 layers per card. Average the four complete
inter-step intervals in the cold request and eight in the two restored requests.
Gaps include CTA tails, communication and scheduling. Terminal includes the final FFN
sum, head, sampling, loop and next embedding. The instrumented interval and the Release
slope have different endpoints. The four body columns are distinct launches on TC8.

| GPU / history | Ingress | Sparse | Wo | Post | Gaps | Terminal | Total ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 cold | 3.578 | 5.427 | 1.196 | 8.496 | 1.214 | .452 | 20.363 |
| 1 cold | 3.557 | 5.439 | 1.195 | 8.480 | 1.239 | .452 | 20.363 |
| 0 restored | 3.524 | 5.280 | 1.180 | 8.334 | 1.249 | .451 | 20.018 |
| 1 restored | 3.515 | 5.329 | 1.185 | 8.375 | 1.165 | .449 | 20.018 |

<details>
<summary>Restored TC8 by layer (µs): GPU 0 / GPU 1 / useful resource bound</summary>

The local model averages positions 32,769–32,772, corresponding to the short diagnostic
intervals, not the longer timing slope. Gaps are measured only; no wire-time attribution.

| Layer | Ingress | Sparse | Wo | Post | Gaps (0 / 1) |
|---:|---:|---:|---:|---:|---:|
| 0 | 68.19 / 68.45 / 13.30 | 52.96 / 53.13 / 0.02 | 27.08 / 27.67 / 18.70 | 191.59 / 192.12 / 15.14 | 26.67 / 24.75 |
| 1 | 69.10 / 69.32 / 13.30 | 53.36 / 53.19 / 0.02 | 27.34 / 27.35 / 18.70 | 191.46 / 192.56 / 15.14 | 26.23 / 25.00 |
| 2 | 92.48 / 92.12 / 23.96 | 151.29 / 153.13 / 0.41 | 27.62 / 27.74 / 18.70 | 192.66 / 193.55 / 15.14 | 30.77 / 28.22 |
| 3 | 72.91 / 72.87 / 15.63 | 100.21 / 100.94 / 0.06 | 27.18 / 27.50 / 18.70 | 194.90 / 195.74 / 15.71 | 27.28 / 25.41 |
| 4 | 92.28 / 92.03 / 23.96 | 150.73 / 152.71 / 0.41 | 27.36 / 27.97 / 18.70 | 192.74 / 193.43 / 15.71 | 31.31 / 28.35 |
| 5 | 73.36 / 72.76 / 15.63 | 100.88 / 100.23 / 0.06 | 27.17 / 27.22 / 18.70 | 193.86 / 195.06 / 15.71 | 27.24 / 26.95 |
| 6 | 92.46 / 91.50 / 23.96 | 150.60 / 152.59 / 0.41 | 27.94 / 28.30 / 18.70 | 192.82 / 194.12 / 15.71 | 31.05 / 28.61 |
| 7 | 72.89 / 72.33 / 15.63 | 100.23 / 101.25 / 0.06 | 27.49 / 27.56 / 18.70 | 195.26 / 196.10 / 15.71 | 26.45 / 25.34 |
| 8 | 91.69 / 91.55 / 23.96 | 150.54 / 152.04 / 0.41 | 27.72 / 27.80 / 18.70 | 192.70 / 194.07 / 15.71 | 31.93 / 28.82 |
| 9 | 72.91 / 72.95 / 15.63 | 99.70 / 100.96 / 0.06 | 27.45 / 27.44 / 18.70 | 193.86 / 194.56 / 15.71 | 26.96 / 25.22 |
| 10 | 92.06 / 91.50 / 23.96 | 151.20 / 152.16 / 0.41 | 27.65 / 27.82 / 18.70 | 194.40 / 195.08 / 15.71 | 30.46 / 29.08 |
| 11 | 73.06 / 72.59 / 15.63 | 100.38 / 100.66 / 0.06 | 27.00 / 27.11 / 18.70 | 194.86 / 195.72 / 15.71 | 27.55 / 26.61 |
| 12 | 92.43 / 91.64 / 23.96 | 151.15 / 152.48 / 0.41 | 27.64 / 28.04 / 18.70 | 192.90 / 194.82 / 15.71 | 31.62 / 28.77 |
| 13 | 73.12 / 73.16 / 15.63 | 100.66 / 100.54 / 0.06 | 27.06 / 27.04 / 18.70 | 193.69 / 194.29 / 15.71 | 27.38 / 26.83 |
| 14 | 92.38 / 91.90 / 23.96 | 151.06 / 152.92 / 0.41 | 27.36 / 27.54 / 18.70 | 193.50 / 195.15 / 15.71 | 32.32 / 29.20 |
| 15 | 72.49 / 72.51 / 15.63 | 100.38 / 100.43 / 0.06 | 27.36 / 27.27 / 18.70 | 196.00 / 195.90 / 15.71 | 26.42 / 26.76 |
| 16 | 92.20 / 91.24 / 23.96 | 150.75 / 152.87 / 0.41 | 27.36 / 27.54 / 18.70 | 191.64 / 192.95 / 15.71 | 31.76 / 28.89 |
| 17 | 72.79 / 72.72 / 15.63 | 99.67 / 101.35 / 0.06 | 27.56 / 27.46 / 18.70 | 193.78 / 194.93 / 15.71 | 27.22 / 24.60 |
| 18 | 91.82 / 91.48 / 23.96 | 151.21 / 152.42 / 0.41 | 27.71 / 28.12 / 18.70 | 194.44 / 194.69 / 15.71 | 30.30 / 29.13 |
| 19 | 72.68 / 72.54 / 15.63 | 100.53 / 100.84 / 0.06 | 27.37 / 27.66 / 18.70 | 194.53 / 196.05 / 15.71 | 28.11 / 25.70 |
| 20 | 91.57 / 91.22 / 23.96 | 150.97 / 152.43 / 0.41 | 27.82 / 28.41 / 18.70 | 193.50 / 194.48 / 15.71 | 31.78 / 29.24 |
| 21 | 72.45 / 72.32 / 15.63 | 100.35 / 100.77 / 0.06 | 27.36 / 27.13 / 18.70 | 194.02 / 194.15 / 15.71 | 25.42 / 25.15 |
| 22 | 91.72 / 91.73 / 23.96 | 150.91 / 152.50 / 0.41 | 27.78 / 27.92 / 18.70 | 191.96 / 193.32 / 15.71 | 32.26 / 29.02 |
| 23 | 72.64 / 72.84 / 15.63 | 100.47 / 100.71 / 0.06 | 27.60 / 27.43 / 18.70 | 194.50 / 195.68 / 15.71 | 26.79 / 25.22 |
| 24 | 92.50 / 92.00 / 23.96 | 151.76 / 152.45 / 0.41 | 27.46 / 27.55 / 18.70 | 194.86 / 195.16 / 15.71 | 29.52 / 29.31 |
| 25 | 73.22 / 72.92 / 15.63 | 99.98 / 100.98 / 0.06 | 27.36 / 27.46 / 18.70 | 193.83 / 195.66 / 15.71 | 28.20 / 25.22 |
| 26 | 91.84 / 92.33 / 23.96 | 151.04 / 153.22 / 0.41 | 27.40 / 27.54 / 18.70 | 193.88 / 193.94 / 15.71 | 31.36 / 29.22 |
| 27 | 72.16 / 72.08 / 15.63 | 100.22 / 100.42 / 0.06 | 26.91 / 27.15 / 18.70 | 195.96 / 196.44 / 15.71 | 27.27 / 26.04 |
| 28 | 92.29 / 92.17 / 23.96 | 151.11 / 152.76 / 0.41 | 27.69 / 27.36 / 18.70 | 193.64 / 194.17 / 15.71 | 30.28 / 28.58 |
| 29 | 72.88 / 72.76 / 15.63 | 99.52 / 101.01 / 0.06 | 27.78 / 28.03 / 18.70 | 193.87 / 195.00 / 15.71 | 27.56 / 24.53 |
| 30 | 91.66 / 91.67 / 23.96 | 151.04 / 152.04 / 0.41 | 27.61 / 27.74 / 18.70 | 193.28 / 194.35 / 15.71 | 30.72 / 28.72 |
| 31 | 72.65 / 72.35 / 15.63 | 100.16 / 100.63 / 0.06 | 27.39 / 27.28 / 18.70 | 194.57 / 196.06 / 15.71 | 27.20 / 25.46 |
| 32 | 92.11 / 91.52 / 23.96 | 151.36 / 152.88 / 0.41 | 27.71 / 27.50 / 18.70 | 193.46 / 194.30 / 15.71 | 30.59 / 29.20 |
| 33 | 72.50 / 72.39 / 15.63 | 99.94 / 100.52 / 0.06 | 27.08 / 26.92 / 18.70 | 194.68 / 194.54 / 15.71 | 26.46 / 26.73 |
| 34 | 92.15 / 91.04 / 23.96 | 151.17 / 153.09 / 0.41 | 27.22 / 27.60 / 18.70 | 193.30 / 194.05 / 15.71 | 31.20 / 28.74 |
| 35 | 72.46 / 72.44 / 15.63 | 99.76 / 101.41 / 0.06 | 27.20 / 27.28 / 18.70 | 195.09 / 196.37 / 15.71 | 28.31 / 25.18 |
| 36 | 91.52 / 91.21 / 23.96 | 150.60 / 152.48 / 0.41 | 27.85 / 27.93 / 18.70 | 193.91 / 194.27 / 15.71 | 30.47 / 29.06 |
| 37 | 72.45 / 72.42 / 15.63 | 100.12 / 101.80 / 0.06 | 27.62 / 27.41 / 18.70 | 193.39 / 195.40 / 15.71 | 29.56 / 25.37 |
| 38 | 92.18 / 91.65 / 23.96 | 151.26 / 152.77 / 0.41 | 27.44 / 27.91 / 18.70 | 194.63 / 194.54 / 15.71 | 30.68 / 29.81 |
| 39 | 72.45 / 72.75 / 15.63 | 100.16 / 100.69 / 0.06 | 27.05 / 27.08 / 18.70 | 195.45 / 196.90 / 15.71 | 28.38 / 25.67 |
| 40 | 91.71 / 92.37 / 23.96 | 150.56 / 153.05 / 0.41 | 27.60 / 27.42 / 18.70 | 194.55 / 195.25 / 15.71 | 32.31 / 28.92 |
| 41 | 72.16 / 71.94 / 15.63 | 99.44 / 101.34 / 0.06 | 27.16 / 27.02 / 18.70 | 193.96 / 195.59 / 15.71 | 28.73 / 25.31 |
| 42 | 91.77 / 91.71 / 23.96 | 150.85 / 152.40 / 0.41 | 27.48 / 27.44 / 18.70 | 192.42 / 194.10 / 15.71 | 24.48 / 23.19 |

</details>

Nsight hardware counters remain unavailable. A profiler smoke test triggered driver
assertions and the host restricts counter access. No further profiler attachments here.
Device timestamps, disassembly and calibration do not measure achieved occupancy,
stalls or application HBM traffic. Those require a separately qualified profiling host.

Evidence identifiers (SHA-256 prefixes): TC8 attribution `72db5416293365de`, layer ledger
`376a2b51b57f27b3`, sustained model `8ba1d0ee7ea4475e`, Pairs1601
exclusive results `39ebeeaec4ca1ccd`, driver windows `20c9ef31de2ae793`.
Merge186 comparison `1da581631e11df36`, Join188 `8803756bcc933a09`, waits `94e66361bbdc6c3e`.

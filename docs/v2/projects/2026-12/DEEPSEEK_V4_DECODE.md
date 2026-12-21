# DeepSeek-V4 ordinary decode on two H100 NVLs — Dec 21

Both [90% targets](DEEPSEEK_V4_ROOFLINE.md) remain open. The TC8
[answer panel](DEEPSEEK_V4_ACCURACY.md) applies only to `de90071e7`.

## Fixed-row TP decode checkpoint

General216: [fixed TP](DEEPSEEK_V4.md#dense-tensor-parallel-partition)
contracts ingress through Wo-B outside the Hopper BF16 specialization too.
SM80 spilled 252 B stores/256 B loads in the sparse loop. The joined grid
now lends one dead score row to the 16 key indices between two CTA barriers
on SM80 only. SM80/86/89/90/121: 208/240/240/226/164 registers/thread,
zero stack/local. Linked SM90a: 732,160 B, at most one CTA/SM by registers.
Stripe227: H100 general replays passed. 215 pairs/GPU per five commits. Untimed.

Fold215: mixed M1 sums raw GPU slots. Next HC write or terminal head weights,
folds and broadcasts before adding the shared sum. SM90a pre-sums: 80 registers;
head: 232; zero stack/local.

Shards1381 core `beeaeac017ae1e71`: three entries, 80 registers, no spills,
≤295,424 bytes including helpers. Pre/post replay passed (`6a5319a4ea660951`).
Pre-sum compared four reference compute nodes with one cooperative node at 8, 16,
24 and 32 heads, both alignments, one/two score rows, resets and the 1M frontier.

104 TP2 and 38 static mixed FP32 vocabulary rows matched TC8 including resets
(`b9bcc03078606ca1`, `23fa78bbadb207f0`). Dynamic mixed replay matched 32K → 307
twice and retired 86 promotion/demotion pairs in 17 waves (`3359cf0aae04274b`).
This tests movement, not profit.

## Transport checkpoint

Small FP32 peer sums issue both tagged system-scope 64-bit loads before checking
either epoch. A partial lane polls only its live word. Both accumulators start at
rank zero and add in ascending rank order with explicit FP32 rounding.

- Two H100s: eight sum/gather frames per rank, two banks, epoch wrap and repeated
  ragged sequences. TC8, receiver-only and composed builds emitted identical logs:
  `6f7df49f2dc2c797`, `d34509cbbba319ab`.
- CPU receive emulation checked 2,625 cases, 4,662,350 exact FP32 values and delayed
  arrivals. Negative controls rejected stale second tags, tail overreads, a wrong addend
  and an altered abort cadence. SM90 and SM90a disassembly shows adjacent independent
  `LDG.E.64.STRONG.SYS` reads before the two tag comparisons. Recompiling the committed
  TU with the Release spill guard reproduced the tested SM90 instructions.

## Hopper post-attention checkpoint

The SM90a reduced-HC path with prepared shared FP8 weights and local packed routes
loads router weight pairs while the HC row is formed. It overlaps route selection,
the remaining HC matrix and shared Gate/Up. After the grid join, each CTA binds its
route descriptors once. The same CTA owns shared Down and the routed 16-column
stripe, so the final FP32 fold needs no additional grid join. The cold binding checks
live scratch ranges, including the Gate bank temporarily reused for aligned FP8 bytes.
Hosted and mapped ticket paths are unchanged.

- Regional replay vs TC8: 23 formats × four intermediate widths (256–1024), 368
  frames including reset, 117,082,880 identical bytes per arm (`7f64419bb1188990`).
  H100 admission changed from 134 to 128 registers and one to two resident CTAs/SM
  **maximum**, not measured occupancy. With one SM reserved the new grid was 258 × 256.
- Both CUDA TUs compiled with the Release spill guard. An isolated SM90a link matched
  all eight code sections of the tested entry and helpers (498,688 bytes, 17 calls,
  zero stack/local storage). The new `HopperPostReplay` preflight compiled against
  branch headers and passed on the ABI-matched Width89 build (`5dff77f19d22b78b`).
  It checks shifted FP32 buffers, rejected overlaps, tie ordering, six- and seven-route
  panels, standalone routed arithmetic, shared one-hot weights and repeated capture replay.

## Exclusive Release timing

UD-Q8_K_XL GGUF, TP2, 1,048,576 positions, 16,384-row prefill, 256-token cache
blocks, greedy, MTP off. Eight fresh servers under exclusive CPU and GPU locks,
`ABBABAAB` (A = Merge186, B = Join188). Each served three 32K prompts. Requests
1, 11 and 18 were uncached; others restored the entire prompt. All 144 completions
matched in 72 paired comparisons; 6,448 decode forwards per device across both arms.

Per server subtract median two-ID decode time (requests 12 and 15) from median
130-ID time (13 and 17) and divide by 128. All four use the same restored prompt.
Report medians across four servers per arm. No profiling or device timestamps.

| Metric | Merge186 | Join188 (HCA join) |
|---|---:|---:|
| Sustained ms/token | 10.640164 | 10.695163 |
| Ordinary forwards/s | 93.98 | 93.50 |
| Useful bound / sustained | 23.29% | 23.17% |
| Cold prefill, short / trail / narrative (s) | 2.0042 / 2.0001 / 2.0138 | 1.9973 / 1.9996 / 2.0109 |
| HTTP TTFT, same order (s) | 2.0965 / 3.4022 / 4.7913 | 2.0899 / 3.4088 / 4.7995 |

**Decode regressed 0.52%.** All four pairs slowed (+0.0521, +0.0600, +0.0509,
+0.0455 ms/token). Across 806 forwards per server, paired median decode rose
40.22 ms. CUDA:0 terminal-event wait rose 41.26 ms; time outside fell 0.72 ms
(separate medians). Wait includes outstanding GPU work, not just D2H. The listener
also changed, but host handling does not explain the extra wait. The three pre-sum
entries moved 7,040 bytes in the cubin without instruction changes. File offsets
are not loaded addresses. Cause unresolved; no matched timings after Join188.

Earlier: TC8 → Pairs1601 19.7845 → 10.6425 ms/token; Pairs1601 → Merge186
10.6422 → 10.6418.
Non-streaming HTTP first observes a token after the device returns the
batch. Admission stayed at 98,804,104,720 bytes/card. This tests 32K at 1M capacity,
not full-context performance. See [request 18 vs vLLM](DEEPSEEK_V4_ROOFLINE.md).
Neither the full answer panel nor two-body execution is certified for this build.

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
not their sum. The useful bound is 2.47777 ms; 90% requires **≤2.75308 ms/token**.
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

# DeepSeek-V4 CUDA performance targets — Dec 23

Two H100 NVLs, local TP2, `UD-Q8_K_XL`, text only, 1,048,576 positions, no MTP.
For each phase divide useful resource time by exclusive Release wall time. Neither
reaches 90%. See [sustained rates](#the-same-resources-held-for-1530-s) and
[Peer236 trials and gaps](DEEPSEEK_V4.md#tp2-candidate-comparisons-dec-21).
Burst rates below. Earlier PerfStats-enabled trials are [diagnostic only](DEEPSEEK_V4_BENCHMARK.md).

| Phase | Useful time | 90% requires | Measured | Fraction |
|---|---:|---:|---:|---:|
| Cold 32,768 IDs, two 16,384-row chunks | 423.55 ms | ≤470.61 ms | 1,668.8 ms | 25.38% |
| Sustained ordinary decode, 128 marginal forwards | 1.754 ms/step | ≤1.949 ms/step | 4.595 ms/step | 38.17% |

Prefill: Dec 25, `a2492fc44`. Decode: Dec 24, FP8 reads (2.47777 ms with BF16).
The first request measures uncached engine prefill including cache harvest, not
tokenization. The decode slope uses restored 32K prompts. See the [exclusive trial](DEEPSEEK_V4_DECODE.md)
for order, endpoints, TTFT and replay scope. No profiling during timing.
**The tensor rates behind the prefill bound come from [constant operands](#constant-operands-overstate-the-tensor-rates).**

## Joined prefill: coverage versus speed

Stripe227: [TP2 execution audit](DEEPSEEK_V4.md#stripe227-h100-tp2-execution-audit-dec-21).
Release `3bda6eee6c2174c5`. 24 linked variable pre-sums:
167–250 registers, ≤694,272 B. 18 post entries: ≤255 registers, ≤617,344 B.
Zero stack/local. 43 H100 replays passed; 43 grid pairs per sweep per GPU.
Portable unqualified. Slower than Window191 (+0.29% prefill, +0.97% decode).

Join188 absorbed ingress on the 20 exhaustive HCA layers. Versus Merge186 in the
same trial (2,004.187 ms / 10.64016 ms), there is no clear prefill gain and decode
**regressed 0.52%**. The listener also changed. Across all six SM90a images, 9,976
normalized symbol groups matched in text, relocations and resources. The six changed
and two new groups were prefill entries. This does not isolate a cause.

Window191 (both window layers): 25 host checks and six guarded CUDA replays
passed. Matched control: 1,994.120 ms prefill and 10.66725 ms/token.

- TP2: 16 captures, 316 → 296 → 294 compute nodes from Merge186 through Join188
  to Window191. Decode WHILE stayed at 188 transaction nodes. All 104 FP32 vocabulary
  rows including resets matched TC8. Admission stayed at 98,804,104,720 B/card.
- Mixed: no grouped join. All 38 static observer rows including resets matched TC8.
  Dynamic 32K → 307 twice retired 97 promotions and 97 demotions in 16 waves
  (1,164 pieces, 2,593,652,736 B). Max native nodes stayed at 1,010 / 536.
  Not proof of profitability or actual per-layer execution counts.

## Graph integration check

`48bd0e14a` integrates #123. DeepSeek now owns its activation schema and composes
`ParticipantGraphCore` and `MoERoutedFFNService`. Mapped execution exports the actual
local fragments, shared partial, ordered return, combine and sum producers. Admission
uses the same model roots. Only exact HC controls bypass packing: treating every
`hc_attn_*` and `hc_ffn_*` as a control lost 86 learned GEMMs and failed admission.
The corrected Release loaded 555 GEMM weights and 687 direct bindings per card.

Pairs1601 → Merge186 preserved 300 selected SM90a sections, passed 25 host and
four Hopper checks, and matched 104 TP2 and 38 mixed TC8 vocabulary rows. The
mixed lane uses 192/64 placement at 33,024 context. Dynamic movement retired
202 moves in 17 waves (2,700,607,488 B); policy decisions vary by run.

Release core `1d1c71db5294ab48`, section comparison `3dddcb2efd2c00c6`, TP2 proof
`4741ff7df1afffd4`, mixed history `4650ad301f284dec`, mixed observer `4d97de3c95520a4f`.

## Why the gap is large

The ratios measure useful work per elapsed second, **not GPU busy time**. The build
must remove 1,518.0 ms of prefill and 8.018 ms per ordinary forward vs Stripe227.
The matrix reference uses large regular products. Selection, uneven expert batches,
packing, deterministic folds and grid joins consume time without adding useful FLOPs.
The decode reference assumes one streaming read per useful operand. Reading a mirrored
vocabulary head, revisiting sparse keys and synchronizing across layers do not earn
additional bandwidth credit. At 90% only 0.275 ms remains above the ideal HBM time.

Fusion alone is not enough. In earlier block-zero device traces, combining ingress,
sparse attention and Wo saved 0.320 ms of gaps but added 1.183 ms inside those phases
on GPU 0 (Clock74 vs Clock104, restored history). These are diagnostic builds, **not**
a breakdown of the current build. The traces do not distinguish bandwidth from stalls.

## Where cold prefill time goes

Diagnostic trace of the code of `4bd4f6949` (built before its rebase onto master), never a
timing result: a private rebuild stores the GPU
clock in every block after each cooperative join (about 1% slower). Mean of the 256 traced
launches with 16,384 rows, scaled to the 86 of one cold 32K prefill. Useful ms is the
matrix service [below](#cold-prefill-tensor-engines-limit-useful-work) on the slower card.

| Phase, both chunks, 43 layers | CUDA:0 ms | CUDA:1 ms | Useful ms |
|---|---:|---:|---:|
| Pre: HC write, mixer, read | 121.3 | 122.6 | 1.4 |
| Pre: normalized projections | 110.5 | 111.5 | 47.5 |
| Pre: raw heads, compressor, key decode | 21.8 | 21.7 | – |
| Pre: query and index heads | 145.7 | 144.9 | 33.3 |
| Pre: shortlist | 86.0 | 86.2 | 14.2 |
| Pre: sparse attention | 258.0 | 257.0 | 48.4 |
| Pre: raw ring, Wo-a, Wo-b | 226.1 | 226.4 | 116.7 |
| Post: half of the sum, HC, router, top-k | 162.9 | 163.0 | 4.8 |
| Post: shared expert | 71.6 | 71.6 | 22.5 |
| Post: grouping, requantize | 33.6 | 33.5 | – |
| Post: routed Gate/Up | 264.0 | 263.3 | 89.9 |
| Post: routed Down | 161.4 | 160.5 | 44.9 |
| Post: route fold and commit | 50.9 | 51.3 | – |
| **Both kernels** | **1,713.8** | **1,713.5** | **423.6** |

- Between the kernels and at the chunk change about 12 ms remain (165 ms before both sums
  moved into the kernels).
- No tensor phase is near the calibrated rate: Wo 52%, normalized projections 43%, routed
  Gate/Up 34%, shared expert 31%, Down 28%, query and index 23%, sparse attention 19%,
  shortlist 16%.
- Phases with little or no matrix credit take about 384 ms. If every matrix product ran at
  the calibrated rate and nothing else changed, prefill would need about 820 ms
  (52%). The 90% target therefore also needs these phases to overlap tensor work
  or disappear; faster tiles alone cannot reach it.
- Waiting for the slowest block: 4.6% of Gate/Up, 2.6% of Down, 3.2% of sparse attention.
- A routed layer-chunk has a median of 655 groups of ≤192 rows.
- The trace still computes all rows of layer 42. The current build does not (−65 ms);
  the bound counts only the one that the head reads.
- Model from this table, not a measurement: hiding every phase without matrix credit behind
  the matrix phases gives 1,323 ms at today's tile rates. For the sustained target the matrix
  phases must also average 69% of burst (now 32%, best phase 52%), for the burst target 90%.

## Same-input vLLM comparison, not a roofline calibration

Request 18 used the archived D96 narrative, identical 32,768 prompt IDs, no cache
hit, 256 greedy outputs, no speculation. Both engines used TP2 on these H100s at
1M capacity. The first 16 generated IDs agreed; subsequent histories and routing
can differ. Report full decode span divided by 255, not the restored slope above.

| Engine | Cold prefill (s) | Decode ms/interval | Intervals/s |
|---|---:|---:|---:|
| TC8, four-service median | 2.045981 | 19.914519 | 50.21 |
| Shards1381, four-service median | 2.042624 | 10.658460 | 93.82 |
| Pairs1601, prior trial | 2.007354 | 10.666574 | 93.75 |
| Pairs1601, graph comparison | 2.015651 | 10.664514 | 93.77 |
| Merge186, graph comparison | 2.012560 | 10.668421 | 93.73 |
| vLLM 0.34.0, one archived request | 2.004840 | 8.330262 | 120.04 |

Merge186 decode took 28.07% longer per interval; its cold prefill was +0.39% against vLLM. Llaminar measures prefill
return to decode completion, including initial sampling. vLLM measures scheduled
to first token, then first to last token. Its safetensors deployment used a 4,096-token
batch budget and different arithmetic. This is not a simultaneous A/B or a claim
about vLLM hardware efficiency. Archived counter and stream recount `b688996fec64f680`.

## Isolated calibration

Both cards submitted, fixed host reservation, no clock or power changes. Discard warmups;
use the best median across grids for each device. Streaming 8 GiB reads, FP32 and DP4A:
nine samples per grid (2, 4, 8, 16 CTAs/SM). Tensor products: fifteen 8192³ multiplies
with FP32 accumulation per precision, counting an FMA as two operations. Opposing peer
copies: eleven samples at each of 128 MiB and 1 GiB. Separate latency proxy: half the
dependent word round trip, including polling, with directions reversed.

| Rate over ≤20 ms | CUDA:0 | CUDA:1 |
|---|---:|---:|
| HBM GB/s | 3,588.373 | 3,589.141 |
| BF16 TFLOP/s | 801.262 | 791.152 |
| E4M3 TFLOP/s | 1,555.091 | 1,541.625 |
| Scalar FP32 TFLOP/s | 54.672 | 54.612 |
| DP4A TOP/s | 120.019 | 119.768 |
| Peer GB/s per direction | 264.963 | 264.928 |
| One exchange, ns | 690.828 | 690.844 |

### The same resources held for 15–30 s

The table above comes from runs of about 20 ms. Keeping each stream non-empty for 15–30 s
on both cards (same products and kernels, `nvidia-smi` sampled every 0.5 s, no clock or
power setting touched) shows that the tensor and HBM figures are burst rates:

| Slower card | ≤20 ms (above) | Second 1 | 20–30 s tail | Observed |
|---|---:|---:|---:|---|
| BF16 TFLOP/s | 791.2 | 614.5 | 612.4 | clock 1785 → 1350 MHz after ≈50 ms, 305 W |
| E4M3 TFLOP/s | 1,541.6 | 1,172.0 | 1,154.4 | clock 1785 → 1275 MHz after ≈36 ms, 320 W |
| HBM read GB/s | 3,588.4 | 3,530.7 | 3,165.8 | full rate for ≈1 s, then the 400 W cap |
| Scalar FP32 TFLOP/s | 54.6 | 54.4 | 54.4 | unchanged |
| Peer GB/s per direction | 264.9 | 265.1 | 265.1 | unchanged |

The first tensor batches reproduce the burst figures (796 and 1,575 TFLOP/s). With the
same useful work divided by the rates a run of that length can hold, the bounds become:

| Phase | Useful time | 90% requires | Fraction |
|---|---:|---:|---:|
| Cold prefill, second-1 tensor rates | 551.0 ms | ≤612.2 ms | 32.75% |
| Sustained decode, tail HBM rate | 1.988 ms/step | ≤2.209 ms/step | 43.26% |

The headline keeps the stricter burst bounds.

### Constant operands overstate the tensor rates

Both tables filled the tensor operands with one repeated byte: few bits switch, power stays near 305 W.
Random and real operands reach the 400 W cap. Dec 26, same library and shape, slowest card and run, TFLOP/s:

| Operands | BF16 second 1 / 4–6 s | E4M3 second 1 / 4–6 s |
|---|---:|---:|
| Constant | 612 / 608 | 1,177 / 1,168 |
| Random | 471 / 445 | 778 / 716 |
| Layer 20: Wo-b; expert weights | 497 / 464 | 812 / 752 |
| Layer 20: query weights | – | 748 / 704 |

Real activations, but the expert weights were paired with query activations. At the real second-1 rates
prefill needs 737–770 ms of useful time: **44–46%**, 90% at 819–856 ms. The target above is unchanged.
SM clocks inside the engine: 1,180–1,290 MHz in both prefill kernels, 980 in Wo-b.

## Cold prefill: tensor engines limit useful work

Sum work over two window layers, 21 ratio-4 layers with selection and 20 exhaustive
ratio-128 layers. Count `2 × live rows × K × N` for each matrix result. Each rank owns
32 × 512 query channels and four output groups. Count the replicated normalized and
compressed state projections required by this topology. Count only six useful router
logits on each of the first three hash layers, 256 otherwise. Count three products per
expert with local width 1,024, one shared and six routed. Do not count extra rounding
terms, padded rows, re-reads or inactive routes. The head reads one row, so in layer 42
query, selection, sparse attention, Wo and post do not count for the others (before:
433.824 ms). Since `7fdcbd571` the build does not compute them either.

- At zero-based position `p`, QK and PV together cost `4 × 32 × 512` FLOPs per visible
  key. Count `min(p+1, 128)` raw keys, plus `floor((p+1)/128)` exhaustive keys or
  `min(512, floor((p+1)/4))` selected keys as applicable.
- Selection is competitive from position 2,051. Charge the index query and its weight
  projection only for competitive rows, and score each visible key against 64 × 128
  channels. Across TP2 there are 645,057 distinct competitive queries and 2,807,368,704
  query/key pairs. Split useful work equally. With peer push the M64 stripe map duplicates
  125 tail rows in chunk one; 20 layers exchange IDs, layer 42 stays local. Without it,
  both ranks score every query. Neither raises the target.

| Per rank, TFLOP | BF16 | E4M3 |
|---|---:|---:|
| Ingress HC, normalized projections, index weights | 38.66 | — |
| Q-B, index query and score | — | 73.24 |
| Sparse QK/PV and both Wo | 130.66 | — |
| Post HC and router | 3.77 | — |
| Shared and routed Gate/Up/Down | — | 242.44 |
| **Total** | **173.09** | **315.68** |

BF16 and E4M3 compete for the same tensor engines. Add their service times on each card,
then take the slower card: 261.52 ms pre-sum and 162.03 ms post-sum. Parameter reads
alone, even one pass over all experts, cost about 22.1 ms at streaming bandwidth. That is
a sensitivity, not a count of active experts or physical HBM transactions.

The 84 BF16 dense reductions and the FP32 embedding sum require
`32768 × 4096 × (84 × 2 + 4)` bytes per direction, 87.139 ms. Exchanging
15,296 rows of 512 int32 IDs per card on 20 layers costs another 2.365 ms at peak link
rate. This exchange is specific to striped selection; do not credit it as mandatory.
These are live payloads, not protocol or wire counters.

The Wo sum precedes its dependent post and the FFN sum precedes the next ingress. At
whole-chunk boundaries, serialized matrix and dense wire service alone total 510.69 ms.
Even at peak, **40.08 ms** must overlap independent work or be eliminated. Keep the
optimistic maximum across independent resources as the target rather than rewarding
serialization. Scalar work, terminal processing, synchronization and cache costs remain
in measured time. Decode instead has a provisional streaming bound of 8.891 GB per rank
per forward; the [decode ledger](DEEPSEEK_V4_DECODE.md) details its operands and gaps.

These are lower-bound models, not measured application occupancy or traffic. The profiler
safety stop remains in force. Evidence SHA-256 prefixes: cold ledger `e6ef7d9acc207ac3`,
86 layer/chunk rows `79950b7ec0c4fc9f`, independent UBSan stripe check `52ad00045d233b01`,
sustained ledger `8ba1d0ee7ea4475e`.

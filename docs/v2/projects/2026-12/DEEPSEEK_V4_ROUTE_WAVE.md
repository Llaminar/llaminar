# Which CTA holds up DeepSeek-V4 decode? — Dec 22

**Route publication, not the concurrent shared expert, finished last in all 860
observed layers.** This is a result for the measured TP2 control. It does not
establish the critical path on a different placement or a faster publisher.
Neither [90% target](DEEPSEEK_V4_ROOFLINE.md) has been met.

## Where the time and useful bytes go

Two H100 NVLs, UD-Q8_K_XL, 1M admitted, ordinary decode. A private build recorded
block-zero device timestamps at cooperative joins for a cold 32K request and a
full restore, five forwards each. The table averages each rank's ten 43-layer
spans. The last column independently prices the [128-forward workload](DEEPSEEK_V4_DECODE.md#machine-calibration-and-useful-work-model)
with one read per useful operand. It is not measured DRAM traffic. The two
histories are different; do not divide one column by another to claim bandwidth.

| Phase | GPU 0 ms | GPU 1 ms | Useful MB/card/step |
|---|---:|---:|---:|
| Pre: prior residual, HC mix, RMS and read | 0.7178 | 0.7230 | 67.63 |
| Normalized projections | 0.7012 | 0.6983 | 1,160.25 |
| Query projections, compressor, bottleneck and head finish | 1.4367 | 1.4290 | 1,795.16 |
| Index, selection, QK, PV and merge | 1.6835 | 1.6774 | 35.21 |
| Wo-A, Wo-B and ring | 1.3430 | 1.3365 | 2,885.68 |
| Post: residual, mix, RMS and HC collapse | 0.7874 | 0.7865 | 67.63 |
| Router projection and packing | 0.3737 | 0.3708 | 84.03 |
| Route publication, HC finish and shared Gate/Up | 1.3137 | 1.3064 | 360.71 |
| Bind, shared SwiGLU pack and routed Gate/Up | 0.8940 | 0.8907 | 1,149.76 |
| Shared and routed Down, ordered fold | 0.4975 | 0.4950 | 755.24 |
| Between grids, excluding final exit | 0.7342 | 0.7691 | — |

Both spans are 10.483 ms. Boundary spans include CTA tails and graph scheduling,
not just communication. The 87 ordered 16 KiB exchanges per direction are priced
separately. Shared scale metadata (0.055 MB) and the useful terminal (529.793 MB)
bring the unrounded total to 8,891,162,334.5 B/card/step. The trace stops before
the head and sampling. The target does not exclude either from elapsed time.

| Layer family | Layers | Pre µs/layer, GPU 0 / 1 | Post µs/layer, GPU 0 / 1 | Boundaries µs/layer, GPU 0 / 1 |
|---|---:|---:|---:|---:|
| Window | 2 | 104.39 / 103.89 | 96.23 / 95.58 | 17.09 / 18.52 |
| Selected, ratio 4 | 21 | 164.58 / 164.05 | 89.51 / 89.23 | 17.08 / 17.81 |
| Exhaustive, ratio 128 | 20 | 110.87 / 110.57 | 89.71 / 89.23 | 17.07 / 17.90 |

## Resolving the concurrent region

A separate diagnostic recorded twelve timestamps from lane zero of **every**
post CTA. Group by GPU, forward, layer and CTA, and compare the last arrival
*before* the grid join. Never subtract clocks on different cards. CTA 0 owns
ranking and route publication, CTA 1 finishes the HC matrix, and 256 CTAs compute
shared Gate/Up. Across 430 visits per GPU, each visit had all 258 writers and
both join orders intact. The means below are concurrent, **not additive**.

| Per layer | GPU 0 µs | GPU 1 µs |
|---|---:|---:|
| Route CTA | 29.534 | 29.453 |
| HC CTA | 3.435 | 3.440 |
| Slowest shared Gate/Up CTA | 6.295 | 6.304 |
| Whole region through CTA 0's join | 30.851 | 30.765 |
| CTA 0 binding after that join | 4.458 | 4.437 |
| Slowest routed Gate/Up CTA in the next region | 15.410 | 15.510 |

Even eliminating this interval would not close the decode gap. The following
screens change placement validation and handoff, not arithmetic.

Evidence SHA-256 prefixes: control trace `cda80c64d44a2bf3`, joined phase ledger
`2a03878c38b343ea`, all-CTA trace `0b548646b191688c`, owner ledger
`a2eae5161a41c396`, useful-work model `8ba1d0ee7ea4475e`, independent recount
`7d8b88d9fe8bc659`. No profiler attachment or instrumented timing credit.

## Matched decode screen — not a promotion

Five fresh exclusive Release services, in order, without PerfStats or inventory
exports. Each used the same TP2 configuration, 1M capacity, no MTP, 16K chunks,
three independent cold 32K prompts and 16 full restores. After a mixed-tier hit,
repeat the two-ID endpoint. Compare only RAM restores of exactly the same prompt:
subtract the completed two-ID interval from the 130-ID interval and divide by
128. Average the two slopes (zero-based pairs 12→13 and 15→17). Service and
client clocks are independent checks on the terminal slope. Lifetime includes
startup, all requests and shutdown.

| Build | Terminal ms/step (both pairs) | Mean | Service / client ms/step | Cold non-streaming TTFT ms (6 / 130 / 256 IDs) | Lifetime s |
|---|---:|---:|---:|---:|---:|
| Cache279 | 10.7602 / 10.7451 | 10.7527 | 10.7581 / 10.7579 | 2093.9 / 3412.0 / 4822.1 | 52.839 |
| Stage306 | 10.1270 / 10.1216 | **10.1243** | 10.1253 / 10.1235 | 2077.7 / 3332.6 / 4659.4 | 51.819 |
| Bound302 | 10.3803 / 10.3961 | 10.3882 | 10.3961 / 10.3994 | 2086.6 / 3366.6 / 4728.7 | 52.259 |
| Relay308 | 10.3237 / 10.3246 | 10.3242 | 10.3245 / 10.3239 | 2091.0 / 3369.4 / 4718.8 | 52.314 |
| Cache279 | 10.7436 / 10.7592 | 10.7514 | 10.7515 / 10.7495 | 2090.0 / 3418.5 / 4814.9 | 52.735 |

Bound302 inlines the checked route publisher. Stage306 assigns one warp per
selected slot, loading the 240-byte descriptor cooperatively into retired router
scratch before checking it. Relay308 instead publishes selected addresses in
unwritten shared-expert output, retiring them before Down. No arithmetic change.
Stage306 saved **5.83%** against the faster control (27.74% sustained,
7.004 ms/step over target). TTFT includes generation, not just prefill.

Separate same-binary Stage306 and Relay308 proofs each recorded 258 pre-sum and
258 post grids for six prefill chunks, then 34,701 of each for 807 ordinary
forwards per H100. Inventory peaks: 227 prefill and 186 decode nodes. Only 19
terminal D2H enqueue/wait pairs per card. All 19 prompt/completion sequences
matched the reference. Each publisher passed Hopper pre-sum, Hopper post and
packed decode post replays. In an independent prefix-disabled comparison, each
matched Cache279 byte for byte on all 129,280 FP32 logits per row: five prompts
(2K, 8K, 16K, 32K, 64K) × 33 rows × two including reset × two chunk sizes
(512, 16K) = **660 rows per build**. This is not the 1,152-answer gate, a mixed
placement test, or a six-pair qualification.

Recount `a142d54b503c9b84`; Stage306 / Relay308 core digests `376e8b0b57f1821f` /
`644aaf620555a2c6`; execution proofs `69cdb6116f9a0800` / `46cc5b26b85b8450`;
logit receipts `fb6867198e6e2421`, `645882f2862a1369` / `0984afe81b9000d6`,
`66eaeba5450689e2`.

## Reusing a descriptor warp across slots and placements

The existing [Hopper post replay](../../../../tests/v2/integration/kernels/deepseek4/DeepSeekV4HopperPostReplay.inc)
covers 6, 7, 9 and 16 routes, reusing zero, one or all eight warps. Distinct
MXFP4 triplets expose stale descriptors. The middle launches change tables
but not IDs; the last checks reset bytes. Each checks owners, IDs, weight
bits, both histograms, guards and the fold against independently remapped
standalone projections.

The registered `V2_Integration_CUDA_DeepSeekV4HopperPostReplay` case passed on
Cache279, Stage306, Wave314 and Split310: four retained graphs per core, four
launches each, 64 launches total. The first harness attempt stopped on a Python
import before any test ran. Its driver window was clean; it earned no credit.
The isolated runner passed with test `209ad36d8b808fd7` and receipt
`30807622db7a1d48`. This checks local placement reuse, not migration economics.

## Second exclusive screen

Same 19-request protocol and two RAM slopes as above. Wave314 stages the
selected descriptor, then hands off its address and checked Down operands
through the not-yet-written shared output. Split310 overlaps descriptor work
with the softmax finish. Overlap312 changes the pre-sum instead: it moves key
expansion ahead of the single-wave CSA join. The first multi-wave version
spilled and was rejected before timing.

| Build, in order | Both slopes (ms/step) | Mean | Cold TTFT (ms) | Lifetime (s) |
|---|---:|---:|---:|---:|
| Cache279 | 10.7742 / 10.7330 | 10.7536 | 2080.3 / 3411.2 / 4808.4 | 52.248 |
| Overlap312 | 10.6533 / 10.6510 | 10.6522 | 2105.3 / 3400.3 / 4788.5 | 52.765 |
| Stage306 | 10.1460 / 10.1518 | 10.1489 | 2088.3 / 3348.3 / 4655.9 | 51.794 |
| Wave314 | 10.1386 / 10.0633 | 10.1009 | 2093.1 / 3343.0 / 4654.5 | 51.762 |
| Split310 | 10.4046 / 10.4422 | 10.4234 | 2099.2 / 3381.3 / 4745.0 | 51.768 |
| Cache279 | 10.8512 / 10.9239 | 10.8875 | 2088.8 / 3417.6 / 4821.4 | 52.731 |

Wave314 saved 6.07% against the faster control (27.80% sustained, 6.980 ms
above target). Its 0.048 ms lead over Stage306 was below the 0.134 ms control
spread. Short TTFT lost to **both** controls.

Separate proofs for Split310, Wave314 and Overlap312 recorded 258 pre-sum and
258 post grids for prefill and 34,701 of each for decode per GPU. Each matched
all 660 rows of Cache279 logits at the corresponding chunk size, including
reset. Stage306 also passed the focused 43-case CUDA set (`3321c258c597438e`).

| Build | Core | Execution proof | 512 / 16K logit receipts |
|---|---|---|---|
| Split310 | `fb56dcfc4971ff8e` | `eafea1958fd28220` | `bf1002514a04409c` / `4593ecc5f4eeb73d` |
| Wave314 | `8530bfa7ac7186c1` | `5705592c3f525848` | `6fe7fa9bfe4489c5` / `5bcf5e6295a18961` |
| Overlap312 | `8fe2cf7ae8085ce8` | `d54499348597e73b` | `847609e725ec58e0` / `e6eb45b6befe1959` |

Independent timing recount: `a10e94ac01f0c4e0`. These are TP2 screens only.

## Reverse order check

A third exclusive bracket reversed the two staged publishers. Panel320 stages
normalized activations for a CTA; Trunk319 keeps the pre-sum trunk live across
the mixer join. Neither pre-sum experiment established a gain over control.

| Build, in order | Both slopes (ms/step) | Mean | Cold TTFT (ms) | Lifetime (s) |
|---|---:|---:|---:|---:|
| Cache279 | 10.7465 / 10.7340 | 10.7402 | 2081.1 / 3404.2 / 4821.6 | 52.337 |
| Panel320 | 10.7914 / 10.6867 | 10.7390 | 2085.0 / 3419.0 / 4827.6 | 52.353 |
| Wave314 | 10.1094 / 10.1377 | 10.1236 | 2078.3 / 3337.7 / 4656.9 | 51.842 |
| Stage306 | 10.1238 / 10.1708 | 10.1473 | 2097.3 / 3338.8 / 4664.2 | 51.762 |
| Trunk319 | 10.7630 / 10.7441 | 10.7535 | 2096.6 / 3421.8 / 4818.8 | 52.826 |
| Cache279 | 10.7384 / 10.7721 | 10.7553 | 2090.8 / 3418.6 / 4843.4 | 52.823 |

Wave314 beat both controls on all three first responses this time. The short
TTFT delta changed direction. Independent timing recount: `41d00d1631ae96e3`.

## Six adjacent decode pairs

A = Cache279, B = Wave314. Twelve fresh exclusive Release services, ABBA / BAAB /
ABBA, same 19 requests and two RAM slopes per service. No PerfStats or inventory
exports during timing. Each service contributes **one** observation. Negative
B−A means faster. Columns A and B are separate medians, not paired differences.

| Measure | A | B | B−A in pair order |
|---|---:|---:|---|
| Terminal ms/forward | 10.7540 | 10.1314 | −.575, −.696, −.654, −.579, −.623, −.575 |
| Service ms/forward | 10.7686 | 10.1359 | −.571, −.739, −.694, −.556, −.614, −.590 |
| Client ms/forward | 10.7672 | 10.1358 | −.570, −.739, −.697, −.554, −.612, −.591 |
| TTFT 6 IDs, ms | 2091.8 | 2086.9 | −8.6, +2.0, −21.8, −7.8, +3.7, −9.1 |
| TTFT 130 IDs, ms | 3415.6 | 3337.6 | −76.5, −92.1, −72.5, −83.9, −77.2, −77.8 |
| TTFT 256 IDs, ms | 4820.2 | 4660.6 | −167.3, −162.1, −152.0, −163.4, −155.5, −161.4 |
| Lifetime, s | 52.256 | 51.783 | −.486, −.582, −.417, −.581, +.061, −.438 |

**5.60% less decode time** (median paired change). Both slopes improved in
every pair. Median savings were 0.579 ms/step in AB and 0.654 in BA.
Startup medians were 33.293 / 33.296 s; shutdown 2.519 / 2.569 s.
At 2.8085 ms useful per step, B reaches **27.72%**, still 7.011 ms above the
90% limit. At burst rates: 24.46%, 7.378 ms over. All 43 eligible focused CUDA
replays passed (`e07d03c9f71fd3b7`). Recount `e307fc120391f8e0`.

Two pre-sum experiments in the same recount did not beat both controls:
striped ranking 10.7592, asynchronous BF16 panels 10.7893, controls 10.8380
and 10.7445 ms/forward. Both matched 330 full-vocabulary rows including reset
at each chunk size (512 and 16K). Neither is included.

## Cold 32K without decode forwards

Separate ABBA / BAAB services used the same three cold prompts in order, now
with a single output ID. Full restores after prompts 1 and 2 verified reuse;
no restore contributes to the prefill times. Each proof service separately
recorded six 16K chunks and two restored forwards, **258 pre-sum and 258 post
grids for prefill, 86 of each for decode** per GPU. Each GPU inserted 381
nonterminal and three terminal blocks with three archive-ready event waits.
The [scorer](../../../../scripts/ci/deepseek4_terminal_pairs.py) and independent
recount compare full terminal intervals to the original nanoseconds.

| Prompt | Terminal A / B ms | B−A ms, pair order | TTFT A / B ms | TTFT B−A ms |
|---|---:|---|---:|---|
| 1 | 1999.88 / 1997.87 | +9.78, −4.11, −0.75, −2.32 | 2027.07 / 2023.69 | +8.84, −7.01, −0.41, −2.43 |
| 2 | 1996.96 / 1994.33 | +5.56, −0.43, −3.09, −4.82 | 2022.51 / 2022.65 | +6.83, +5.81, −1.42, −5.53 |
| 3 | 2009.70 / 2005.21 | +5.36, −4.45, −4.54, −5.90 | 2066.37 / 2059.92 | −7.88, −8.63, −4.27, −6.49 |

First prompt: **28.25%** sustained (564.4 ms useful), still 1,370.8 ms over
target; 21.71% burst. B spent less time serving the requests in all four pairs
but took longer from process start to exit (+481, +401, +90, +58 ms). Startup
medians were 33.292 / 33.490 s and shutdown 2.319 / 2.369 s. These results do
not establish TTFT or lifetime non-regression. **No production change.**
Recount `041d4766f8f0b85c`.

## Overlapping epoch acquisition

Epoch332 validates the active placement bank once in the router CTA while
other CTAs project the HC trunk. The grid join publishes the checked view;
no route IDs or weights are read before ranking. No pointer survives replay.

One exclusive TP2 pair, Wave314 then Epoch332, same 19 requests:

| Build | RAM slopes → mean ms/step | Service / client | TTFT ms (6 / 130 / 256) | Lifetime s |
|---|---:|---:|---:|---:|
| Wave314 | 10.1285 / 10.1332 → 10.1309 | 10.1349 / 10.1363 | 2082 / 3330 / 4661 | 51.782 |
| Epoch332 | 9.9354 / 9.9248 → 9.9301 | 9.9564 / 9.9598 | 2080 / 3307 / 4610 | 51.259 |

**28.28% sustained**, 6.810 ms/step over target. Startup explains 398 ms of
the 523 ms lifetime change. No reverse pair or one-ID prefill check yet.
Core `52b439cdceb79d74` passed both post replays and matched all 660 Cache279
rows. Separate proof: 258 of each grid in prefill and 34,701 in decode per GPU.
Recount `f35cf6fe033822c7`, execution `62963973822ea98c`, frozen 16K / 512
`fd44e3b69770fe41` / `cf2b2c468a97b599`. Screen only.

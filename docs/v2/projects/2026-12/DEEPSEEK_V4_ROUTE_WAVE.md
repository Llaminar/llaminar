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

This explains why accelerating shared Gate/Up in isolation is unlikely to move
the join. Even eliminating the entire concurrent interval would not close the
decode gap. The next comparison changes how the route owner validates the live
bank and hands descriptors to consumers, preserving the original arithmetic.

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
Stage306 took **5.83% less decode time** than the faster control. At 2.8085 ms
of useful work that screen represents **27.74%**, still **7.004 ms/step over**
the sustained-rate 90% limit. TTFT includes generation; it cannot certify cold
prefill non-regression. No candidate code or default change in this checkpoint.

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

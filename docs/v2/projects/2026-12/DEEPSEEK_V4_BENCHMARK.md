# DeepSeek-V4 benchmark contract — Dec 22

**No clean roofline pass yet.** The [onboarding checklist](../../../../.agents/new-model-onboarding/SKILL.md)
adds a 512-token chunk scaling test and a theoretical silicon target. It does not
replace the [two-H100 NVL measured targets](DEEPSEEK_V4_ROOFLINE.md). Do not combine
those percentages. The earlier paired Release experiments exported PerfStats JSON:
keep them as diagnostic comparisons, not canonical timing or a baseline for clean runs.

## Two separate runs

1. **Proof, no speed credit.** Freeze the Release executable and loaded core, build
   configuration, GGUF, placement, sampling, cache policy, request IDs and order.
   Run both arms with PerfStats. Check admission and actual tiers, committed forwards,
   captured execution, no non-terminal device readbacks, live communication, reset
   and prefix behavior. In a separate inventory run reconcile actual work grids
   with live chunks and committed steps, not graph definitions. Check full logits
   against the qualified control on both topologies.
2. **Timing, no counter credit.** Run the same binaries and workload under exclusive
   CPU and GPU leases on a quiet host. Start from a clean environment: unset
   `LLAMINAR_PERF_STATS_JSON`, `LLAMINAR_PERF_STATS_CSV`, timing and graph inventory
   switches. No profiler, debug clocks or injected libraries. Reject unexpected
   exports. Use passive HTTP request timings and a monotonic wall clock. Match prompt
   and completion IDs, stop reasons, cache hits and memory admission to the proof.
   Report all paired deltas, not the fastest service. Keep startup through readiness,
   first non-streaming TTFT, shutdown and full service lifetime separate. Do not
   subtract graph setup or migration time to improve the result.

## Independent workloads

- **Original acceptance.** TP2, 1,048,576 positions, no MTP, greedy, seed 42, two
  16,384-token chunks. The first 32K request has zero reused tokens, with cache
  harvest charged. Keep the [18-request protocol](DEEPSEEK_V4_DECODE.md#exclusive-release-timing)
  and 255-forward narrative. Also repeat request 12 immediately: the first full
  hit can span tiers. Use the repeat and original request 15 as short endpoints
  against original 13 and 17, all on the **same tier**, for two 128-forward slopes.
  Compare published A to candidate B in fresh services:
  `ABBA`, `BAAB`, `ABBA` (six adjacent pairs). Require 90% of measured sustainable
  throughput separately in each phase, retaining the stricter burst comparison and
  checking TTFT for all three cold prompts. Keep the 1M capacity check.
- **Onboarding.** Set `--no-mtp --no-prefix-cache --prefill-max-bucket-size 512
  --moe-overlay-prefill-segment-rows 512`. Verify 2,048 / 8,192 / 16,384 / 32,768 /
  65,536 actual prompt IDs, no truncation or restored tokens, and 4 / 16 / 32 / 64 /
  128 live chunks. Report uncached tokens/s, retention versus 2K, TTFT and ordinary
  decode ms per committed forward at every length. Use matched one-ID and 130-ID
  terminal observations. The first ID comes from prefill, so their difference covers
  129 forwards. Do not compare this no-cache duration to the cache-harvesting control.
- **Mixed economics.** Compare movement off/on from identical admitted initial
  ownership with stable and changing requests. Separately test cold routing without
  a prior and warm routing with a measured prior. Report each context's actual
  `avg_tier0_cap`, layers with no CPU work, served routes and hit rate. Check matching
  rank ledgers and retired epochs in the proof. Charge calibration, transfer,
  synchronization, repacking, publication and retirement to the complete elapsed
  comparison. A projected benefit or a higher hit rate is not a measured saving.

For each quant and context, price only live useful operations at the precision
executed. Add competing service times on the same engine, take the maximum for
independent overlappable resources and account for ordered communication. Recompute
for changed placement. Model cold uniform ownership separately from the observed
hot distribution. Grade each onboarding regime against **85% of its theoretical
roof**, not the isolated measured rates. No credit for padded, duplicate or inactive
work. An unmeasured split or missing roof input leaves the cell ungraded.

## 512-token admission and execution proof (Cache279)

At 1M context the initial TP2 run stopped before inference. The serial workspace
requested 699,035,652 bytes against a 628,939,776-byte budget on each GPU. The two
expert projection stages requested an immutable Q8 gate cache even though neither
runs the router. They now leave that decision to the router, which still declares
weights and scales for a Q8-enabled FP32 gate. The BF16-gate run allocated and
released **548,040,708 bytes per GPU**, exactly 144 MiB less, without increasing the
budget. The router-cache preflight regression and workspace estimator passed.

The independent Release core `141fbdc66be041a0` admitted 88,970,119,056 bytes per
H100 NVL and 755,121,664 host bytes. All 330 full-vocabulary FP32 rows including reset
matched across 512 and 16,384 chunks and against the earlier 16,384-chunk control.
The original failed 512 run produced no reference rows. In a separate no-cache
service, the five lengths above ran in increasing then decreasing order, each with
130 completion IDs and 129 ordinary forwards. IDs matched on repeat. Each GPU
processed 249,856 prompt tokens in 488 chunks and committed 1,290 decode forwards.
Device counters recorded 20,984 pre-sum and 20,984 post grids in prefill, then
55,470 of each in decode. Recount `1162afcc7db92abd`. These are **untimed**
correctness checks, not a clean benchmark, an all-format result or a mixed run.

## No-cache TP2 timing (Dec 22)

**Discard the HTTP phase split.** The handler timestamps the return of `prefill()`,
not completion on the GPU. An 8K run reported 1.32 million tokens/s, 15.62× the
silicon bound, and charged outstanding work to decode. This invalidates both phase
rates, not the verified IDs or grid counts. Do not infer completion from an API
return on a cache hit either. In six 1M-cache screens, request 12 reported
`mixed` but 13, 15 and 17 all reported `ram` despite identical hit counts.

[Score endpoints](../../../../scripts/ci/deepseek4_terminal_pairs.py) with
`python3 scripts/ci/deepseek4_terminal_pairs.py SERVICE_DIR 0 1`. Save request,
response and immediate `/stats` as `bodyN.json`, `resultN.json`, `statsN.json`
(zero-based); `wallN.json` holds optional client `[start_ns,end_ns]`. Both orderings
are valid. Keep cache hits out of prefill rates.

Use the interval from prefill start through terminal decode completion (sum of
both fields). Charge the entire one-ID interval to prefill, including selection
and publication. Subtract it from the matched 130-ID interval and divide by 129.
Also difference independent client wall times. No synchronization was added to
inference. HTTP TTFT is for a non-streaming response, not an earlier device event.

Cache279, resident TP2, 1M context. Medians of 12 pairs per length across six
exclusive Release services, reversing both length and endpoint order. Startup,
shutdown and total service medians: 30.847 / 1.843 / 146.152 s. All 120 requests
matched the 20-request proof including resets. Each GPU in that proof processed
499,712 prompt IDs in 976 chunks and 1,290 ordinary forwards: 41,968 prefill and
55,470 decode grids **of each kind**. Timing `d71366cce6c0c552`, independent raw
recount `e560d603dadc3f4e`, proof `c40566f61588f0c9`.

| IDs | tok/s | Retained | One-ID TTFT ms | ms/forward | Client ms/forward | Prefill / decode % of silicon |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 5,457 | 100% | 381 | 10.614 | 10.604 | 6.14 / 21.42 |
| 8K | 5,369 | 98.4% | 1,542 | 10.679 | 10.673 | 6.34 / 21.30 |
| 16K | 5,282 | 96.8% | 3,132 | 10.699 | 10.690 | 6.36 / 21.28 |
| 32K | 5,185 | 95.0% | 6,373 | 10.730 | 10.727 | 6.42 / 21.25 |
| 64K | 4,965 | 91.0% | 13,312 | 12.431 | 12.407 | 6.47 / 18.39 |

**All miss 85%.** Per card, the limiting silicon times are useful BF16 work /
835.5 TFLOP/s plus E4M3 work / 1,670.5 TFLOP/s for prefill and one-use bytes /
3.9 TB/s for decode (405.740 and 2.280 ms at 32K). No prior changes TP2 ownership.
The 64K decode range (12.292–12.615 ms) is entirely above 32K (10.674–10.815).
At 64K the indexer exceeds the 9,216-key shared threshold; causality is unproven.
These 512-row numbers do not grade either 16K-chunk measured target.

## Static mixed execution (Dec 22)

Two H100s plus two CPU shards, 66,048 positions, the same prompts and 512-row
chunks. Ten proof services each repeated one 130-ID request. All 43 layers held
192 of 256 experts on the GPU tier. The second placement used a disjoint 32K
training request. Count a packet served by both CPU shards once. Entries are
**GPU route share / fraction of layer-rows requiring no CPU**, in percent.

| Prompt | Prefill cold | Prefill prior | Decode cold | Decode prior |
|---:|---:|---:|---:|---:|
| 2K | 76.25 / 19.26 | 76.02 / 22.75 | 75.95 / 18.89 | 74.77 / 22.88 |
| 8K | 76.00 / 19.03 | 78.98 / 29.52 | 76.09 / 19.16 | 76.10 / 23.87 |
| 16K | 75.94 / 18.95 | 80.21 / 32.40 | 76.57 / 20.19 | 77.76 / 26.39 |
| 32K | 75.66 / 18.61 | 81.30 / 35.49 | 76.50 / 20.16 | 76.57 / 24.39 |
| 64K | 75.44 / 18.22 | 85.08 / 45.09 | 76.91 / 19.24 | 72.86 / 17.05 |

Both GPUs recorded one pre-sum and one post grid per layer per chunk or forward.
Peak fragment counts were 830 and 399 compute nodes. The prior helped 64K prefill
but **reduced** decode locality. No migration occurred; this is not a profit test.
Both placements matched each other and their resets. Against TP2 the first unequal
completion IDs were at zero-based offsets 5, 19, 2, 2 and 17 respectively. This
needs same-topology logit comparisons; it does not establish mixed accuracy.
Terminal proof `d67988d16c96a96c`, recount `caaedad57b9efefd`.

## What still dominates the two grids (Dec 21)

A separate instrumented TP2 build (`5d2210ed71bbb885`) recorded block-zero
boundaries and actual expert counts on both H100s. Both traces reconciled with
production counters: two cold 16K chunks, no prefill on full restore, and five
ordinary forwards per request. Each entry below is **milliseconds per 43-layer
sweep**, averaged over two prefill or ten decode sweeps. These are elapsed spans,
not exclusive instruction times. Gaps include waiting for other blocks, protocol
and communication. Terminal work and gaps between sweeps are excluded.

| Diagnostic span | CUDA:0 | CUDA:1 |
|---|---:|---:|
| Prefill total per 16K chunk | 980.258 | 980.326 |
| Routed Gate/Up and Down | 246.878 | 240.952 |
| Attention and packing | 148.572 | 144.563 |
| Wo-A through Wo-B | 109.732 | 109.336 |
| Query projections | 71.138 | 69.252 |
| Between grids within the sweep | 62.941 | 76.116 |
| Decode total per forward | 10.483 | 10.483 |
| Shared and routed projections, routing, packing and fold | 2.705 | 2.692 |
| Query projections and compressor | 0.955 | 0.950 |
| Wo-A through Wo-B and ring | 1.343 | 1.337 |
| Between grids within the sweep | 0.734 | 0.769 |

Selected rows do not sum to the total. Removing even the whole routed prefill
span would save less than 494 ms over 32K on either card. The [measured
roofline](DEEPSEEK_V4_ROOFLINE.md#the-same-resources-held-for-1530-s) requires
improvements outside the experts as well. Trace digest `2a03878c38b343ea`.

## Routed prefill rejection screens (Dec 21)

These are **one-pair screens**, not the six-pair acceptance protocol. Each row
restarts Cache279 and one isolated change under exclusive leases, with PerfStats
and inventory exports unset. Each process served the same cold 32K request and
full prefix hit, matching all prompt and completion IDs and the admitted bytes at
1M without MTP. Reported TTFT is for the first non-streaming response. No decode
slope, startup comparison, full-vocabulary gate or mixed result is inferred.

| Change | Cold prefill A → B, ms | TTFT A → B, ms |
|---|---:|---:|
| Stream288: overlap operand arrivals and use separate activation and expanded-weight rings | 1974.057 → 1970.927 | 2079.694 → 2064.153 |
| Reuse289: prepare frequently reused weight stripes in retired workspace | 1968.902 → 1989.552 | 2061.159 → 2082.979 |
| Register290: transpose the product and decode MXFP4 directly into WGMMA register A | 1971.585 → 2114.398 | 2070.968 → 2207.295 |

The 3.13 ms difference in the first pair is insufficient evidence of a benefit.
The other two candidates lost on both measures. **None is promoted.** All three
passed the grouped mixer, grouped Wo CSA and variable HCA replays with 168
registers, no stack or local bytes in the linked post entry, and 498,560 / 515,968 /
487,680 bytes of code respectively. The prepared variant also crossed 576 → 577 →
0 → 1 → 577 → 576 rows on one graph. The register variant matched the control's
live middle codes and scales, compact Down and ordered fold digests in 24 cases.

Both device traces had 8,454,144 live routes and 56,313 M192 tickets per card.
Replaying those counts through the prepared-stripe policy saves 56.22% of Gate/Up
and 59.48% of Down expansions, but adds **290.77 GB per card** in logical weight
requests. For each prepared image, charge one packed read, one expanded write and
one expanded read per ticket instead of one packed read per ticket. These are not
HBM counters and do not increase useful-work credit. Screen recount `f61a2e8936101c37`.

**Validation queue.** The 43-case Cache279 replay kept 11 dual-device cases
exclusive, then assigned 9 and 23 single-device cases to separate GPUs. The two
lanes overlapped for 61.865 s of test execution. The lease took 111 s versus 201 s
for the same roster on an earlier build. This measures queue occupancy, not kernel
speed or hardware utilization. Recount `19e81c35674fcb45`.

## Evidence matrix

The installed text workload is `UD-Q8_K_XL`. Other quants are **untested**, not
capacity rejections. An oversized cell needs an actual PMA rejection with required
and available bytes. Learned MTP is unsupported and DSpark is not admitted; neither
is a passing speculative benchmark. ROCm is outside this CUDA change, not a PMA miss.

| Placement | Placement evidence | Clean 512 / M=1 and 2K–64K | Numerical / stress status |
|---|---|---|---|
| 2×CUDA | H100 NVL TP2, fully resident, 1M admitted | Clean baseline misses 85% at all lengths; no CPU tier | [Paired diagnostics and answers](DEEPSEEK_V4_ACCURACY.md), not shared KLD or 10-stage signoff |
| 2×CUDA + 2×CPU | [Dynamic 192/64 at 33,024](DEEPSEEK_V4.md#evidence234-mixed-execution-audit-dec-21) | Static proof at 66,048; timing and movement economics open | Static paired rows only, not shared KLD or stress signoff |
| 4×MI50 | ROCm not implemented | Untested | Untested |
| 4×ROCm + 2×CPU | ROCm not implemented | Untested | Untested |

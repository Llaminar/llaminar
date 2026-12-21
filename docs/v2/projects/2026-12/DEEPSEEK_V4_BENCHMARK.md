# DeepSeek-V4 benchmark contract — Dec 21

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
  harvest charged. Use the [18-request protocol](DEEPSEEK_V4_DECODE.md#exclusive-release-timing)
  for the ordinary 128-forward marginal slope after full restore and the independent
  255-forward narrative. Compare the published arm A to candidate B in fresh services:
  `ABBA`, `BAAB`, `ABBA` (six adjacent pairs). Require 90% of measured sustainable
  throughput separately in each phase, retaining the stricter burst comparison and
  checking TTFT for all three cold prompts. Keep the 1M capacity check.
- **Onboarding.** Set `--no-mtp --no-prefix-cache --prefill-max-bucket-size 512
  --moe-overlay-prefill-segment-rows 512`. Verify 2,048 / 8,192 / 16,384 / 32,768 /
  65,536 actual prompt IDs, no truncation or restored tokens, and 4 / 16 / 32 / 64 /
  128 live chunks. Report uncached tokens/s, retention versus 2K, TTFT and ordinary
  decode ms per committed forward at every length. Divide decode duration by actual
  steps, not generated IDs (the first ID comes from prefill). Investigate nonlinear
  scaling; do not compare this no-cache duration to the cache-harvesting control.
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

## Evidence matrix

The installed text workload is `UD-Q8_K_XL`. Other quants are **untested**, not
capacity rejections. An oversized cell needs an actual PMA rejection with required
and available bytes. Learned MTP is unsupported and DSpark is not admitted; neither
is a passing speculative benchmark. ROCm is outside this CUDA change, not a PMA miss.

| Placement | Placement evidence | Clean 512 / M=1 and 2K–64K | Numerical / stress status |
|---|---|---|---|
| 2×CUDA | H100 NVL TP2, fully resident, 1M admitted | Execution proof passed; clean timing pending. No CPU tier or routing-prior advantage | [Paired diagnostics and answers](DEEPSEEK_V4_ACCURACY.md), not shared KLD or 10-stage signoff |
| 2×CUDA + 2×CPU | [Dynamic 192/64 at 33,024](DEEPSEEK_V4.md#evidence234-mixed-execution-audit-dec-21) | Pending; re-admit for 64K, no net saving claimed | Static paired rows only, not shared KLD or stress signoff |
| 4×MI50 | ROCm not implemented | Untested | Untested |
| 4×ROCm + 2×CPU | ROCm not implemented | Untested | Untested |

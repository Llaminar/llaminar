# DeepSeek-V4 prefill — Dec 9 measurement dashboard

**Evidence cutoff: 2026-12-09 03:00:26 UTC.** Companion to the [issues and policies note](DEEPSEEK_V4_PREFILL_ISSUES_AND_POLICIES.md). The latest stock results here are pinned to M17 (`da70b7ff07e112f8cdf0d87207368fa06750fdda`) on two H100 NVLs, local FP32 NCCL TP2, the same Flash-Vision-Exp GGUF (BF16 dense / MXFP4 routed), context 33,024 and MTP off. This is not a fleet certification. Report identifiers below refer to host-local receipts, not repo files.

## Stock M17 bucket measurements

Uninstrumented Release, fresh process and one cold-prefix generation request per arm; prefix enabled but zero restores, exactly one output token (ID 69). Only bucket cap and segment width change within each pair. The engine clock brackets `runner_.prefill(input_ids)`; client wall is the full nonstreaming POST through parsed response. Neither includes process startup or measures streaming TTFT.

| Tape / order | Bucket / segment | Native transactions per card | Engine prefill (s) | Client wall (s) | Sampled peak MiB/card, lifetime / request |
|---|---:|---:|---:|---:|---:|
| 4096-A R25 A1 | 512 / 512 | 8 | 5.129789612 | 5.152841753 | 81,777 / 81,775 |
| 4096-A R25 B1 | 4096 / 4096 | 1 | 4.333736224 | 4.366269528 | 85,389 / 85,389 |
| 4096-A R25 B2 | 4096 / 4096 | 1 | 4.338479477 | 4.371323573 | 85,389 / 85,389 |
| 4096-A R25 A2 | 512 / 512 | 8 | 5.132795024 | 5.155140989 | 81,777 / 81,775 |
| 32768-A R30 A | 512 / 512 | 64 | 44.562114410 | 44.609546494 | 81,777 / 81,775 |
| 32768-A R30 B | 4096 / 4096 | 8 | 38.600307516 | 38.666588577 | 85,389 / 85,389 |

- **Tradeoff:** widening saves 0.794–0.796 s (15.48–15.52%) engine time in the two outer ABBA comparisons, and 5.962 s (13.38%) in the one fixed-order 32K pair. The 4K max within-width repeat spread was 4.743 ms; the 32K pair provides no repeat band. Both widths in both tests show the same **+3,614 MiB/card request-window premium** (+3,612 MiB lifetime). These are 200 ms device-wide sample peaks, not transient bounds, allocator requirements or a fit guarantee. b4096 was explicitly requested on **non-hosted TP2**; the [default cap](../../../../src/v2/utils/PrefillGraphBucketDefaults.h) remains 512. No hosted b4096 result or default change is implied.
- **Terminal correctness (separate from timing):** R24 4096-A (prefix disabled, position 4,095) and R31 32768-A (tiered prefix enabled, zero restored tokens/blocks, position 32,767) each compare stock b512 with stock b4096 after one prefill, before decode. Each yields **0/129,280 differing FP32 words**, 0/517,120 differing bytes, max absolute delta 0. Terminal row SHA-256: `d47b4e03c91939376c08bc452b2abfbdfb45f6e57e9d7ec4428f2e4e1963770c` (R24) and `990a6643c2314fbfa0210c9b9d15a7b5f85293e2f7366144261e7bff5cf7956a` (R31). Host-local raw comparisons: `poc/r24-m17-chunk-pair/comparison.json`, `poc/r31-32k-chunk-words/comparison.json`.
- **Do not relabel the old seam as fixed in general.** R21 preserved the `f924bd93` TP2 b512/b4096 4K terminal differences (max 1.69754e-4; both saved teacher decode rows exact). Hosted’s 9.53674e-6 was b512/b1024 on `304c4142`. The old ~18× inference does not isolate topology, and no NCCL cause was found. The M17 zeros are within-pin bucket comparisons, **not** M17-vs-f924 byte equality, proof of intermediate equality or a long-prompt panel.

## Priorities from traces, not production phase timings

Per-device envelopes from instrumented stock graphs or stamped diagnostics; never add concurrent cards, assign gaps to kernels, infer a wire/traffic cost, or subtract marker overhead to construct an uninstrumented budget.

| Scope | Observed ranking or trend | Disturbance and limits |
|---|---|---|
| **R20, 4K b512** | Post-FFN 2.729–2.742 s, ingress 1.406–1.411 s, attention ~0.51 s, output ~0.39 s, TP 46–59 ms per card. Post and ingress lead each replay. | Engine +0.316% vs its own stock reference, but marked graph submissions lasted up to 633 ms. Host pacing overlaps device work. |
| **R22, 4K b512 post stamps** | Gate/Up + SwiGLU/K32 ~1.040–1.049 s, Down ~0.822–0.829 s, BF16 router logits ~0.644–0.645 s. | Engine +4.08%; CTA0 post bracket +7.50–7.57% versus R20’s different event boundary. Rank is a tuning lead, not a phase budget. |
| **R27, 4K b4096** | Post remains first (2.064–2.075 s), ingress second (1.317–1.320 s); post accounts for most of the *observed* envelope reduction (~665–667 ms/card). | 4.335086463 s engine, between the two stock b4096 samples; this does not bound individual event bias or isolate a subphase. |
| **R28, 4K b4096 post stamps** | Gate/Up + K32 669–674 ms, router logits ~651 ms, Down 583–587 ms. Gate/Up and Down contract in the trace; router nearly catches Gate/Up. | Engine +5.093% vs one stock repeat (5% cap); post +10.41–10.53% vs R27 (10% cap); lead below 10% rank margin. No qualified within-post production ordering or savings split. |
| **R32, 32K b4096** | Post 16.470–16.487 s/card, ingress 10.534–10.572 s, attention ~8.08 s, output ~3.03 s, TP 0.271–0.326 s. Attention grows from ~0.496 to 1.404–1.412 s/transaction and overtakes ingress by the last; R4 shortlist-bearing attention accounts for ~83% of that growth. | Engine 38.739319036 s vs stock 38.600307516 s (+0.360%). The last R4 shortlist+sparse bracket is ~3.0% of observed whole prefill, ~22.5% of the last parent; neither is scorer-only time or an estimate of a candidate win. |

Additional trace reports in the host-local archive: `poc/r20-real-4k-trace/REPORT.md`, `poc/r22-post-breakdown/REPORT.md`, `poc/r27-b4096-stage-trace/REPORT.md`, `poc/r28-b4096-post/REPORT.md`.

The first lever remains **post-FFN**: test packed Gate/Up reuse on supported live geometry, and qualify the exact router candidate independently. **Ingress** remains second overall; target remaining ratio-4 work without repeating the P19 reuse experiment. For **long contexts**, separate shortlist and sparse attention at late positions and test total request cost. The traces do not support making TP collectives the first target on these tapes.

## Candidate evidence, not stock or merged behavior

- **E4 router (P22/R33/R36):** Private four-expert reuse preserves each original BF16 weight and ordered FP32 dot. P22 passed native byte gates and reduced the model-free whole resident post bracket by 1.073–1.163 ms at b4096 and 135–140 µs at b512. Router stamps failed disturbance (stock whole-post inflation ~10.3% / ~7.0%, respectively); no qualified router-cut timing. R33 used the same private B core for a 4K-A b4096 HTTP ABBA: engine **4.351049005 / 4.285248309 / 4.287787074 / 4.331701265 s**, client **4.376152897 / 4.315857576 / 4.317554841 / 4.366815030 s**. Neighbor improvements **65.801/43.914 ms engine** and **60.295/49.260 ms client** exceeded the respective 19.348/9.338 ms max repeat spreads; sampled peak 85,389 MiB/card in all arms. R36 loaded that exact B core with the archived R24/R31 observers and compared its two b4096 terminal files with their corresponding stock b4096 files: **0/129,280 differing words each**, same SHA-256s as above. These two tests cover distinct endpoints; they do not prove broad parity, cache restore, fleet economy, or production readiness. E4 is **not in stock M17 or merged**.
- **CSA shortlist (R16/P16/P18/R34):** R16’s model-free native stage put the ordered prefix at only 0.16%/0.10% of the isolated 32K/64K tail brackets; rejected a hierarchical-prefix follow-up there. P16 instead reused FP4 score operands across adjacent rows: byte-exact isolated selector→shortlist→sparse stage, ~20%/27% faster at the tested 32K/64K tails. P18 tested the same candidate on eight 4K b512 chunks: **0.620–0.668 ms** (3.10–3.33%) stage gain on one TP-shaped participant, no repeatable gain on the first four all-fit chunks. **Distinct real R34 measurement:** the sealed P16-derived Release candidate on 32768-A, fixed b4096/segment4096, one uninstrumented A→B pair, engine **38.611682193 → 37.551702616 s** (−2.745%), client **38.676563428 → 37.615639589 s**; both ID 69, zero restores and 85,389 MiB sampled per card. Stock A was +0.0295% vs R30’s stock b4096 engine point. Fixed order cannot estimate repeat spread or rule out drift. This is private and not a 4K/64K request claim. No sealed R34 full-model terminal comparison at this cutoff; same ID is not a logit check.
- **Negative or restricted investigations:** P17's exact two-bank Down WGMMA leaf was ~2.2% slower warm and indistinguishable from noise with rotation/eviction at the tested shape; neither a resident body result nor a verdict on all WGMMA. P19 exact FP32 index RoPE coefficient reuse beat recompute but did not clear whole-ingress stock noise in one bank (4.06 µs vs 10.24 µs A/A). P21 measured **0.348–0.389 ms** (4.31–5.00%) whole-post savings at b512 in a TP-shaped single-participant diagnostic, but the 252-register candidate missed its ≤250 promotion cap. P23 proved that exact candidate traps above 512 live rows on that positive path: **b4096 is not implemented**, not an observed slowdown or a failed b4096 request.

## Issue disposition and next gates

| Issues from the Dec 6 note | Status at cutoff |
|---|---|
| **1, dense ingress** | **Done on this PR:** M16 `e9627d738` stages normalized `q_a`; M17 stages original-order BF16 raw KV plus compressor/indexer roles when bound. Native matched ingress-body gains are not individual projection or model-request gains. **Partial:** ingress is still second overall; next mechanism and comparable request gain are unknown. |
| **2–3, routed experts and large-batch graph** | **Partial:** measured on the production resident path; narrower candidate evidence above. No controlled megakernel-vs-per-op result, no architecture/policy change. Improve the resident path first. |
| **4, chunking; 7–8, hosted** | **Done for these tapes:** matched speed/memory and terminal checks. **Open:** default/admission decision needs capacity evidence and parity across tails, other prompts, cache hit/restore, topology and fleet. Hosted memory, CPU width/startup and accuracy are not resolved by TP2. |
| **5, accuracy** | **Partial:** scorer and prompt-level uncertainty reporting are in-tree; two terminal-word results per comparison do not cover the independent exact-GGUF PyTorch/HF frozen-history prefill/decode panel or MTP serial-row equivalence. Keep those gates. |
| **6, 9–10, 12–14, 16** | **Open/not reassessed here:** tier movement payback, profiling access, certification cost, end-to-end roofline, fleet spill coverage, alternate hardware and hosted throughput. Do not infer a 90% roofline target is met or give a projected request-time remainder. |
| **11, external baseline; 15, attention/collectives** | **Partial:** vLLM timing boundary verified by the serving owner, not a matched baseline. Native traces identify late attention growth; detailed scorer attribution and benefits of further changes need separate proof. |

Before considering production adoption: pair stock and candidate in both orders on exact requests (include late 32K and longer/tail cases), retain original stream and captured replay, prove live work and resource/spill limits on the shipping fleet, test prefix payload/restore/reset and untouched modes, then retain explicit `ProductionTestPreflight` and reference-panel evidence. Keep candidate and width changes separate until each is qualified.

## External reference

Historical vLLM 0.33: the serving owner inspected the original results and confirmed **0.414 / 1.228 / 4.687 s** at **4,325 / 17,177 / 68,687** input tokens with **0 reported cached tokens**. This was sequential after process warm-up, cold prefixes: client monotonic time just before opening streaming HTTP to first nonempty SSE **content**, not first header, exact prefill completion, or full response. The historical deployment describes native Flash-Vision-Exp safetensors, FP8 dense/MXFP4 routed weights and block-FP8 MoE activations, unlike the measured Llaminar GGUF path. The archived plan targets H100 NVL TP2 with a 4,096-token scheduler budget; neither exact card identity nor actual chunk sizes were confirmed. Image/config and format claims are provenance, not per-request dispatch, cache-accounting scope or proof of active kernels. There is no vLLM 4,096- or 32,768-token point, matched tape/format/timing boundary, or locally replayed validation. Do not divide these times, convert TTFT to engine throughput, interpolate 32K, or add leaf results into an inferred request.

## Evidence index

Paths are relative to the **host-local prefill evidence archive**; not repository links. Full SHA-256 values pin each named report (R34 has a sealed comparison instead of a narrative report at cutoff).

| Finding | Receipt path | SHA-256 |
|---|---|---|
| Historical seam custody | `poc/r21-chunk-seam/REPORT.md` | `dbc40b4f1c06fe4796951d37b1f913169835eb8b1687c1ddd2be00ce07c65337` |
| Stock 4K ABBA | `poc/r25-chunk-speed/REPORT.md` | `150f68d3fffba45a49959599dbfcfb0d29265dec34cc65d08b7625959925d29e` |
| Stock 32K pair | `poc/r30-32k-bucket-speed/REPORT.md` | `ffd2f54d51fe0de5a9a69225e7d4ce1e5d13c57ae104531cdcd3087ab9310d14` |
| Stock 32K trace | `poc/r32-32k-stage-trace/REPORT.md` | `9bdb6df39ad1103c8c83d74d1eea33a5027af1c85676baea2e5abd24830a6ebe` |
| E4 real 4K ABBA | `poc/r33-router-real-4k/REPORT.md` | `c94de2d01b77443256344bf9e58f18011adddc0d3c188c9314fe26314d4e3477` |
| E4 two terminal files | `poc/r36-router-terminal/REPORT.md` | `281c24483425d7e2e718340088b9871f64100158ddeb7a1fb57289d6b65cfd9b` |
| Shortlist real 32K pair | `poc/r34-score-real-32k/comparison.json` | `12b7c73ff3fd0d781af21544f6e57bff52038ad684530e96d585a08893c82963` |
| vLLM owner attestation and boundary | `poc/r18-comparator/REPORT.md` | `95cd0ec1e190cab8edc3fdf7ed2ddf7e23a495ce9f615ee02839116a6b8ace17` |

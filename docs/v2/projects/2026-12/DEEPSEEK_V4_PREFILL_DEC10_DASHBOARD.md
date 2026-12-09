# DeepSeek-V4 prefill — Dec 10 measurement dashboard

**2026-12-09 UTC; night-window snapshot at commit time (latest dated line 23:15 UTC).** Companion to the [issues and policies note](DEEPSEEK_V4_PREFILL_ISSUES_AND_POLICIES.md) and the [Dec 9 dashboard](DEEPSEEK_V4_PREFILL_DEC09_DASHBOARD.md). Stock requests use M17 (`da70b7ff07e112f8cdf0d87207368fa06750fdda`), two H100 NVLs, local FP32 NCCL TP2, Flash-Vision-Exp GGUF (BF16 dense / MXFP4 routed), context 33,024, MTP off, one uncached request per arm. Not fleet certification; receipt paths are host-local. The published behaviour here is the routed tile, the exact router, and the exact scorer in §1; every candidate in §3 is private and **not published**.

## 1. Published tonight: routed-expert tile, exact router, and exact scorer in the prefill megakernels

Three fast-forward commits on `feat/deepseek-v4-flash-vision`: the routed-expert tile `1f188332f` (sealed core `d7f26af8…`, "pipeline DeepSeek-V4 routed prefill in cooperative teams"), the exact scalar router `39030626d`, and the exact scorer `664e21aa5` (sealed core `c39c4d20…`, branch tip; "reuse counted DeepSeek-V4 CSA query and key tiles"). The packed post-attention phase now runs two independent teams with packed-weight rings and a live expert directory, the router is an exact 8-row × 8-expert cooperative tile, and the scorer lets eight adjacent rows share each decoded key tile; the old draft, exact-verifier and floating-arithmetic paths were not replaced.

| Instrument | Result | Equality |
|---|---|---|
| Routed tile — sealed P24 post stage, M=4096, 16 CUDA-event samples/bank | 47.880 → 31.787 ms (bank 0); 48.140 → 32.202 ms (bank 1) | Sealed semantic bytes exact in four audits; 64-row directory oracle |
| + exact router — same sealed fixture | post stage 31.87 → 22.90 ms (bank 0); 32.29 → 23.30 ms (bank 1) | Four sealed byte audits exact |
| + exact scorer — attention stage (counted CSA) | 32K tail 55.6 → 33.4 ms; 64K 89.3 → 45.0 ms | Byte proofs 4.58e9 bytes at 32K and three 64K banks; fixed-decode launch sizing unchanged, registered 16×256 witness |
| Real TP2 4096-A, three-arm recorder (stock → routed tile → + router) | 4.296 → 3.605 → 3.227 s | 0/129,280 terminal FP32 words in every arm |
| Real TP2 32768-A, three-arm recorder (stock → routed tile → + router) | 38.655 → 33.084 → 30.017 s | 0/129,280 terminal FP32 words in every arm |
| Real TP2 32768-A, three-arm recorder (stock → routed tile + router → + scorer) | 38.606 → 30.021 → 28.237 s | 0/129,280 terminal FP32 words in every arm |

The routed tile's original canary prefill host wall was 4.306 → 3.613 s (4096-A) and 38.777 → 33.145 s (32768-A), terminal rows byte-identical to the sealed stock baselines (`d47b4e03…`, `990a6643…`), top-1 69. A plain-HTTP path agrees: the routed tile gives 4096-A engine prefill 4.342 → 3.643 s (−16.1%) with six emitted tokens identical, and on sealed 4096-D all 32 greedy tokens are identical with engine prefill 4.343 → 3.644 s and decode 22.80 vs 22.80 tok/s; adding the exact router gives HTTP engine prefill 4.342 → 3.638 → 3.259 s, with the six tokens and the sealed 4096-D 32 greedy tokens identical in all arms. The scorer alone is neutral at 4K (4.332 → 4.325 s HTTP, 0 words differ) and reduces 32K prefill by 1.80/1.89 s (HTTP/recorder), with decode pairs (six and 32 greedy tokens) identical on the build without the router. The 4K canary pair ran while CPU load fell 45→19, so its seconds are directional; 32K was matched at load ~18. **Not checked (all three commits):** Unit suite, ProductionTestPreflight (PR waiver), full-fleet link, any non-sm_90 execution, hosted lane, other prompts.

## 2. Where prefill time goes (stock M17) and why

Per GPU, 4,096-row chunks, from instrumented stock stage traces and the gap account:

| Stage | 4K | 32K |
|---|---:|---:|
| Post-FFN (routed + shared expert + router) | 2.06 s | 16.47 s |
| Ingress (9 dense projections + norms/RoPE) | 1.32 s | 10.53 s |
| Attention + indexer | 0.49 s | 8.08 s |
| Output projection (wo_a, wo_b) | 0.38 s | 3.03 s |
| TP collectives | 0.05 s | 0.33 s |
| **Request** | **4.33 s** | **38.6 s** |

Knockouts on the production kernels (each removes one named phase; stubs are **not additive**):

- **Post** (P24 fixture, stock 47.90 ms/layer): the whole routed Gate/Up+Down path is **61%**, the router logit projection **17%**, the shared expert **7%**, fold/combine **4%**; shares are stable across an 8× size range down to 512 rows. The router is a plain scalar FP32 loop — 4.3e9 multiply-adds in 8.1 ms ≈ 0.5 TFLOP/s, **no tensor cores**. Weight fetch/decode are individually invisible (≤1%).
- **Ingress and output** (P6 fixture): dense projections are **80%** of ingress and **99%** of output. Removing arithmetic alone saves 21% / 38%; constant weights 10% / 2%. Bypassing activation staging is **slower** (+57% / +144%), so staging is a saving, not a cost.
- **Attention at the 32K tail** (source work account + counted scorer): score + producer join is **33 ms of the 55 ms** stage, and the tensor-core (MMA) work is only **~2%** of that span (0.59–0.78 ms of pure MMA at the measured card rate). The FP4 key load/decode sits inside the 16-head loop — the same 256 keys are decoded **4× per job** — and the 32 KB query row is re-staged per (row, key tile), **~30× per row** (3.8 GiB per layer-chunk, more than the key traffic).
- **Unit note:** every rate here counts **2 operations per multiply-add**; measured card rates are **894 TOP/s INT8** and **412 TFLOP/s BF16** (roofline-hardware-inventory). 894 TOP/s is 45% of the H100 data-sheet INT8 peak.

## 3. Private candidates — not published

Each is a measurement, labelled with its instrument and what is still missing. None is merged or stock-selectable.

| Candidate | Measured | Instrument | Missing / caveat |
|---|---|---|---|
| Output projection, three exact BF16 terms + FP64 flush | Stage **8.81 → 5.07 ms**; real 4K **4.307 → 4.141 s**, 32K **38.667 → 37.429 s** | Linked output-stage replay + real requests | **New bytes**: KL vs stock 6e-6 at 4K, 1.8e-5 at 32K, top-1 equal (top-5 4/5 → 5/5); **+384 MiB/card**; waits for the accuracy instrument (§5) |
| Ingress dense set (engine, corrected build) | Engine fixture at 4,096 rows: window 16.0/16.5 → 6.28/6.73 ms, ratio-4 39.76 → 15.39, ratio-128 22.56 → 7.89; weighted **1,318.8 → 494.1 ms** per 4K request per GPU (sum of captured stages, not a request). Real requests with the output projection, three arms stock → output → output+ingress: 4096-A recorder **4.307 → 4.141 → 3.314 s**, HTTP 4.339 → 4.177 → 3.343 s; 32768-A recorder **38.667 → 37.429 → 30.774 s**. **+776 MiB/card** (peak 86,153 of 95,830 MiB). | Engine P6 fixture, corrected build + real TP2 recorder/HTTP | Startup failure **FIXED** (host-side declaration fix, GPU code identical; real-model startup proof passed; regression added). **New bytes**: top-1 equal at both lengths, top-5 4/5 (4K) and 5/5 (32K), terminal-row centred logit rms vs stock 0.45 (4K) / 0.27 (32K). Private until the accuracy verdict. |
| Scorer+router sharing arms (Dec 9) | Real 32K **−3.6…−3.9%**, 4K **−1.4%**, 4K logits identical (0/129,280) | Real TP2 requests, one sample/arm | **Measurement arms**, superseded by the published exact scorer and router in §1 |

## 4. Estimate if all of the above land (estimate from stage/standalone timings)

| Stage | Now | With tonight's tiles |
|---|---:|---:|
| Post-FFN | 2.06 s | ~0.9–1.0 s |
| Ingress | 1.32 s | ~0.45 s |
| Output | 0.38 s | ~0.17–0.20 s |
| Attention | 0.49 s | 0.49 s (untouched) |
| TP collectives | 0.05 s | 0.05 s |
| **Request** | **4.33 s** | **~2.1–2.2 s** |

This is an **estimate from stage and standalone timings, not a measured request** — about 2×, not 10×. Estimate with the private tiles (§3) landing: 4K ~2.2 s and 32K ~20.2 s — sums of separately measured gains, not a combined build. Measured so far with the published routed tile + router + scorer: 32K 28.2 s (recorder prefill, −27%) and 4K unchanged at 3.26 s (HTTP engine prefill, −25%). The owner-attested vLLM reference (0.33) is **0.414 / 1.228 / 4.687 s at 4,325 / 17,177 / 68,687 tokens** — client first-token times on native safetensors with FP8 dense weights, MXFP4 routed, block-FP8 MoE activations and FP8 KV; **not matched — do not divide or interpolate**. Still not explained: non-dense ingress is 268 ms per 4K request — 46% indexer input preparation (index-head RoPE/Hadamard/FP4 quantisation + index compact: 5.83 ms per ratio-4 layer), 11% RoPE/residual mixing, 4% compaction, 2% norms; sparse attention is 21.3 ms per ratio-4 layer at both the 32K and 64K tails (context-independent) and is now 63% of the attention stage, not yet optimised; dense tiles run **3–4× below cuBLAS** on this card.

## 5. Accuracy instrument (pre-registration, no verdicts yet)

The 10-row panel cannot decide: it tests the per-row KL *increase* over control with limits 0.005–0.03 on ≤130-token histories, while row noise is 5–25× the limits and a single row (control KL 0.155) dominates any aggregate. Without that row the TP2 sums collapse toward zero with mixed per-row signs, so the panel cannot separate a variant from control in either direction (Dec 9 accuracy re-score). The pre-registered replacement scores complete-vocabulary FP32 logits against an independent CPU/FP32 PyTorch reference on the exact GGUF, in FP64, per phase, with a two-sided 95% percentile bootstrap over histories (20,000 draws, seed 1414). Provisional margins, frozen before any candidate capture: **prefill 0.00421, decode 0.02504 nats**; decode **0.00222** without one history. The three-history margin is **provisional, not approved CI/release calibration**. Capture progress: 240 histories sealed. The stock noise floor is exactly zero on the short cohort (160 histories, 480 rows, 62,054,400 FP32 words, two independent cold launches); extended stock capture is half done, including 4,096-row buckets. The output-projection build is captured for the first comparison below; the ingress build awaits fixture clearance. First result, preliminary: stock vs the output-projection build on all 240 histories gives mean KL 0.0040 (prefill) / 0.0039 (decode) nats, top-1 changes 5/240 and 18/480, and centred logit rms 0.14–0.27 in every length band from 24 to 4,096 tokens (no growth with length). A stage-level change of ~1e-7 therefore moves real logits by ~0.2 and flips 2–4% of top-1 on this engine: equality with stock is not an accuracy property, and the deciding measure is distance to the CPU reference for stock and candidate alike (in progress). Stock itself is byte-deterministic (noise floor zero).

## 6. Megakernel limits as they are

One cooperative block per SM, ≤255 registers, zero spills. Dynamic shared memory per program runs up to the device maximum — **227 KB on sm_90** (the earlier 34.8 KB figure was an experiment, not an architectural limit); tonight's tiles stay well under it (the routed tile loads 143,360 B dynamic ≈ 140 KiB; dense and scorer tiles ~66–128 KiB). Hardware performance counters are unavailable on this host (`ERR_NVGPUCTRPERM`, `RmProfilingAdminOnly=1`), so all attribution here is by **knockouts**, not counters; achieved occupancy was not measured. Routed-phase detail: on the published kernel the routed Gate/Up+Down is 12.6–13.0 ms of the 22.8 ms post stage; the same tile standalone measures 9.4 ms at the same 64-column width and 8.0 ms at 128 columns.

## 7. Lower bounds (analysis, not measurements)

Tensor-issue time per GPU for a 32K prefill at this card's measured rates: **3.1 s** under the current arithmetic (three BF16 terms on 1.15e14 dense multiply-adds is 1.67 s alone; sparse attention also uses three terms), **2.0 s** with one BF16 term for dense, **1.8 s** with one term for dense and sparse attention. Reaching the reference engine's range therefore needs a dense-arithmetic policy decision, not only better kernels. Both TP participants currently compute the replicated ingress roles (Q_A, raw KV, main compressor, indexer projections; ~0.9 s per card at 32K) and all 64 indexer heads for all rows; row striping could recover at most about half of that. Source: `weekend/night/n17/ANALYSIS.md`.

## Evidence index (host-local)

`weekend/GAP-ACCOUNT.md` §6–7 (dated lines); `weekend/night/n2, n6, n7, n8, n9, n10, n11, n12, n13, n15, n17` REPORT / work-account / analysis files; `weekend/night/n14/DESIGN.md` + `PROGRESS.md` + `preliminary-stock-vs-n6.json`; `RESTART-STATE.md`. Sealed core and terminal-baseline SHA-256 values are in the cited reports.

# DeepSeek-V4 prefill — Dec 10 measurement dashboard

**Snapshot 2026-12-10 05:18 UTC.** Companion to the [issues and policies note](DEEPSEEK_V4_PREFILL_ISSUES_AND_POLICIES.md) and the [Dec 9 dashboard](DEEPSEEK_V4_PREFILL_DEC09_DASHBOARD.md). All requests: two H100 NVL, local FP32 NCCL TP2, Flash-Vision-Exp GGUF (BF16 dense, MXFP4 routed), 4,096-row prefill chunks, context 33,024, MTP off, one uncached request per arm, the comparison arm in the same lease unless marked. "Stock" is M17 (`da70b7ff0`). Not fleet certification; receipt paths are host-local. §1 is published; everything in §3 is private.

## 1. Published: six exact commits, output bit-identical to stock

| Commit | Change | Stage effect (4,096 rows) |
|---|---|---|
| `1f188332f` | Routed-expert INT8 tile inside the post-attention megakernel (two teams, packed-weight rings) | post 47.9 → 31.8 ms |
| `39030626d` | Router tiled over 8 rows × 8 experts (scalar, same arithmetic order) | post 31.9 → 22.9 ms |
| `664e21aa5` | Indexer scorer: eight adjacent rows share each decoded key tile | attention, 32K tail 55.6 → 33.4 ms |
| `a702b8c0d` | 128-column routed MXFP4 tickets (Hopper; other targets keep 32-row tickets) | post 22.8 → 20.3 ms |
| `a9f8f301e` | Index-query RoPE/Hadamard/FP4 finish in registers, one head per warp | ratio-4 ingress 39.76 → 34.30 ms (phase 5.80 → 0.43 ms) |
| `ffda446a2` | Sparse attention: paired KV decode, probabilities split once, two blocks per SM on sm_90 | attention, 32K tail 33.7 → 22.0 ms; 64K 45.3 → 33.6 ms |

Real requests, branch tip `ffda446a2` against stock:

| Prompt | Stock | Tip | Change | Terminal logits (129,280 FP32 words) |
|---|---:|---:|---:|---|
| 4096-A | 4.300 s | 2.760 s | −35.8% | identical |
| 4096-B / 4096-C | 4.308 / 4.309 s* | 2.763 / 2.762 s | | identical |
| 8192-A | 8.840 s* | 5.596 s | | identical |
| 16384-A | 18.264 s* | 11.430 s | | identical |
| 32768-A | 38.664 s | 23.912 s | −38.2% | identical |

\* stock time from an earlier lease (juxtaposition, not a same-lease pair). Plain HTTP, greedy: 4096-A 4.334 → 2.796 s with the six tokens to natural stop identical; sealed 4096-D 4.348 → 2.797 s with 32 tokens identical; 32768-A 38.678 → 23.903 s with six tokens identical. Decode rate (23–25 tok/s) and peak device memory (85,381 MiB per card) are unchanged. One 32K lease with the routed-tile commit as control on both sides (27.51 / 27.44 s) attributes −0.92 s to the index-query commit, −2.64 s to sparse attention and −3.61 s to both. The sparse-attention gain exceeds its ratio-4 stage sum because the kernel also serves the ratio-128 and window layers.

Each commit passed: sealed stage byte audits with a registered replay, zero-spill compilation for sm_80/86/89/90/120/121, terminal-logit equality at 4K and 32K, and two greedy HTTP completions. **Not checked for any of them:** Unit suite, ProductionTestPreflight (waived on this branch until the work is complete), whole-fleet link, execution on any target other than sm_90, hosted lane, image prompts.

## 2. Where stock prefill time went, and why

Per GPU, from instrumented stage traces of stock M17:

| Stage | 4K | 32K |
|---|---:|---:|
| Post-attention (router, routed and shared experts) | 2.06 s | 16.47 s |
| Ingress (nine dense projections, norms, RoPE, indexer input) | 1.32 s | 10.53 s |
| Attention (indexer scoring, top-512, sparse attention) | 0.49 s | 8.08 s |
| Output projection | 0.38 s | 3.03 s |
| TP collectives | 0.05 s | 0.33 s |

Hardware counters are unavailable on this host (`ERR_NVGPUCTRPERM`), so attribution is by knockouts on the production kernels; knockouts are not additive.

- **Post:** routed Gate/Up/Down 61%, router 17% (a scalar loop at about 0.5 TFLOP/s), shared expert 7%, fold 4%. MXFP4 decode and weight reads were each under 1%.
- **Ingress / output:** dense projections are 80% / 99%. Removing activation staging made both slower (+57% / +144%).
- **Attention:** the tensor-core work was about 2% of the scoring span; keys were re-decoded per head group and the query re-staged per key tile. The sparse kernel was held to one block per SM by 162 registers, not by arithmetic or bandwidth.

The common finding: the matrix instructions were fast and badly fed. Every gain in §1 is staging, tiling or occupancy; none changes arithmetic.

## 3. Private builds — these change output bytes and are not published

Whole stack measured together on the published tip, one lease per length (first measurement: runs #61 at 32K, #62 at 4K):

| Build | 4096-A | 32768-A | vs stock |
|---|---:|---:|---|
| Published tip | 2.757 s | 24.007 s | −36% / −38% |
| + dense ingress and output as three exact BF16 terms on wgmma, FP64 flush per K64 | 1.782 s | 16.170 s | −59% / −58% |
| + one BF16 term, FP32 accumulation, no flush | 1.432 s | 13.387 s | −67% / −65% |

Peak memory 86,155 MiB per card (+774 MiB). A third form, one term with the K64 FP64 flush kept, measured 0.04 s (4K) and 0.45 s (32K) slower than the no-flush form on the old base; it needs 242 registers against 128, which rules out two blocks per SM.

Terminal logits against stock on these two prompts: top-1 equal for every build; top-5 overlap 4/5 (4K) and 5/5 (32K); centred logit RMS 0.45 / 0.27 (three-term) and 0.47 / 0.28 (single-term). The published commits and the dense change do not interact: the single-term statistics are digit-for-digit the same with and without the six exact commits.

A same-lease repeat of the 32K request (run #67) measured stock → tip → three-term → single-term no-flush at 38.735382 → 23.913478 → 16.017203 → 13.333766 s (diagnostic host prefill + join). Stock and the tip were archive-exact; both private rows were byte-identical to their own first-measurement rows (0 / 129,280 words each) — the private builds are deterministic across launches. The repeat is a second diagnostic observation, not a timing distribution or an independent accuracy check.

Status: the accuracy verdict (§4) clears the three-term builds and the no-flush single-term build; the with-flush single-term form is inconclusive. The three-term series has been reviewed with no open finding and is still private — publication waits for GPU confirmation of the fixed build (registered replays, startup, one 4K and 32K request pair) — and it is not merged or approved. The single-term forms additionally need a change of the dense arithmetic policy, which is the maintainer's decision.

## 4. Accuracy instrument (verdict at 32 short histories)

The 10-row panel cannot separate arithmetic variants from control. Its replacement uses 240 sealed histories (24–4,096 tokens), complete-vocabulary FP32 logits, one prefill and two decode rows per history, scored in FP64 against an independent CPU PyTorch reference on the exact GGUF, with a paired bootstrap over histories. Margins were registered before any candidate capture (prefill 0.00421, decode 0.02504 nats; provisional). The verdict below is at the 32-reference-history threshold; one reference history takes over 20 minutes on four CPU threads.

**Verdict.** On the 32 pre-registered short histories (24–130 tokens each), the three-term dense builds (output alone, and output plus ingress) and the no-flush single-term build are each equivalent to stock in distance to the CPU reference on both phases: their paired candidate-minus-stock KL confidence intervals lie entirely inside the pre-registered two-phase margins, including the stricter leave-one-out margins. The single-term build that keeps the K64 FP64 flush is inconclusive — its prefill confidence interval exceeds the pre-registered margin (prefill not established), and its decode is equivalent only under the registered margin, not the stricter one.

| Arm | Paired ΔKL vs stock, prefill (95% CI) | Paired ΔKL vs stock, decode (95% CI) | Centred RMS to reference, P/D | Decode top-1 of 64 |
|---|---:|---:|---:|---:|
| Stock (control) | — | — | .1667/.1841 | 62/64 |
| Three-term output only | −.000074 [−.001599,.001436] | +.000247 [−.000873,.001525] | .1690/.1981 | 59/64 |
| Three-term output + ingress | +.000397 [−.001704,.003189] | +.000196 [−.000817,.001340] | .1759/.2006 | 60/64 |
| Single term, whole-K FP32, no flush | +.000868 [−.001082,.003273] | +.000446 [−.000927,.001788] | .1846/.2138 | 62/64 |
| Single term, K64 FP64 flush kept | +.002273 [−.000086,.005035] | +.000425 [−.001769,.002281] | .1889/.2138 | 61/64 |

Measured alongside (direct comparison of the builds to each other, not accuracy):

- **Stock is byte-deterministic:** 720 rows identical across two cold launches, and identical between 512-row and 4,096-row chunking.
- **Any dense change moves logits by about 0.2:** stock → three-term output tile, mean KL 0.0040 / 0.0039 nats (prefill / decode), centred RMS 0.18, top-1 changes on 5/240 and 18/480 rows, with no growth from 24 to 4,096 tokens. A relative stage difference near 1e-6 (three-term) and one near 1e-3 (single-term) land at the same output distance. The executed model has hard thresholds (quantised KV, top-k routing and selection), so equality with stock is not an accuracy property.

Caveats, and why this is not a release or long-context certification:

- **Provisional margins.** The calibration archive is layer-major and only one historical history matches known incremental bytes, so the margins are deliberately provisional calibration, not a release policy.
- **Short histories only.** The reference bank covers only 24–130-token histories, so windowed and long-context quality, other topologies, stochastic continuations, MTP byte-equivalence and general serving quality are not certified. This is not a byte claim about the candidates and not a coded release gate.
- **The reference differs from itself with thread count by a similar amount.** On the first four histories, 4 vs 8 CPU threads differ by KL 0.0060 / 0.0024 and centred RMS 0.19, as much as stock differs from the reference; on the 38-token pilot, 4 vs 8 threads differ in all words with row RMS .140/.102/.497 and 4 vs 16 threads with .261/.186/.853. Against the other reference policy the prefill KL-delta signs reverse, and the same row's engine distance is not generally within that row's own reference spread (0–2 of 4 prefill and 8 decode rows fit the band). Only four histories have both references, so the dual-reference check is explicitly inconclusive.
- **Equivalent mean KL does not imply equivalent RMS or top-1.** The no-flush and with-flush forms have positive paired prefill RMS intervals; relative to the reference, the three-term output-only arm has 3 more decode top-1 mismatches than stock over the 64 decode rows and the three-term full arm 2 more.

## 5. What remains, and bounds

On the published tip the dense projections dominate: per 4K request per GPU their arithmetic is about 1,430 ms in stock form, about 445 ms as three terms and about 95 ms as one term (estimates from stage sums; ingress plus output measure 1,697 / 712 / 363 ms). Next are the post stage (about 20 ms per layer-chunk, half of it routed), attention and non-dense ingress (about 150 ms per 4K request). Attention splits sharply by chunk position (fixture-only; wrong-output knockouts — these readings are the time that remains when the node is replaced by an empty leaf, not the node's cost, and knockouts are not additive): 22.030 ms at the 32K tail (4,095 live rows) against 9.123 ms in the first chunk. Removing the sparse kernel leaves 12.334 ms at the tail and 1.305 ms in the first chunk, so sparse attention is about 9.70 ms at the tail and about 7.8 ms in the first chunk; removing scoring plus top-512 selection leaves 9.702 / 7.835 ms, so scoring plus selection is about 12.33 ms at the tail and about 1.3 ms in the first chunk. Sparse attention dominates the first chunks and every layer without the indexer; scoring plus selection is the larger part only at the long-context tail of the indexer layers. The ratio-128 windows without the indexer measure 5.566 ms at the tail and 2.259 ms in the first chunk against 11.642 / 3.945 ms for stock; the estimates from those endpoints (about 1.96 s saturated-tail, about 0.62 s interpolation) are consistent with the measured 2.64–2.72 s request gain, not a measured layer sum.

Tensor-issue lower bounds per GPU for a 32K prefill at this card's measured rates (894 TOP/s INT8, 412 TFLOP/s BF16; two operations per multiply-add): **3.1 s** with the current arithmetic (three BF16 terms on 1.15e14 dense multiply-adds are 1.67 s alone), **2.0 s** with one dense term, **1.8 s** with one term in sparse attention too. These are bounds, not kernels. The owner-attested reference engine figures are 0.414 / 1.228 / 4.687 s client first-token time at 4,325 / 17,177 / 68,687 tokens (FP8 dense weights, MXFP4 routed, FP8 KV); **not matched: do not divide by them**. Under the current arithmetic policy that range is below the bound.

Both TP participants compute the replicated ingress roles and score all 64 indexer heads for all rows (about 0.9 s per card at 32K); row striping with an ID exchange could recover about half and needs a new collective.

Measured dead ends, so they are not repeated: exponent-add scaling in the routed fold (+5.6 ms; unguarded it is invalid on real scale pairs), removing or batching the sparse kernel's joins, block-wide KV gather, `ldmatrix` for QK and P operands, a compact key index, a dynamic shared-memory overlay for the Q terms, and an issue-ahead L1 hint of the next live compressed key tile (−0.015 ms at 32K tail, −0.065 ms at 64K; below 0.5 ms, so not promoted).

## 6. Megakernel limits as used

One cooperative 256-thread block per SM by default; ≤255 registers; zero spills on every target; static shared memory ≤49,152 B; dynamic shared memory up to 227 KB on sm_90 (the routed tile uses 143,360 B). Two blocks per SM need ≤128 registers; sparse attention uses that on sm_90 only (the cap spills on sm_80/86/89; sm_120/121 are unmeasured and stay at one block).

## Evidence index (host-local)

`weekend/GAP-ACCOUNT.md` §6 (dated lines through Dec 10 04:21 UTC); `weekend/night/n2, n7, n8, n9, n11, n12, n13, n15, n18, n19, n20, n21` reports; `weekend/night/n13/runs/01…67` (every real request cited here); `weekend/night/n14` (accuracy instrument); `weekend/night/n17/ANALYSIS.md` (bounds); `weekend/night/n22` (attention attribution; `runs/attr-*` and `runs/ahead-*` audits); `weekend/night/n23` (three-term review); `poc/RANKED-TABLE.md`. Sealed core and terminal-row SHA-256 values are in the cited reports.

# DeepSeek-V4 accuracy evidence

See `.agents/llaminar-testing/references/accuracy-panels.md`, [prefill arithmetic](DEEPSEEK_V4_PREFILL.md).

## Status

- **No release KLD certification.** DeepSeek-V4 is absent from `scripts/ci/release_accuracy_panels.py`.
- **Paired frozen-history panel:** Dec 17 and 18 automatic families passed 94/94 against `14befeff9`.
  Each reproduced the control's logits with one CUDA and one hosted CPU participant (static), including reset.
- **Dec 21 CUDA TP2:** Peer236 `80f0f899b3f2…` and TC8 `c00ec1f2bbb3…` reproduced all 1,152
  unstripped answers (`60277c52e14e…`) without regrading. A recount
  (`6616719d0336433d`) matched all 7,905 completion IDs, finish reasons and prompt echoes. Authored TP2, 1M, no MTP, greedy, thinking off, seed 42, limit 64, EOS stop. Not [#84 logit equality](DEEPSEEK_V4.md).
  Exact: 469 vs vLLM 475/467/477. Paired difference −0.347 pp; one-sided 95% lower bound −1.389 pp
  clears −2 pp (40,000 question resamples, seed 20261218). Non-inferiority only. The Dec 18 control
  failed (460, lower bound −2.141 pp).
- **Dec 24 tensor-core decode:** same panel, same scores (469), 1,110 of 1,152 texts equal. Little
  power for decode: [limits](DEEPSEEK_V4.md#decode-projections-on-tensor-cores-2026-12-24).
- **Dec 25 joint HC pass:** same panel, **464**, −0.78 pp, one-sided 95% lower bound −1.82 pp,
  905 texts equal. Non-inferiority only.
- **Static TP2 + two CPU shards:** TC8 matched its prior mixed build, including resets.

### Archived cross-topology comparison

Auto100 `ac8773b5e87869b2`: TP2 and mixed agreed on all 19 winners but differed in
2,456,319 of 2,456,320 FP32 words. Each reproduced its own reset bytes. Both missed
`archive-b33:decode:1` against CPU. Prompt-balanced **KL(CPU ‖ native)** in nats:

| CPU reference | TP2 prefill / decode | Mixed prefill / decode |
|---|---:|---:|
| Layer-major, 10 short rows | 0.007343 / 0.006384 | 0.008134 / 0.007587 |
| Grouped BLAS, 9 long rows | 6.916e−6 / 2.472e−6 | 2.821e−7 / 9.051e−7 |

Same 33,024 context, different chunks: TP2 12,288 / 16,384, mixed 4,096. Not a
placement-only test, [512-row replay](DEEPSEEK_V4_BENCHMARK.md#static-mixed-execution-dec-22)
or mixed answer qualification. Diagnostic `723ac01cd364073b`.

## Frozen-history paired panel

A paired diagnostic between a control build and a candidate build, both scored against one CPU/FP32
exact-GGUF PyTorch reference. It changes no release acceptance.

| Path | Content |
|---|---|
| `scripts/ci/deepseek4_frozen_panel.py` | `collect` (reference bank; `--execution incremental-cached` or `layer-major` and `--threads` are required), `score` (one topology), `gate` (paired policy over the required topologies), `diagnose` |
| `python/reference/deepseek4.py` | PyTorch reference with streamed weights, cached text histories and layer-major `frozen_text_logits` |
| `src/v2/tools/ModelKLDCanary.cpp` | native observer for a `llaminar.deepseek4-frozen-history.v1` workload |
| `scripts/ci/deepseek4_fixed_k_paired_gate.json` | gate policy (SHA-256 `d95a488d8a8327a1bc21bb0152cb29f4c1d6caaa8e60bc4b92273e78cec5f344`) |
| `scripts/ci/full_vocabulary_metrics.py` | shared FP64 metrics, including `top_five_mass_displacement` (displaced and entering reference mass) |
| `tests/v2/fixtures/deepseek4_frozen_panel/` | scored metrics of nine retained verdicts (no logits, prompts, weights or paths) |
| `tests/v2/unit/scripts/test_deepseek4_frozen_panel.py` | verdict replay and rejection tests: `V2_Unit_DeepSeek4FrozenPanelReplay`, `V2_Integration_DeepSeek4FrozenPanelReplay` (ProductionTestPreflight) |
| `tests/v2/integration/tools/test_model_kld_canary_deepseek4_rejection.py` | observer rejection paths: `V2_Integration_ModelKLDCanaryDeepSeek4Rejection` |

Not in the repository: the history descriptor (its prompt IDs come from a serving tape whose
redistribution is not established), the host driver scripts, the logit banks and the model. There is no
synthetic DeepSeek-V4 GGUF for tests; the unit test drives `collect` against a stand-in model.

**Workload.** Descriptor `workload.json` SHA-256 `2371b998749c35060b1bfd1676a7b005e3c63edc993054344b8a19bb4970cd56`:
three histories (`archive-a15`, `archive-b33`, `needle-127`: 15, 33 and 127 prompt tokens with 2, 2 and 3 decode
rows), 10 scored rows, vocabulary 129,280. Model `DeepSeek-V4-Flash-Vision-Exp-UD-Q8_K_XL`, five splits,
Hugging Face revision `87ce15810931a270f165e5e50439cd446f6b4ba5`.

**Checks.** Per topology: row KL increase ≤ 0.025 and TV increase ≤ 0.03 on each of the 10 rows; per group of
`(context_group, phase, decode_offset)`, for individual and pooled decode offsets, mean KL increase ≤ 0.005,
mean top-5 overlap decrease ≤ 0.10 and top-1 agreement decrease ≤ 0.34 — 47 checks. The gate requires
`cuda-tp2` and `cuda-hosted-cpu-experts` (94 checks). Missing offsets, including the pooled decode offset, are
rejected.

**Observer.** Exact model, one local rank (separate two-rank diagnostic for mixed), MTP and prefix cache
off, fresh output. The scorer requires distinct, aligned, byte-equal reset banks for every history.

**Reference bank.** CPU, FP32, PyTorch `2.11.0+cu128`, 4 threads, layer-major execution; banks
`350dc6c39718…` (`archive-a15`), `d0e215a9f8b3…` (`archive-b33`), `00c45f0f31d5…` (`needle-127`); receipt
SHA-256 `10329460…3be311`. The receipt records `reference_execution: incremental_cached`, but the bank was
produced layer-major; a correction file stands beside the immutable receipt on the measuring host.

- Layer-major re-collection with PyTorch 2.15 (CPU) and 4 threads reproduced all three banks byte for byte.
- Incremental-cached collection reproduces `archive-a15` exactly (387,840/387,840 words) but not the other
  two: with PyTorch 2.15 and 8 threads, `archive-b33` differs in 387,839 of 387,840 words and its `decode:1`
  reference top-1 changes from 260 to 270. Execution order is part of the reference identity; absolute KL
  against a bank collected another way is not comparable, while paired deltas against one bank remain valid.
- The reference pins the model splits by path, inode and timestamps, and correctly refuses moved files;
  content is verified with the retained split manifests.

**Reproducibility.** The published scorer and gate rebuilt all 18 retained score receipts and nine verdicts
byte for byte from the raw banks. Single-threaded BLAS changes gated values by at most 1.1e-15 and no verdict.

### Results

Historical profiles paired against the original arithmetic on TP2 (2 × H100 NVL):

| Candidate | TP2 checks failed | Failing checks |
|---|---:|---|
| FP8 indexer, shared FP8, grouped BF16, **compensated** HC mixer | 0/47 | None at 4,096 or 12,288 rows; both widths match byte for byte including reset |
| FP8 indexer, shared FP8, grouped BF16, single-term BF16 HC mixer | 2/47 | `compressor-boundary` decode offsets 1 and 2: top-5 overlap 1.0 → 0.8 (decrease 0.20) |
| Same, HC mixer off | 3/47 | `archive-b33:decode:0` TV +0.0326; the two top-5 checks above |
| Mixer profile plus R4 K64 | 7/47 | `archive-a15:decode:0` KL +0.0323, TV +0.0382; two top-5 losses; group mean KL short/decode/0 +0.0177, short/decode/pooled +0.0099, short/prefill +0.0051 |
| Grouped FP8 routed prefill, mixer off | 1/47 | needle decode 2 top-5 (winner unchanged, displaced reference mass 2.2e-7) |
| Grouped FP8 routed prefill, BF16 mixer | 6/47 | short-history KL/TV, including `archive-a15:decode:0` KL +0.0351, TV +0.0440 |

All arms reproduced their reset banks byte for byte, and all arms keep the reference top-1 on every row except
`archive-b33:decode:1`, where the native arms and the reference disagree throughout.

The nine retained verdicts in the fixture (2026-12-06, control `f924bd935`, both topologies, 94 checks) record
the FP64 counted-arithmetic steps: shared expert (`adb825d29`) and query (`be959e9d6`) passed 94/94 when
limited to device-only topologies; FP64 ingress-normalized (83/94), router (87/94), full ingress (89/94),
query on all topologies (91/94), shared on all topologies (93/94), shared Down (92/94) and shared Gate/Up
(91/94) failed. Earlier BF16 variants failed: single-term 85/94, three-term 88/94 (all failures on hosted
rows), compensated K64 85/94.

### Automatic Hopper TP families

Dec 17 direct queries (`1bd314fd3ecd…`) and Dec 18 E4M3 keys (`640b3ba6f0c0…`) each passed
30/30 on both supplementary TP2 panels below, all winners matched. Mean prefill/decode KL:

| Build | Short | Competitive | Long |
|---|---|---|---|
| Dec 17 | 0.007176/0.008160 | 1.38e−6/1.57e−6 | 1.05e−6/1.35e−6 |
| Dec 18 | 0.007176/0.008160 | 6.87e−7/1.28e−6 | 1.06e−5/1.25e−6 |

Each matched its development witness's original/reset FP32 bytes at 12,288 rows and, on short
and long, at 4,096. Development improved 23→24→25/48. Selections `de09d83fea65…` and
`e13ebaf6f53f…` were frozen before testing. Same exact rubric below, one native pass per build,
two vLLM passes. Confirmation and validation each add 24 new questions per task. Never pool splits.

| Split | Native | vLLM | Native wins/losses vs better pass | Paired 95% interval (pp) | Sign p |
|---|---:|---:|---:|---:|---:|
| Dec 17 original | 28/72 | 31, 29 | 1/4 | −11.11 to +1.39 | 0.375 |
| Dec 17 confirmation | 65/144 | 68, 66 | 5/8 | −6.94 to +2.78 | 0.581 |
| Dec 18 original | 29/72 | 31, 29 | 0/2 | −6.94 to 0 | 0.500 |
| Dec 18 confirmation | 66/144 | 68, 66 | 5/7 | −6.25 to +3.47 | 0.774 |
| Dec 18 validation | 66/144 | 71, 70 | 3/8 | −8.33 to +0.69 | 0.227 |

Length stops counted (Dec 17, Dec 18, vLLM 0, vLLM 1): 0/0/2/2, 2/1/5/2 and –/4/3/4.

### Dec 17 supplementary TP2 diagnostics before direct queries

Release candidate (core SHA-256 `df0162638480…`), compared to default arithmetic at `14befeff9`. The
short panel above has no competitive top-512 selection. Two more panels exercise this regime, including
the first competitive position (2,052 tokens). Each has three prefill rows and two forced decode rows per
prompt. The same paired limits passed 30/30 on each. All candidate rows reproduced after reset. The old
single-term mixer and default profiles retained their respective short and long banks from `14befeff9`.

| Prompt lengths | CPU/FP32 reference | Mean prefill / decode KL (nats) | Top-1 agreement | Mean top-5 overlap (prefill / decode) |
|---|---|---:|---:|---:|
| 2,052 / 2,560 / 4,096 | PyTorch 2.15 layer-major, 4 threads | 5.09e−7 / 1.73e−6 | 9/9 | 0.80 / 0.833 |
| 2,052 / 4,096 / 32,768 | query-blocked, grouped BLAS, 8 threads | 9.34e−8 / 9.75e−7 | 9/9 | 0.80 / 0.90 |

The second reference uses the same GGUF but different arithmetic order; it is a host-local diagnostic,
not the standard collector. On the six shared rows the CPU orders agree on winners but differ by up to
4.66e−6 nats KL and 1.57e−5 TV. The 32K prefill row alone has KL 2.20e−7 and TV 3.68e−6;
all three 32K top-five sets match. These rows overlap across panels and do not measure free answers.

### Known weaknesses of the short panel

- Three prompts and 10 scored rows per topology; many group checks rest on one prompt. No long prefill is
  scored.
- A group that loses one top-5 token on one of two prompts has a decrease of exactly the limit (0.1, evaluated
  as 0.09999999999999998), which passes; eighteen retained checks sit there.
- Near-tie rows decide verdicts: FP64, which is more precise than the control, fails for the router and
  normalized ingress through route and token flips. One control row already scores KL 0.155 on TP2 (0.021
  hosted), and two accepted configurations differ on it by more than the row limit.
- Scores depend on the BLAS build in the last bits.

## Larger reference instrument (host-local, provisional)

240 sealed histories (24–4,096 tokens), complete-vocabulary FP32 logits, one prefill and two decode rows each,
scored in FP64 against an independent CPU PyTorch reference with a paired bootstrap over histories. Margins
(prefill 0.00421, decode 0.02504 nats) were registered before any candidate capture and are provisional. At
the 32-reference-history threshold (24–130 tokens), the three-term BF16 dense builds and the single-term
no-flush build were equivalent to the control within those margins. The reference differs from itself with
CPU thread count by a similar amount (4 vs 8 threads: KL 0.0060/0.0024), so this is not a release or
long-context certification. One reference history takes over 20 minutes on four CPU threads.

## Answer quality against vLLM

### Dec 17 blinded 32K evaluation

The first Release candidate (`df0162638480…`) was frozen after three sub-4 s cold prefills. A separate
host-local test used 72 synthetic ledger questions, 32,768 identical prompt IDs per engine, 1M context,
no restored tokens, thinking off, greedy, seed 42, 64 completion tokens or EOS. A frozen key graded
anonymous responses exactly after stripping surrounding whitespace only. No exclusions. Both vLLM 0.34
passes used the official checkpoint with the deployed DSpark policy and independent cache salts.

| Engine | Retrieval | Two-hop | Comparison | Sum | Code | Filter | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM 1 | 12 | 0 | 5 | 5 | 4 | 5 | 31 |
| vLLM 2 | 12 | 0 | 4 | 5 | 4 | 4 | 29 |
| Compensated | 12 | 1 | 2 | 4 | 1 | 7 | 27 |

**Failed:** required at least the better pass overall. Candidate wins/losses: 3/7 and 4/6, paired
bootstrap 95% score differences −13.89 to +2.78 and −11.11 to +5.56 percentage points respectively.
A confidence interval including zero is not evidence of parity. The six task types share a template;
this is not a general benchmark. On the separate 97 repeated teacher-forced histories below, the
compensated profile scored 94.63% top-1 and 91.37% top-5; its top-1 delta was −0.56 pp (−4.30, +2.65).

### Earlier single-term mixer evidence

On 8 × 256 teacher-forced rows (vLLM top-20 logprobs only), equal-history top-1 agreement was
95.19% for vLLM vs itself (95% CI 90.86–98.63) and 95.27% for BF16 vs vLLM (91.49–98.45).
The difference (+0.08 pp, −3.61 to +3.23) establishes neither superiority nor equivalence.
Keep full-logit and generated-answer panels separate. Freeze prompts, sample sizes, margins and
graders; record admission, stops and sampling.

## Reference-pack exposure

`release_accuracy_panels.reference_implementation` hashes every `python/**/*.py` file. Changes to
DeepSeek-V4 reference code therefore invalidate Qwen3.8 and QFN reference pack keys too.

## Host-local evidence

On the PCAI host: `~/ds-perf-findings/prefill-lane/panel-preservation/` (650 MB, read-only; `MANIFEST.sha256`
of 659 files, SHA-256 `40c7537b8c9b0b9b291b0f90366756b53783e613fecd058d61a790a149792c73`) holds the collector
source bundle, descriptor, policy, driver scripts, reference receipt and banks, the control and nine variant
receipts, and the reproduction outputs. Later panel receipts are under `day1211/d96/` and
`day1214/*/kld01/` in the same lane.

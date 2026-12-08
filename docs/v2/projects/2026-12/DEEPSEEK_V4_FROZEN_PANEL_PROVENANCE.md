# DeepSeek-V4 frozen-history paired panel: provenance and reproducibility

Status 2026-12-06. Written by the ds-perf session (PCAI host). It records how the "94-check" panel that gated
the DeepSeek-V4 prefill publications of 2026-12-06 was produced, what is now in the repository, what stays on the
measuring host, and what is still missing.

The panel is a paired diagnostic between a control build and a candidate build. It is not a release panel and
changes no release acceptance. Procedure and commands: `.agents/llaminar-testing/references/accuracy-panels.md`,
section "DeepSeek-V4 frozen-history paired panel".

## 1. What is in the repository now

| Path | Content |
|---|---|
| `scripts/ci/deepseek4_frozen_panel.py` | `collect` (reference bank, explicit execution order), `score` (one topology against the reference bank) and `gate` (paired policy over all required topologies) |
| `python/reference/deepseek4.py` | the PyTorch reference with streamed weights, cached text histories and the layer-major `frozen_text_logits`; byte-identical to the file that produced the retained reference bank (SHA-256 `ab4945d2…e91053`) |
| `src/v2/tools/ModelKLDCanary.cpp` | the native observer for a DeepSeek-V4 descriptor, inside the existing canary tool |
| `scripts/ci/deepseek4_fixed_k_paired_gate.json` | the policy, byte-identical to the one used on the host (SHA-256 `d95a488d…5f344`) |
| `tests/v2/fixtures/deepseek4_frozen_panel/` | scored metrics of the nine retained variants (175 KB; no logits, prompts, weights or paths) |
| `tests/v2/unit/scripts/test_deepseek4_frozen_panel.py` | replay of the nine verdicts and rejection tests; registered as `V2_Unit_DeepSeek4FrozenPanelReplay` and `V2_Integration_DeepSeek4FrozenPanelReplay` (ProductionTestPreflight) |

Not in the repository: the history descriptor (prompt token IDs), the host driver scripts, the logit banks and
the model. The collection path is published as a diagnostic. Nothing runs it by default and it grants no release
eligibility (section 5).

## 2. Pins of what actually ran

| Item | Pin |
|---|---|
| Collector, scorer and native observer source | local commit `5a32fa2625594656e9b136da14695e6d1776fbbf`, tree `b2ec13fb…b3c1c1`, parent `0faf0b781` (on the remote branch); local branch `pcai/deepseek4-frozen-panel` |
| Layer-major collector actually used for the reference | `python/reference/deepseek4.py` SHA-256 `ab4945d2…e91053`, `scripts/ci/deepseek4_frozen_panel.py` SHA-256 `3ac7563f…9df75`, both uncommitted edits on top of `5a32fa262` |
| History descriptor (`workload.json`) | SHA-256 `2371b998749c35060b1bfd1676a7b005e3c63edc993054344b8a19bb4970cd56`; 3 histories (15, 33 and 127 prompt tokens; 2, 2 and 3 decode rows), 10 scored rows, vocabulary 129,280 |
| Paired policy | SHA-256 `d95a488d8a8327a1bc21bb0152cb29f4c1d6caaa8e60bc4b92273e78cec5f344` |
| Model | `DeepSeek-V4-Flash-Vision-Exp-UD-Q8_K_XL`, 5 GGUF splits, Hugging Face revision `87ce15810931a270f165e5e50439cd446f6b4ba5`; split SHA-256 verified on download (first split `1f2eb50c…ec5546`) |
| Reference bank | CPU, FP32, PyTorch `2.11.0+cu128`, 4 threads; receipt SHA-256 `10329460…3be311`; banks `350dc6c3…` (archive-a15), `d0e215a9…` (archive-b33), `00c45f0f…` (needle-127) |
| Control arm | Release build of `f924bd9357cd4c709893e507e8e03faac1cf2272`, observed once per topology and shared by all nine variants |
| Native observer | built per candidate from `src/v2/tools/ModelKLDCanary.cpp` at `5a32fa262` (SHA-256 `a9901272…c2b488`) against that candidate's Integration headers and Release core. The published file differs in the failure publication only (section 5) |
| Scoring environment | Python 3.12.16, NumPy 2.5.5 (scipy-openblas 0.3.34, SkylakeX kernel, default threads) |
| Topologies | `cuda-tp2` (2× H100 NVL, dense TP2) and `cuda-hosted-cpu-experts` (1 CUDA continuation plus CPU expert tier, 136 GPU expert slots) |

## 3. The nine retained verdicts

Candidate pins are commits on top of `fa47965ee`. SHA-256 values are abbreviated; the fixture carries them in
full.

| Receipt | Candidate | Checks passed | Verdict | Verdict SHA-256 | TP2 score SHA-256 | Hosted score SHA-256 |
|---|---|---:|---|---|---|---|
| `b2-ingress-67cf` | `67cf556c9` | 89/94 | fail | `42beaa07c3303dd8` | `66236aa76fa84518` | `c928cc3fe0806e64` |
| `b2-ingressNormalized-7cca` | `7cca09af6` | 83/94 | fail | `ba33626cd6324cc4` | `7cc431ac457b5de0` | `72af5dd7d8804fe9` |
| `b2-ingressQuery-e6b4` | `e6b4b91d2` | 91/94 | fail | `d1247d410920627e` | `5760e7ba67a19fcf` | `b90b57ad16b60766` |
| `b2-queryDevice-be95` | `be959e9d6` (published) | 94/94 | pass | `09965060a006e2f4` | `4a41dcb5779ba76d` | `76454ef2a12fdecf` |
| `b2-router-a16d` | `a16db3815` | 87/94 | fail | `b53f57d25592fb9d` | `754c046d2f52670a` | `7dc028470bc0ce21` |
| `b2-shared-d8ee` | `d8eeede3e` | 93/94 | fail | `5bdf2dab9e98ebbb` | `944cf24ff93aae9f` | `29b502e9920414d1` |
| `b2-sharedDevice-adb8` | `adb825d29` (published) | 94/94 | pass | `b474f0605a19398f` | `944cf24ff93aae9f` | `76454ef2a12fdecf` |
| `b2-sharedDown-1874` | `18749666c` | 92/94 | fail | `e0f56a83935b796a` | `d7cb1c9fedc7ceb5` | `684d9b22b0dd4069` |
| `b2-sharedGateup-9a55` | `9a55275e1` | 91/94 | fail | `4b26c81cbd60aac3` | `6663abd0f27f1abc` | `09d55519095db221` |

Two cross-checks fall out of the hashes:
- `adb825d29` and `d8eeede3e` have the same TP2 score. Device-only gating did not change TP2 bytes.
- `adb825d29` and `be959e9d6` have the same hosted score. The device-only query change left the hosted lane
  untouched.

The panel of the published `fa47965ee` used the same tooling. Its receipts are retained on the host but are not
part of this replay.

## 4. Reproduction proof

1. **From raw logit banks, on the measuring host, CPU only.** The published scorer and gate were run on the
   retained reference bank and native banks of all nine variants. All 18 score receipts and all 9 verdicts are
   byte-identical to the originals. Script: `reproduce-frozen-panel-verdicts.sh` in the host lane notes.
2. **With a different BLAS thread count.** With single-threaded BLAS the score receipts differ in the last bits
   (largest change of any gated value 1.1e-15). Every pass/fail and all nine verdicts are unchanged. The closest
   KL or total-variation check is 1.8e-4 from its limit.
3. **From the repository alone.** The unit test rebuilds each original score receipt from the fixture, checks its
   SHA-256, runs the gate and compares the SHA-256 of the printed verdict with the original. This needs no host
   data.

## 5. The collection path: published as a diagnostic

Approved for this pull request as an explicitly labelled diagnostic, not release acceptance.

**Reference collection.**
- `python/reference/deepseek4.py` is the recovered layer-major file, unchanged. Its SHA-256 equals the
  `reference_source_sha256` in the retained reference receipt, so that bank is tied to published source.
- `collect` requires `--execution incremental-cached` or `--execution layer-major` and `--threads`. There is no
  default. The receipt records the order that ran, the thread count and the collector's SHA-256. The original
  collectors wrote `incremental_cached` in both cases.
- Every statement of the committed incremental collector and of the recovered layer-major collector is present
  in the published `collect`. Only the receipt fields changed.
- With the published tree, both orders were run on the synthetic BF16+MXFP4 model on the host: all three banks
  are byte-identical between the orders and to the banks of 2026-12-05 (10 rows × 129,280 words).
- Existing callers are unaffected on that model: `forward` logits (37 rows), 112 captured stage tensors and a
  greedy continuation are byte-identical between the previous and the published `deepseek4.py`, and the DSpark
  and vision reference modules import against it.

**Native observer.**
- `ModelKLDCanary.cpp` dispatches a `llaminar.deepseek4-frozen-history.v1` workload to a DeepSeek-V4 observer. It
  reuses the forced-trajectory row observer of the QFN request. It requires the exact model file, one local rank,
  MTP off, prefix cache disabled and a fresh output directory, and it replays the first history after reset and
  requires equal bytes.
- The published file differs from the one that ran (SHA-256 `a9901272…c2b488`) in one respect. The original
  changed the shared failure publication for every workload. The published file keeps the QFN failure
  publication as it was and applies the new rule only to a DeepSeek-V4 workload: a rejected request neither
  creates the output directory nor replaces an existing receipt. DeepSeek-V4 behaviour is the same as what ran.
- QFN compatibility evidence, device-free, on the host: the original and the changed tool were built against the
  same `be959e9d6` Integration core. `--help` and `--describe-config` (the two registered CLI tests) pass, and
  the `--describe-config` output is byte-identical. Seven QFN-path failure cases (bad arguments, unparsable
  workload, legacy schema, incomplete QFN request, each with absent, empty and already published output
  directories) give identical exit codes, output and receipts with both tools.
- **Not run:** a real QFN observation with the changed tool. The host has no QFN model and no GPU work was
  allowed. The QFN-reachable changes are two renamed functions, three renamed error messages and a phase scope
  that is now constructed conditionally and always for QFN.

**Still not in the repository.**
- The host driver scripts that start the observer on the two topologies.
- Still open for the DeepSeek-V4 observer: a real observation through the changed tool and a registered success-path test. The three rejection paths are registered as a device-free regression, `V2_Integration_ModelKLDCanaryDeepSeek4Rejection` (`tests/v2/integration/tools/test_model_kld_canary_deepseek4_rejection.py`); before that registration, its rejection behaviour was checked by hand on the host.
- A synthetic DeepSeek-V4 GGUF for tests. The unit test drives `collect` against a stand-in model and does not
  exercise the reference arithmetic.

No existing machinery takes DeepSeek unchanged:
- The release panel (`release_accuracy_panels.py`) needs a model entry, a reference family and a native
  full-stage parity cell.
- The QFN corpus tools validate QFN source geometry and must not be used for other models.

**Hashed inputs.** `release_accuracy_panels.reference_implementation` hashes every `python/**/*.py` file,
`scripts/docker`, `scripts/build`, `Dockerfile`, `requirements.txt`, `release_accuracy_panels.py` and both prompt
files into the key of every release reference pack. So:
- Publishing the collector's `python/reference/deepseek4.py` changes the key of every Qwen3.8 and QFN reference
  pack. They regenerate at the next release-candidate panel run. Canonical hashing is unchanged: no file was
  excluded from the hash and no pack may be reused or relabelled across keys.
- The pull request that carries this branch already changes five hashed files relative to its base
  `qfn-megakernels` (`python/reference/deepseek4.py`, `deepseek4_dspark.py`, `deepseek4_vision.py`,
  `loaders/dequantize.py`, `loaders/gguf_parser.py`). The keys therefore change when it merges, whether or not
  the collector is added.
- The published scorer avoids the hashed set. It calls the unchanged `summarize` with an infinite row limit and
  drops the constant `passed` field. The original scorer used a 7-line `apply_limits` parameter in
  `release_accuracy_panels.py` instead; that edit is not published.

One hashed file changed with the publication of the collection path: `python/reference/deepseek4.py`. The
exposure below was recorded before that change. No pack was regenerated.

**Reference-pack exposure, checked 2026-12-06.** The implementation part of the key is the map of hashed files
to SHA-256. Computed with the branch's own `reference_implementation` on four source trees:

| Source | Files | SHA-256 of the map | Differs from the previous row in |
|---|---:|---|---|
| `develop` `cb36cc149` | 170 | `40d9957e…63cf8cf` | — |
| base `qfn-megakernels` `31779e0c0` | 170 | `40d9957e…63cf8cf` | nothing |
| this branch `fbce6d83f` | 173 | `07963ba2…e56805e` | the five files listed above (3 added, 2 changed) |
| this branch with the collection path published | 173 | `555e72da…2d5406a` | `python/reference/deepseek4.py` only |

What follows:
- Packs built from `develop` or the base stay valid between those two. This pull request invalidates them when
  it merges, with or without the collector.
- Publishing the collection path additionally invalidates only packs that were built from this branch's earlier
  map (`07963ba2…`). None is known; see "Unknown" below.

Verified:
- No release reference key has ever been published. The panel script entered `develop` on 2026-11-13. The latest
  release (`2026-09-27.1`) predates it and has no accuracy assets. `master` does not contain the script.
- No certification or release workflow has run past source admission since 2026-09-27. On this branch only
  pull-request workflows ran, and they were skipped.
- The PCAI host holds no release reference pack.

Unknown:
- The persistent cache of the certification runner (`release-accuracy-references` beside its staged models).
- Packs from local panel runs on other hosts.
- A pack receipt stores only its key, not the file map. Exposure on a host can therefore only be checked there:
  compute `reference_key` for each planned row at a given checkout and test whether that directory exists.

Regeneration estimate (derived, not measured): one pack per model holds 22 histories, about 2,140 prompt tokens
and 132 cached decode steps. For the dense 27B model that is about 120 TFLOP of FP32 work plus one weight
dequantization and the full-stage snapshot writes. Upper bound: 1 hour per model on a host with 32 physical
cores, so 2 hours wall (64 core-hours) for both models; both ISAs share the packs. The first cold run on the
certification runner should replace this figure.

## 6. Provenance correction to the reference receipt

The reference receipt (`reference.json`, SHA-256 `10329460…3be311`) is immutable and is not edited. A correction
file stands beside it on the host (`reference.provenance-correction.json`):

| Field | Receipt says | Actual |
|---|---|---|
| `reference_execution` | `incremental_cached` | layer-major (`DeepSeekV4Reference.frozen_text_logits`) |
| `reference_source_sha256` | `ab4945d2…e91053` | correct; this is the uncommitted layer-major file, not the `5a32fa262` version (`96dad79e…`) |
| collector script | not recorded in the receipt | `3ac7563f…9df75`, recorded in the pre-run input hashes |

- Both collector files were reconstructed from the recorded edits and equal the pre-run hashes.
- Equivalence of layer-major and `incremental_cached` on the real model is **proven for one history only**
  (below). The bank must not be called equivalent or used as a canonical reference on that basis.
- Stage 1 check, 2026-12-06, CPU only. The committed incremental collector of `5a32fa262` ran unchanged on the
  same descriptor with the settings of the layer-major run (PyTorch `2.11.0+cu128`, 4 threads). It was stopped
  when the first history was complete.

  | Extent | Result |
  |---|---|
  | History `archive-a15`: 15-token prefill row and 2 decode rows | 387,840 of 387,840 FP32 words bit-identical to the layer-major bank; both files have SHA-256 `350dc6c3…708061` |
  | Histories `archive-b33` (33 tokens) and `needle-127` (127 tokens, 3 decode rows) | not checked |

  Elapsed 462.7 s. Other light CPU work ran on the host at the same time, which affects the elapsed time only.
  The incremental path re-reads the weights on every forward call, so the two unchecked histories cost more; that
  run is not approved.
- The nine verdicts keep their recorded gate semantics, including the top-5 boundary cases in section 7. Nothing
  is reclassified in retrospect.

## 7. Known weaknesses of the evidence

- **The layer-major collector was never committed.** Its working copy under `/tmp` was deleted during worktree
  cleanup on 2026-12-06 at 15:46 UTC. Both files were reconstructed by replaying the recorded edits on the
  `5a32fa262` versions. The reconstruction matches the SHA-256 values that were written before the reference run,
  so it is exact.
- **Layer-major equals the incremental path on a tiny model and on one real history.** On the real model, two of
  the three histories are unchecked (section 6).
- **The prompt token IDs are not published.** They come from a serving tape on the host. Whether that text may be
  redistributed is not established.
- **The panel is small.** Three prompts and 10 scored rows per topology. Of the 54 group-mean checks, 30 rest on
  one prompt.
- **Eighteen top-5 checks pass by one rounding step.** A group that loses one top-5 token on one of two prompts
  has a decrease of 0.1, the limit. In binary it evaluates to 0.09999999999999998 and passes. One more swap fails.
- **Scores depend on the BLAS build in the last bits** (section 4, item 2). The shared KL reduction is a BLAS dot
  product.

## 8. Host-local preservation

On the PCAI host, `~/ds-perf-findings/prefill-lane/panel-preservation/` (650 MB, read-only). Its
`MANIFEST.sha256` lists 659 files and has SHA-256 `40c7537b8c9b0b9b291b0f90366756b53783e613fecd058d61a790a149792c73`:
- `source/`: git bundle and patch of `5a32fa262`, and the reconstructed layer-major files with their diff;
- `recovery/`: the recorded edits and the pre-run input hashes;
- `inputs/`: descriptor, policy, original gate evaluator, driver scripts and observer build scripts;
- `reference/`: the reference receipt, banks and logs;
- `control/` and `verdicts/`: native banks, receipts, scores and verdicts of the control and the nine variants;
- `reproduction/`: the outputs of the reproduction runs in section 4.

The correction file of section 6 was written after the manifest was sealed. It is in the original receipt
directory, not in the preserved copy.

The native receipts hold absolute bank paths. Re-scoring reads the original receipt directories; the preserved
copies are byte-identical per the manifest.

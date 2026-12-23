---
name: new-model-onboarding
description: End-to-end onboarding, megakernel implementation, roofline tuning, KLD accuracy certification, 10-stage OpenCode signoff, release CI/CD integration, and README model-support sync checklist for adding any new model architecture to Llaminar V2 across all blessed topologies (4xMI50, 2xCUDA, 2xCUDA+2xCPU, 4xROCm+2xCPU) and admitted Unsloth GGUF quants.
---

# New Model Onboarding & Certification Checklist

Follow this checklist whenever adding a new model architecture or model family
to Llaminar V2. A model is **not** merge-ready or release-certified until every
applicable gate below passes on the real optimized production path.

> **No shortcuts, no silent omissions, no fallbacks.** Every supported mode is
> a first-class implementation. If a quant or topology cannot be admitted due
> to genuine hardware VRAM/RAM limits, record the exact admission rejection
> (bytes required vs. bytes available) — never silently omit a blessed topology.

## 1. Blessed Topologies

All four **blessed topologies** are mandatory certification targets for every
new model. None may be omitted unless the model/quant genuinely fails
`PhysicalMemoryAuthority` admission on that hardware:

| Blessed Topology | Execution Mode | Required Coverage |
|---|---|---|
| `4×MI50` | ROCm TP4 (resident GPU) | Highest admitted quant(s) + all smaller admitted Unsloth quants |
| `2×CUDA` | CUDA TP2 (resident GPU, e.g., 2×RTX 3090) | Highest admitted quant(s) + all smaller admitted Unsloth quants |
| `2×CUDA + 2×CPU` | CUDA + CPU ExpertOverlay (heterogeneous MoE / capacity tier) | Admitted quants exceeding 2×CUDA resident VRAM (and matched baseline where applicable) |
| `4×ROCm + 2×CPU` | ROCm + CPU ExpertOverlay (heterogeneous MoE / capacity tier) | Admitted quants exceeding 4×MI50 resident VRAM (and matched baseline where applicable) |

For non-MoE (dense) models or quants that fit fully resident on GPU, verify
each GPU-resident topology (`4×MI50`, `2×CUDA`) and any supported capacity/PP
placement on the heterogeneous topologies as applicable.

## 2. Declarative Graph & Persistent Megakernel Implementation

Implement the target architecture directly across **all three backends: ROCm,
CUDA, and CPU** (never ship a fragmented per-op GPU chain as a "first pass"):

- **Declarative model wiring ("own the model graph, share the engine"):**
  Register via `GraphBuilderRegistry`, `SchemaFactoryRegistry`, and
  `GraphConfigBuilderRegistry`, keeping graphs per-device and symmetric with
  explicit graph collectives and `PhysicalMemoryAuthority` admission.

### Graph, Schema, Config & Registration Layout

Every new architecture owns its own declarative graph, schema, and config
builder directly over model-neutral services — never by subclassing another
model family:

- **Canonical locations:**
  - `src/v2/models/<arch>/`: `<Arch>Graph` (`final : public IGraphBuilder`),
    `<Arch>SchemaFactory` (`final : public ISchemaFactory`),
    `<Arch>GraphConfigBuilder` (`final : public IGraphConfigBuilder`),
    `<Arch>Config.h`, and `<Arch>BufferLayout.h`.
  - `src/v2/models/ModelRegistrations.cpp`: register the architecture in
    `GraphBuilderRegistry`, `SchemaFactoryRegistry`, and
    `GraphConfigBuilderRegistry`.
  - `src/v2/models/ModelCapabilities.h`: declare truthful execution/parallelism
    capabilities (`pipeline_parallel`, `mtp`, `moe_overlay`, etc.).
- **Model-neutral services to compose (`src/v2/models/common/` and `src/v2/execution/`):**
  - `ParticipantGraphCore` — participant/rank template wiring, arena resolver
    helpers, collectives, embedding/LM-head/forward graph scopes.
  - `MoERoutedFFNService` — shared MoE routing, FFN, and ExpertOverlay wiring
    parameterized via typed `MoERoutedModelPolicy` hooks.
  - `RankPlanGraphConfigProjector` — projects rank/TP/PP plans onto `GraphConfig`.
  - `ModelSchemaServices` — reusable base schema/buffer/sharding builders.
  - `StageValueBindings` (`ArenaBinding`, `FloatBinding`, `IntBinding`,
    `ImmutableWeightBinding`, `StageRows`), `PreparedStorageSeal`
    (`PreparedStorage`), and `LayerGraphIdentity`.
- **Hard architectural prohibitions:**
  - **No cross-model inheritance:** Do not inherit from `QwenGraphBase`,
    `Qwen35MoEGraph`, `Qwen2SchemaFactory`, `Qwen35MoESchemaFactory`,
    `QwenStandardGraphConfigBuilder`, or any other model's concrete classes.
  - **No cross-model pollution:** Never add `#include` directives or
    architecture branches for the new model inside `src/v2/models/qwen*/` (or
    any other model family's directory).
  - **No concrete orchestrator casts:** Never `dynamic_cast` to a concrete model
    graph inside `DeviceGraphOrchestrator*` or shared execution code; expose
    typed virtual contracts on `IGraphBuilder` / `ISchemaFactory` instead.
  - **No dead placeholder buffers:** Declare only the arena buffers the model
    actually binds — never shrink unused inherited buffers to `1×1` or `1`-col
    dummies.
  - **Complete capture-variant authentication:** Every model-specific
    `IComputeStage` (both primitive and fused) must override
    `graphCaptureVariantSignature()` to hash all GGUF-derived policy scalars
    (epsilons, Sinkhorn/iteration counts, RoPE/YaRN/QAT parameters, routing
    scales) and exact bound operand/weight roots without extending
    `PrefillGraphCacheKey` or the shared executor.

### Persistent Megakernel & Codebook Requirements
- **Persistent cooperative per-layer megakernels for BOTH prefill and decode:**
  - **Decode:** Pre-attention megakernel + post-attention / FFN / MoE
    megakernel around attention/collective boundaries, including grouped MTP
    verification with serial-row byte equivalence where MTP is supported.
  - **Prefill:** Chunked live-row persistent per-layer megakernels (fusing
    self-contained recurrent/linear layers through output projection, and
    pre-attention / post-attention FFN/MoE around attention stages), using
    tensor cores / matrix instructions on supported GPUs and physical-core /
    NUMA / SIMD locality on CPU.
- **Complete codebook coverage:** Support **all** Llaminar NativeQuantised
  codebooks plus applicable floating weight encodings — never hardcode only
  one quant's weight mix. Compile-time specializations may accelerate hot
  codebook pairs, backed by a complete general entry point (never an
  automatic fallback to unfused stages).
- **Capture-safe, live-work, zero-spill, TU-clean:**
  - Complete captured-graph execution on exact non-null streams, pre-bound
    persistent arena workspace, device-read live row counts, live-work grid
    sizing, fixed-order deterministic reductions, zero non-terminal GPU D2H.
  - `0 B` memory register spills on every shipping GPU target
    (`cmake/GpuSpillGuard.cmake`).
  - Every compiled translation unit under `src/v2/` stays strictly below the
    7,000-line ceiling (aim for `<= 6,000` lines along cohesive boundaries).
  - Static architecture policies green (`V2_Unit_Static_NoDefaultStreamInGPUCode`,
    banned sync/alloc/coherence scans).

## 3. Unsloth Quant Sweep & Roofline Tuning (Prefill + Decode, 2K → 64K)

Fetch all published Unsloth GGUF quants for the model and verify admission on
every blessed topology (`4×MI50`, `2×CUDA`, `2×CUDA+2×CPU`, `4×ROCm+2×CPU`):

- **Admission proof:** Confirm exact admission (or clean, diagnostic
  `PhysicalMemoryAuthority` rejection when genuinely oversized) for every
  Unsloth quant × blessed topology.
- **Hardware roofline tuning (Release binary, quiet host):**
  - Tune **BOTH prefill and decode** to the hardware roofline target (default
    **>= 85%** of theoretical hardware bandwidth/compute roofline) on every
    admitted blessed topology and quant. Follow `.agents/rocm-tuning/SKILL.md`,
    `.agents/cuda-tuning/SKILL.md`, `.agents/cpu-tuning/SKILL.md`, and
    `.agents/nativequantised-gemm-tuning/SKILL.md`.
  - **64K linear context scaling:** Measure and certify the full scaling ladder
    (`2K → 8K → 16K → 32K → 62K/64K` with `--no-prefix-cache`) for **both**
    prefill (`tok/s` retention) and decode (`ms/tok` latency) on every
    admitted blessed topology. Investigate and eliminate any non-linear
    long-context slowdown before signoff.
  - **Dynamic MTP (where supported by the model):** Benchmark and certify
    both `--no-mtp` and Dynamic MTP on **prose** and **code** prompts (clearly
    labeled), verifying `0/N` serial-vs-grouped verifier equivalence.
  - **Reset/replay & PerfStats proof:** Confirm `PerfStats` counters show full
    graph capture, zero non-terminal GPU D2H, live-extent communication, and
    byte-identical reset replay.

### Roofline Modeling & Certification Discipline (Anti-Drift Rules)

A roofline claim is **invalid** unless every rule below is satisfied:

1. **Strict hardware denominator law — NEVER bake software overhead into the roof:**
   - The primary gating denominator MUST be the **strict hardware silicon floor**
     derived from empirical STREAM/HBM/GDDR bandwidth, matrix/VNNI compute, and
     minimum physical interconnect wire time under the optimal sharding topology
     (e.g., balanced `TensorSharded` `TP`, never adding current software
     dispatch, `EP` load-imbalance, ExpertOverlay, or barrier overhead into the
     denominator!).
   - A secondary "current-architecture / measured-topology roof" may be shown
     only as a subordinate diagnostic column — **never** as the primary `%`
     column, **never** as the `85%` signoff gate, and **never** without the
     strict hardware `%` right beside it.
   - On heterogeneous topologies (`4×ROCm + 2×CPU`, `2×CUDA + 2×CPU`), anchor
     the strict silicon roof to the **actual runtime-admitted GPU/CPU expert
     split (`avg_tier0_cap`)** at each evaluated context length (e.g., `32K` vs.
     `64K` when KV capacity changes GPU expert count), the **actual measured
     GPU hit-rate**, and the **current** pure-GPU baseline on the same branch
     (never a stale pre-tuning commit anchor!).
   - Whenever VRAM reclamation, residency-maintenance changes, or BOM fixes
     increase GPU-resident capacity, **re-anchor the roofline immediately** to
     the new admitted split. Grading an improved residency split against an
     older, lower-GPU-fraction target is forbidden.
   - Audit `PhysicalMemoryAuthority` BOM entries against real allocations so
     oversized scratch/collective reservations do not artificially shrink GPU
     residency.
2. **Strict regime matching & universal per-cell pass gate — zero cherry-picking:**
   Independently compute and clear **>= 85% of the strict regime-matched
   hardware roof** for **every** admitted `(topology × quant × regime)` cell —
   one passing cell (e.g., `Q8_0` `dyn_prose`) **never** excuses a failing
   `off_prose`, `off_code`, `M=1`, or sibling quant cell:
   - **Prefill (`512t`/chunk, `off` and `dyn`):** Model actual GPU-resident vs.
     CPU-resident byte traffic/compute at the admitted split (for each distinct
     context tier whose admitted split differs). Every admitted quant must clear
     `>= 85%` of its strict hardware prefill roof on `off` (and `dyn` where MTP
     is enabled).
   - **Decode `M=1` Cold (`--no-mtp`, no routing prior):** Model the uniform
     cold GPU hit-rate (`avg_tier0_cap / n_experts`) plus GPU non-MoE work
     (attention/GDN, shared experts, LM head, collectives). Every admitted quant
     must clear `>= 85%` of its strict hardware decode roof.
   - **Decode `M=1` Hot-Prior (`--no-mtp`, with routing prior):** Model the
     **actual measured GPU hit-rate** of the run (accounting for the true
     fraction of layers with `0` CPU experts). **Never** evaluate a Hot-Prior
     run against a Cold roofline target, and **never** use Hot-Prior to mask a
     Cold decode miss.
   - **Dynamic MTP (`prose` and `code`):** Model the grouped verifier (`M=2..16`
     multi-row traffic + draft head + observed accept rate). Require
     `DC_dyn >= DC_M1` (zero regression below `--no-mtp`, with healthy net
     speedup) on **both** `code` and `prose` prompts alongside `0/N`
     serial-vs-grouped equivalence; flat or regressed Dynamic MTP throughput on
     either `prose` or `code` is a **FAIL** even when `M=1` passes.
   - **Explicit `Gate Verdict` (`PASS` / `FAIL`) & zero self-granted exceptions:**
     Every dashboard table MUST include an explicit per-row `Gate` (`PASS`/`FAIL`)
     column graded against the strict hardware roof. A topology is **FAIL** if
     ANY mandatory cell fails `< 85%`, `DC_dyn < DC_M1`, or `64K` retention
     `< 80%`. Agents may **never** self-grant an exception; only the user may
     approve a documented, profiler-proven physical exception (`ncu`/`rocprof`/`perf`).
3. **No cross-lane ownership punts:**
   - Never declare a topology lane "done" while listing a `< 85%` root cause in
     "Remaining Follow-Ups" as *"owned by another lane"* or *"outside this pass"*
     (e.g., `EP=2` overlay overhead vs. `TensorSharded` admission, or unfused
     `M >= 2` verifier). If the bottleneck crosses directories/lanes, escalate
     immediately and keep the topology **OPEN** until the root cause is fixed
     and re-measured past `>= 85%`.
4. **Keep canonical roofline timings free of instrumentation overhead:**
   - Run all canonical roofline benchmarks on a `Release` binary on a quiet host
     with **`unset LLAMINAR_PERF_STATS_JSON`**. `PerfStats` adds substantial
     per-chunk prefill and per-token decode overhead and must only be enabled in
     a **separate** diagnostic/proof run.
5. **Cover every admitted quant, commit the dashboard, & pass the mechanical gate:**
   - Certify admission and roofline across **all** admitted quants belonging to
     each blessed topology (including single-GPU and `2×CPU` topologies when in
     scope).
   - Commit a concise tuning dashboard (`<= 15,000` UTF-8 bytes) under
     `docs/v2/projects/YYYY-MM/` in the same PR documenting the exact admitted
     split (`avg_tier0_cap`), measured hit-rate, strict hardware roof formula,
     per-cell `PASS`/`FAIL` verdicts across Prefill (`off` & `dyn`), Decode
     `M=1` (Cold & Hot-Prior), Dynamic MTP (`prose` + `code`), and `2K → 64K`
     scaling.
   - **Mandatory mechanical signoff check:** Before marking any topology lane
     DONE or declaring a PR merge-ready, run
     `python3 scripts/ci/verify_roofline_scorecard.py <scorecard.json>` (or
     `--markdown <dashboard.md>` with a fenced `json roofline-scorecard` block).
     The gate MUST exit `0` across every admitted topology and quant.

## 4. PyTorch / HuggingFace Golden Accuracy Reference (KLD Panel)

Certify numerical parity against an independent exact-GGUF CPU/FP32 PyTorch/HF
reference using Llaminar's multi-prompt frozen-history final-logit KLD panel
(see `.agents/llaminar-testing/SKILL.md` and
`.agents/llaminar-testing/references/accuracy-panels.md`):

- **Wire the model into the canonical panel framework:**
  - `scripts/ci/release_accuracy_panels.py`
  - `scripts/ci/release_accuracy_prompts.json`
  - `scripts/ci/full_vocabulary_metrics.py`
  - `tests/v2/integration/parity/AccuracyPanelHistory.h` (and model-specific
    PyTorch/HF exact-GGUF reference loader under `tests/v2/integration/parity/`)
- **Full-vocabulary FP64 scoring:** Score complete FP32 vocabulary logits in
  FP64 at temperature 1.0 with separate **prefill** and **decode** mean KL,
  top-1 agreement, top-5 overlap, tail/single-row guards, and byte-identical
  reset replay.
- **Per-topology & per-quant certification:** Run and pass the KLD panel across
  every admitted blessed topology (`4×MI50`, `2×CUDA`, `2×CUDA+2×CPU`,
  `4×ROCm+2×CPU`) and admitted quant. Never accept short token-ID smoke checks
  as a substitute for KLD certification.

## 5. Unit, Integration & Replay Regressions

- Add focused device-free Unit tests (schema, config/admission, graph wiring,
  static policies) and GPU/CPU **replay** tests covering every new megakernel
  (preserving policy, geometry, precision, ordering, reset, partial work, and
  repeated replay).
- Register all production replay regressions explicitly in
  `ProductionTestPreflight` and verify every discovered defect has a dedicated
  regression test.

## 6. Final Signoff: 10-Stage OpenCode Stress Certification

Before declaring a new model complete or release-ready, run the full **10-stage
OpenCode tool-use stress test** against a Release `llaminar2 serve` instance on
**every admitted blessed topology** (testing the largest admitted quant on each
topology at full target context, e.g., `65536`):

```bash
python3 tests/v2/e2e/server/opencode_tool_stress.py \
  --base-url http://127.0.0.1:<port> \
  --model <model-name> \
  --opencode /usr/local/bin/opencode \
  --context-length 65536 \
  --max-tokens 32768 \
  --webapp-phases 10 \
  --gate stress \
  --measure-prefix-reuse \
  --output <artifact-dir>
```

Require `10/10` webapp phases passing cleanly with zero server crashes, hangs,
graph/coherence errors, or corrupted tool calls.

## 7. Release CI/CD Integration (`KLD` + `Benchmarks` + `10-Phase OpenCode`)

Every newly onboarded model must be wired into Llaminar's automated release
certification pipeline before signoff so every vetted RC release continuously
proves the model across its admitted blessed topologies:

- **Wire the blessed topologies into release certification:**
  - `scripts/ci/rc_release_contract.py` — register the model's blessed release
    lanes (quant, topology, NUMA/device placement, KLD bounds, and schema
    validation).
  - `scripts/ci/run_rc_qfn_certification.py` (or the shared release
    certification runner invoked by `.github/workflows/release-certification.yml`)
    — execute all three mandatory gates per blessed topology against the
    already-published GHCR runtime image:
    1. **PyTorch/HF full-vocabulary FP64 KLD panel** (`release_accuracy_panels.py`),
    2. **Production benchmarks** (`MTP Off` + `Dynamic MTP` prose & code, where
       MTP is supported), and
    3. **10-phase OpenCode tool-use stress** (`opencode_tool_stress.py`).
  - `.github/workflows/release-certification.yml`,
    `scripts/ci/promote_rc_release.py`, and
    `scripts/ci/publish_release_readme.py` — retain compact JSON/CSV/SVG
    certificates, validate every blessed lane before promoting GHCR release
    tags, and publish the certified results to the release notes, docs, and
    `README.md` release table.
- **Unit-test the release contract:** Add or extend device-free Python tests
  under `tests/v2/unit/scripts/` proving lane discovery, certificate schema
  verification, failure rejection, and README/report rendering for the new
  model's blessed lanes.

## 8. `README.md` Model Support & Documentation Sync

Keep `README.md` synchronized with every newly supported model in the same PR
(never leave a merged model undocumented):

- Add the new model family to `README.md` under `## Supported Models` with its
  architecture summary, persistent megakernel coverage (ROCm/CUDA/CPU),
  certified NativeQuantised quant spectrum, speculative decode (MTP) / KV /
  engram capabilities, and certified blessed topologies.
- Add or update matching usage examples under `## Tested Auto Recipes` (and
  link the committed roofline dashboard under `docs/v2/projects/YYYY-MM/` where
  helpful) without hand-editing the machine-managed
  `<!-- latest-release:begin -->` … `<!-- latest-release:end -->` block.

## 9. Signoff Matrix Summary (Include in PR Description)

Every new-model or topology-tuning PR must include a complete certification
matrix covering all applicable blessed topologies, linked to a committed tuning
dashboard under `docs/v2/projects/YYYY-MM/` (`<= 15,000` UTF-8 bytes), plus
explicit confirmation of `README.md` and release CI/CD integration:

| Blessed Topology | Admitted Quants & Split (`avg_tier0_cap` / Rejected + Reason) | Prefill `off`/`dyn` (`% Strict HW Roof`) | Decode `M=1` Cold & Hot-Prior (`% Strict HW Roof`) | Dynamic MTP (`code` / `prose`, `>= M=1` + `0/N` Parity) | `2K → 64K` Scaling (`>= 80%`) | PyTorch/HF KLD Panel | 10-Stage OpenCode Stress | Mechanical Gate (`verify_roofline_scorecard.py`) | Release CI/CD Lane |
|---|---|---|---|---|---|---|---|---|---|
| `4×MI50` | … | … | … | … | … | PASS (prefill/decode KL, top-1, top-5) | PASS (10/10) | PASS | Wired / PASS |
| `2×CUDA` | … | … | … | … | … | PASS | PASS (10/10) | PASS | Wired / PASS |
| `2×CUDA + 2×CPU` | … | … | … | … | … | PASS | PASS (10/10) | PASS | Wired / PASS |
| `4×ROCm + 2×CPU` | … | … | … | … | … | PASS | PASS (10/10) | PASS | Wired / PASS |

- **Mechanical roofline gate:** `python3 scripts/ci/verify_roofline_scorecard.py ...` exited `0` (`YES` / zero unapproved `< 85%` cells, zero `dyn < M=1` regressions, zero punted blockers).
- **`README.md` updated:** `Supported Models` (and recipes where applicable) updated in this PR (`YES` / link).
- **Release CI/CD wired:** `rc_release_contract.py` / `release-certification.yml` + script unit tests cover KLD, benchmarks, and 10-phase OpenCode for blessed topologies (`YES` / test command).

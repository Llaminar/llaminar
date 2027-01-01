# Llaminar V2 Project Guidelines & Architecture Router

This document defines **Llaminar V2's** non-negotiable engineering principles, core architecture direction, and routing table to task-specific skills. Operational procedures (building, configuring/running, testing, profiling, and benchmarking) live in the dedicated skills under `.agents/` rather than in this file.

## Skill Router

Load the relevant skill before executing operational, build, testing, or tuning work. Framework discovery paths (`.codex/`, `.claude/`, `.github/instructions/`) symlink directly to `.agents/` as single source of truth; never copy skill bodies.

| When your task involves… | Read this skill |
|---|---|
| Adding or certifying a new model architecture (ROCm/CUDA/CPU prefill & decode megakernels, blessed topologies `4×MI50`/`2×CUDA`/`2×CUDA+2×CPU`/`4×ROCm+2×CPU`, Unsloth quant & 2K→64K roofline tuning, PyTorch/HF KLD panel, 10-stage OpenCode signoff) | `.agents/new-model-onboarding/SKILL.md` |
| Configuring/compiling (`Debug`/`Release`/`Integration`/CPU/ARM64), Ninja, GPU spill guard, ROCm/CUDA SDKs, RCCL/NCCL/HIP graph runtime closures, or `corpora/` submodule | `.agents/llaminar-build/SKILL.md` |
| Running `llaminar2` (`plan`, `serve`, `oneshot`, `benchmark`), auto vs explicit TP/PP/ExpertOverlay placement, dynamic MoE residency, MPI clusters, MTP/KV defaults, HTTP `/stats`, or Release benchmarks | `.agents/llaminar-run-and-configure/SKILL.md` |
| Benchmarking or validating continuous-batched serving (vLLM-equivalent TTFT/ITL/TPOT/E2EL/goodput scaling & vLLM comparison, `>=384`-token exact token-ID MTP/no-MTP parity, late mid-batch admission, early client dropout, multi-seat tool-calling & prefix-cache efficiency including merged tool steps, and live multi-session OpenCode coding-agent stress) across any model or backend | `.agents/batched-serving-validation/SKILL.md` |
| Unit/host PR checks, `ProductionTestPreflight`, release certification gates, PyTorch/HF frozen-history KLD accuracy panels, OpenCode stress, branch/PR/release workflow, `ctest`, or parity/`StageDumper` diagnostics | `.agents/llaminar-testing/SKILL.md` |
| CPU profiling (`perf`), AVX2/AVX-512 dispatch, physical-core/NUMA/OpenMP scaling | `.agents/cpu-tuning/SKILL.md` |
| CUDA profiling (`ncu`/`nsys`), CUDA kernel harnesses, parity-preserving CUDA tuning | `.agents/cuda-tuning/SKILL.md` |
| ROCm/HIP profiling (`rocprof`/ISA), register/LDS analysis, ROCm kernel tuning | `.agents/rocm-tuning/SKILL.md` |
| Speculative decode (MTP), prefix-cache interaction, verifier byte-equivalence, depth-controller tuning | `.agents/mtp-tuning/SKILL.md` |
| NativeQuantised GEMV/GEMM exact-overlay tuning, evidence collection, dispatch qualification | `.agents/nativequantised-gemm-tuning/SKILL.md` |
| Matched Release comparisons against `llama.cpp` with bucket-aligned prompts and phase attribution | `.agents/llama-cpp-comparison/SKILL.md` |

## Non-Negotiable Engineering Maxims

These rules govern the architecture Llaminar is converging on and supersede stale examples or compatibility patterns anywhere in the repository. **Fallbacks are forbidden.** Every supported, user-selectable mode is a first-class implementation with its own correctness and economy gates; no mode may be entered automatically to hide a missing, broken, or uneconomical implementation.

Missing GPU tuning records are not missing hardware support: NativeQuantised dispatch prefers exact records for the actual architecture, then the nearest compatible measured architecture within that backend, while actual device identity, compiled kernel support, and launch limits remain authoritative and the general dispatcher covers all supported shapes.

### Architecture and Ownership

1. **Implement the target state directly.** Never add serial replay, host mirrors, eager execution, recapture, oversized timeouts, or capability advertisements to postpone a required production implementation. Finish the implementation or fail hard with a precise diagnostic.
2. **Give every live value and physical byte one authority.** GPU execution state is device-owned; CPU execution state is host-owned. Never maintain informal host shadows or repair coherence by downloading and re-uploading values. `PhysicalMemoryAuthority` is the sole canonical admission, reservation, materialization, and release ledger for every CPU and GPU allocation; estimators may only contribute typed BOM inputs.
3. **Make invalid states unrepresentable.** Encode lifecycle, ownership, ordering, and policy in typed interfaces, scoped enums, builders, and RAII scopes rather than comments or caller discipline.
4. **Keep model graphs declarative.** Model files declare typed placement, sharding, replication, collective, and execution policies; reusable graph builders perform the wiring.
5. **Keep graphs per-device and symmetric.** Compute stages are participant-local; cross-device movement is an explicit graph collective. Never create nested multi-device subgraphs or hide rank coordination inside a compute stage. An MPI rank may execute on GPUs only on its own observed NUMA node (including calibration and storage-only roles); ranks without local GPUs participate via CPU, and remote GPU ownership fails admission.
6. **Use one public transfer/coherence authority.** Production callers use `TransferEngine`, arena contracts, and event-aware publication APIs. Direct `transitionTo()`, ad hoc `ensureOnDevice()`, and manual dirty-state mutation are test-only outside documented infrastructure boundaries.
7. **Retire replaced machinery completely.** Remove obsolete launchers, entrypoints, generic suites, CLI names, capability checks, and dead code once the replacement is installed; never keep a second path "just in case."

### Persistent Megakernel Architecture (Prefill and Decode)

**Persistent cooperative per-layer megakernels are Llaminar's sole production GPU kernel architecture for both prefill and decode.** All new kernel development must use this architecture rather than introducing fragmented per-op kernel chains. Legacy non-megakernel model registrations (`qwen2`, `qwen3`, `qwen35`, `qwen35moe`), dead legacy orchestrators, and fragmented GPU compute-node exemptions (`LegacyFragmentedModelCeiling1024`) are retired; every GPU model graph unconditionally enforces the Layer-2 persistent megakernel per-layer compute-node budget.

Each layer collapses participant-local compute between mandatory graph boundaries (cross-device collectives, standalone attention/KV-cache stages, or declared heterogeneous boundaries) into resident cooperative launches sharing an arena-owned overlaid scratch bank to eliminate inter-op launch overhead and intermediate global-memory round-trips:

- **Decode** splits each layer across two persistent megakernels around the attention/collective boundary: a **pre-attention megakernel** (norms, residual/HC projections, Q/K/V/gate projections, and self-contained linear/recurrent state updates) and a **post-attention / FFN / MoE megakernel** (residual write/norm/HC read, router + top-k + active-expert dispatch, shared and routed Gate/Up/SwiGLU/Down, and deterministic route fold + gated combine), including grouped MTP verification with serial-row byte equivalence.
- **Prefill** applies the same persistent per-layer megakernel structure across chunked live rows: self-contained recurrent/linear layers (e.g., GDN) fuse pre-attention through output projection into one resident cooperative megakernel; attention layers fuse pre-attention and post-attention/FFN/MoE cleanly around the attention stage while preserving linear long-context prefill scaling (up to 64K+) and sparse-attention indexer/selection economies.

Every prefill and decode megakernel must satisfy:

- **Complete codebook coverage.** Support **all** supported NativeQuantised codebooks (plus applicable floating weight encodings), never only one model's weight mix. Compile-time specializations accelerate hot codebook pairs, backed by a complete general entry point—never an automatic fallback to unfused stages.
- **Single-OpenMP-team CPU execution.** A CPU megakernel operates within the scope of **a single OpenMP team** (`OMP_WORKSHARE_REGION`) per contiguous compute wave for **both prefill and decode**, eliminating inter-op fork/join overhead and keeping worker-scoped hardware state (e.g., `AMXWorkerRegionGuard` tile configs) and hot scratch resident across stages. Every compute-only CPU megakernel executes with **at most one OpenMP team fork** (zero nested forks; inner GEMM, quantization, and elementwise helpers participate directly in the active team via worksharing). When an SSD-backed MoE megakernel blocks on NVMe I/O (`wait()` / `waitNextBatch()`), it yields the OpenMP team across the blocking wait so compute workers never spin or starve `io_uring` and repack threads, then runs one retained team per arriving compute wave. Enforce the `<= 1` team-fork budget across both decode and prefill in CPU megakernel replay tests via `OpenMPTeamForkEvidence`.
- **Zero spills and TU hygiene.** Compile with zero memory register spills on every shipping GPU target (`cmake/GpuSpillGuard.cmake`) and stay under the 7,000-line translation-unit ceiling (sharding cleanly along cohesive boundaries).
- **Capture-safe, live-work, deterministic, backend-symmetric.** Execute inside complete captured graphs on exact non-null streams with pre-bound persistent workspace, device-read live row counts, live-work sizing, fixed-order deterministic reductions, PyTorch/HF KLD parity certification, `ProductionTestPreflight` replay regressions, and symmetry across CUDA, ROCm, and CPU (using tensor cores / matrix instructions for GPU prefill where supported and physical-core/NUMA/SIMD locality on CPU).

### Topology Flexibility, Communication Volume & GPU Launch Work

- **Topology Flexibility**: Derive inference structure from the admitted topology, never from local development hardware counts. Support arbitrary valid positive GPU, CPU socket, MPI rank, and pipeline-stage counts (singleton, odd/non-power-of-two, unequal stage widths, composed CPU/GPU TP/EP/PP) without count whitelists or fixed participant arrays. Express real hardware/geometry/transport constraints in the typed admission contract; never invent ranks, remote device aliases, or ownership bypasses.
- **Communication Volume**: Communicate only the necessary live data plus required protocol metadata on every collective and point-to-point path. Allocation capacity is never the communication extent; sending unused capacity, inactive rows, unowned expert slots, or zero-padded buffers is **forbidden** (including inside captured graphs—use device-owned live counts and compact payloads without host readbacks, blocking syncs, or recapture). Prove actual extents in tests across partial buckets, empty participants, skewed ownership, and large-to-small replays.
- **GPU Launch Work**: Size every CUDA/ROCm grid (including captured grids) to actual live rows, tiles, experts, or work items—never allocation capacity. Capturing oversized grids and discarding excess blocks via bounds checks or early returns is **forbidden**. Skip compute launches when live work is empty (launch only bounded protocol control work) and prove submitted launch dimensions and work coverage in tests.

### GPU Execution and Memory

8. **GPU inference is device-resident end to end.** After admission, planning, sampling, MTP verification, state publication, and loop decisions remain on device. The ordinary host boundary is one small terminal result (plus an immutable scheduler ticket selecting a retained captured branch on backends without conditional graph nodes, and explicit RAM/SSD KV-cache tiers or initial/final I/O).
9. **Homogeneous GPU execution uses a complete captured generation policy.** Ordinary inference and conditional-capable MTP use one complete captured parent; HIP MTP uses retained complete transaction graphs selected by an authenticated device scheduler ticket. Segmented or eager homogeneous execution is a hard error; segmentation is allowed only at declared heterogeneous device/collective boundaries.
10. **Every GPU operation has an exact non-null stream.** Reject null/default streams everywhere; producers publish exact stream/event pairs and consumers wait on them.
11. **Use events for ordering, never blocking synchronization in the hot path.** Keep the producer/consumer DAG in one timeline or graph API; forbid per-stage, per-leaf, per-token, or per-transaction syncs.
12. **No hot-path allocation or transfer.** Forbid CUDA/HIP alloc/free, H2D/D2H, host callbacks, temporary workspaces, and buffer rebinding during captured execution; bind persistent arena/instance buffers before capture.
13. **Capture identity is complete.** Include every embedded pointer, device, workspace generation, geometry, policy scalar, and launch mode in graph-cache identity; stale or partial identity is fatal.
14. **Request reset resets data, not topology.** Reuse proven captured graphs across requests via explicit ordered lifecycle operations; never recapture to evade proving reset/replay equivalence.
15. **Share memory according to concurrency.** Non-concurrent graphs may overlay arena regions sized for the largest participant; concurrent graphs require exclusive ownership, validated by a capacity BOM.
16. **Deterministic reductions have a fixed arithmetic order.** Forbid atomics and partition-dependent reductions in batch-invariant paths unless byte determinism is proven.

### Correctness, Parity & Completeness

17. **Grouped decode means serial-row byte equivalence.** MTP verifier outputs must be bitwise/byte identical to serial decode; row replay is a diagnostic oracle only, never production.
18. **Prove the real optimized path.** Correctness gates must exercise production graph capture, collectives, stochastic sampling, dynamic depth, prefix cache, TurboQuant, and optimized kernels.
    - **Golden Accuracy Reference — PyTorch/HF Frozen-History KLD Panel**: Certify numerical parity across every backend and topology against the independent exact-GGUF CPU/FP32 PyTorch/HF reference via the multi-prompt frozen-history final-logit KLD panel (`scripts/ci/release_accuracy_panels.py`, `scripts/ci/release_accuracy_prompts.json`, `scripts/ci/full_vocabulary_metrics.py`, `tests/v2/integration/parity/AccuracyPanelHistory.h`), scoring complete FP32 vocabulary logits in FP64 with separate prefill/decode mean KL, top-1 agreement, top-5 overlap, and byte-identical reset replay. Short token-ID smoke checks do not certify parity, and the legacy single-prompt `kld-canary` is retired. See `.agents/llaminar-testing/SKILL.md`.
19. **Coverage is total, not anecdotal.** Sweep every supported format/codebook, backend, grouped op, dense/MoE model, MTP/non-MTP lane, M/N/K geometry, CPU ISA, and positive thread count.
20. **Backend symmetry is the default.** CPU, CUDA, and ROCm receive equivalent features, tests, diagnostics, and economical kernels unless hardware dictates an explicit difference.
21. **Correctness and economy are simultaneous invariants.** Establish exact arithmetic, then retain exactness while making the implementation genuinely economical.
22. **Every discovered defect gets a focused regression.** Reproduce flaky issues in a loop, reduce to a focused test, fold into sweeps, and register explicitly in `ProductionTestPreflight`.
    - **Replay tests are standard for controllers and GPU kernels**: Replay recorded inputs and initial state through production code (preserving policy, geometry, precision, ordering, reset, partial work, repeated replay) and register in `ProductionTestPreflight`. Name tests precisely: **replay** (recorded inputs/state vs expected outcome), **lifecycle** (construction/ownership/retirement), **contract**/**geometry** (allocation/layout).

### Performance, Observability, Failure & Hygiene

23. **Measure production binaries and workloads.** Canonical E2E and benchmarks use `Release`; `Integration` is `-O3` with symbols and snapshots. Compare end-to-end against external baselines, not isolated kernels alone.
24. **Profile every new CUDA/HIP kernel.** Report occupancy, registers/VGPRs, spills (`0B` default), throughput, memory efficiency, and launch geometry via `ncu`/`nsys` or `rocprof`/ISA.
    - **Use tensor cores for GPU prefill** (or equivalent matrix instructions) on GPUs that support them; exceptions require matched measurement evidence retained with the dispatch policy.
25. **Profile CPU kernels with equal rigor.** Use `perf`, IPC/cache, AVX2/AVX-512 dispatch, NUMA awareness, and physical-core scaling (hyperthreads are not the default worker budget).
26. **PerfStats is the production truth.** Assert counters proving full graph capture, MTP depth, routing mode, prefix-cache tier, collectives, transfers, and zero non-terminal GPU D2H.
27. **Keep profiling evidence isolated.** Profile one exact kernel/ISA/shape/M candidate per launch; never contaminate canonical timings with profiler overhead.
28. **Optimize the feedback loop too.** Parallelize tooling/certification across physical cores or accelerators with persistent buffers and resumable corpora.
29. **Fail fast and fatally.** Missing events, stale generations, null streams, unsupported topology, failed publication, segmented homogeneous replay, or incomplete state are fatal (standard collective timeout: 30s).
30. **Unit tests stay fast and device-free.** GPU work belongs in explicit CUDA/ROCm integration suites.
31. **Test state machines adversarially.** Stress interleavings and lifecycle boundaries to destruction across transfer, KV/prefix cache, graph reset, MTP, eviction, and multi-stream publication.
32. **Use source sanitizers as architecture tests.** Enforce bans on default streams, blocking syncs, direct coherence transitions, dynamic GPU allocs, host callbacks, and production row replay with narrow, named allowlists only.
33. **Logs are proportional to rarity.** `ERROR` (fatal), `WARN` (actionable), `INFO` (lifecycle summaries), `DEBUG` (diagnostics), `TRACE` (per-token/buffer traffic); never sync or transfer for logging.
34. **Build and test with full concurrency & TU hygiene.** Use Ninja, ccache, and unrestricted `--parallel`. **Keep every compiled translation unit under `src/v2/` below 7,000 lines** (aim for `<= 6,000` along cohesive boundaries; enforced as a source-policy unit test with no permanent allowlist).
35. **Prefer typed, explicit C++ interfaces.** Use scoped enums, designated initializers, concepts, structured parsers, and fluent builders; avoid boolean soups and stringly typed wiring.
36. **Document ownership and why.** Substantive Doxygen file/method headers and inline comments explaining lifecycle, arithmetic order, event edges, invariants, and performance reasoning.
37. **Keep workflow docs timeless.** Skills hold stable procedures; dashboards/plans under `docs/v2/projects/YYYY-MM/` hold dated measurements and next steps. Tuning dashboards stay within 15,000 UTF-8 bytes (replace superseded entries); full plans/proofs have no dashboard byte limit.
38. **Keep names and docs synchronized.** Update code, tests, help, `README.md`, `AGENTS.md`, skills, and source sanitizers together when modes or CLI options change.
39. **Keep changes scoped and the tree clean.** Preserve unrelated user edits, remove generated debris, never commit local results, and publish large corpora via Git LFS in `Llaminar/corpora`.
40. **Store all default local saved files under `~/.llaminar/`.** Unless a user passes an explicit CLI flag or path override, every local cache, profile, trace, dump, or log written by Llaminar resolves through `llaminar2::paths` (`src/v2/utils/LlaminarPaths.h`) into a structured subdirectory beneath `~/.llaminar/` (overridable as a root via `$LLAMINAR_HOME`): `kvcache/`, `cache/scattered/`, `profiles/`, `traces/`, `dumps/{tensors,stages,verification,effective_kv}/`, and `logs/`. Create parent directories automatically on write (`paths::ensureDirectoryExists` / `paths::ensureParentDirectoryExists`); never hardcode `/tmp/` or `~/.cache/` defaults for saved files in `src/v2/` (enforced by `v2_unit_llaminar_paths` and `check_llaminar_paths_policy.py`).

## Architecture Orientation

The active engine lives in `src/v2/`:

```text
OrchestrationRunner
  -> GlobalOrchestrator       cross-rank named-domain PP / global TP
  -> RankOrchestrator         rank-local TP or local PP
  -> DeviceGraphOrchestrator  one participant/device
  -> ForwardExecutionEngine
  -> ComputeGraph + DeviceGraphExecutor
  -> compute stages -> persistent per-layer megakernels (prefill & decode)
     and explicit attention/collective stages -> CPU/CUDA/ROCm kernels
```

Graphs are participant-local; model wiring registers via `GraphBuilderRegistry` and `SchemaFactoryRegistry`. `BufferArena` owns activation/workspace storage, `PreparedWeightStore` owns prepared weights, `PhysicalMemoryAuthority` owns all memory admission, and `TransferEngine` owns public transfers and coherence. For the full V2 architecture map, see `.github/instructions/llaminar-v2-architecture.instructions.md`.

## Sources of Truth

Prefer the narrowest code-owned source over duplicating tables in docs:

| Concern | Canonical source |
|---|---|
| Architecture and ownership | `.github/instructions/llaminar-v2-architecture.instructions.md` |
| Build types, options, and targets | `src/v2/CMakeLists.txt`, `.agents/llaminar-build/SKILL.md` |
| CLI flags, conflicts, and startup config | `src/v2/config/CliSpec.*`, `OrchestrationConfigParser.*`, `ConfigValidator.*`, `OrchestrationConfigDocument.*` |
| Auto planning and cost estimates | `src/v2/planning/AutomaticPlanningStartup.*`, `AutomaticOrchestrationCandidates.*`, `PlanningRequestCostModel.*` |
| Domain/tier grammar & MoE/MTP defaults | `src/v2/config/ExecutionDomainDefinition.*`, `ExpertTierDefinition.h`, `RoutedExpertPolicy.h`, `RuntimeConfig.h`, `DeviceMoERebalancePolicyShared.h`, `MTPDepthDefaults.h` |
| Runtime environment variables | `src/v2/utils/DebugEnv.h` |
| Test names, labels, and registration | `tests/v2/CMakeLists.txt`, `.agents/llaminar-testing/SKILL.md` |
| Golden accuracy reference (PyTorch/HF KLD panels) | `.agents/llaminar-testing/references/accuracy-panels.md`, `scripts/ci/release_accuracy_panels.py`, `scripts/ci/full_vocabulary_metrics.py` |
| Branch, PR, and release workflow | `.github/workflows/`, `docs/production-ci.md`, `.agents/llaminar-testing/references/branch-release-and-diagnostics.md` |
| Public docs and release reports | `docs/public/`, `mkdocs.public.yml`, `scripts/ci/build_public_docs.py` |

## Project-Specific Implementation Conventions

- Use `ASSERT*` (`src/v2/utils/Assertions.h`) for internal invariants and structured errors for recoverable user input.
- Use `VERIFY_TENSOR*` (`src/v2/tensors/TensorVerification.h`) instead of ad hoc hot-path NaN scans.
- Use `OMP_WORKSHARE_REGION` (`src/v2/utils/OpenMPUtils.h`) for CPU kernels and megakernels so helpers participate in a single outer OpenMP team without nested forks (enforced by `OpenMPTeamForkEvidence` and `check_cpu_openmp_fork_note_policy.py`).
- Use typed tensor APIs and `typed_data()`; register kernels via `KernelFactory`.
- Keep `V2_Unit_Static_NoDefaultStreamInGPUCode` and all static architecture policies green.
- Use `libfort` for aligned terminal tables following repository style; keep ordinary logs structured.
- Before handing off: preserve unrelated edits, remove local debris/dumps/captures, inspect scoped diff, verify all linked paths exist, and keep claims aligned with installed production paths.

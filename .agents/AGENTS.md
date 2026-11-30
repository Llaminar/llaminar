# Llaminar V2 Project Development Guidelines

This document provides practical guidelines for working with the **Llaminar V2** LLM inference engine, including build processes, testing, debugging, and kernel / MPI / attention development best practices.

## Non-Negotiable Engineering Maxims

These rules summarize the architecture that Llaminar is converging on. They
take precedence over stale examples or older compatibility patterns elsewhere
in the repository. **Fallbacks are forbidden.** Every supported,
user-selectable mode is a first-class implementation with its own correctness
and economy gates; no mode may be entered automatically to hide a missing,
broken, or uneconomical implementation.

Missing GPU tuning records are not missing hardware support. NativeQuantised
dispatch prefers the actual architecture's exact records, then the nearest
compatible measured architecture within that backend. Actual device identity,
compiled kernel support and launch/resource limits remain authoritative; the
selected tuning architecture never replaces them. If no compatible exact key
exists, the complete general dispatcher still covers supported shapes. Missing
tuning data alone must never prevent inference.

### Architecture and Ownership

1. **Implement the target state directly.** Do not add serial replay, host
   mirrors, eager execution, recapture, oversized timeouts, or capability
   advertisements to postpone a required production implementation. Finish the
   implementation or fail hard with a precise diagnostic.
2. **Give every live value and physical byte one authority.** GPU execution
   state is device-owned; CPU execution state is host-owned. Do not maintain an
   informal host shadow of device state or repair coherence by downloading and
   re-uploading values. `PhysicalMemoryAuthority` is the sole canonical
   admission, reservation, materialization, and release ledger for every CPU
   and GPU allocation in Llaminar. Estimators may only contribute typed BOM
   inputs to that authority; no subsystem may keep a parallel live ledger,
   independently subtract capacity, apply an anonymous reserve, or make an
   allocation decision from duplicated accounting arithmetic.
3. **Make invalid states unrepresentable.** Put lifecycle, ownership, ordering,
   and policy in typed interfaces, enums, builders, and RAII scopes. Do not rely
   on comments, caller discipline, raw state transitions, or source scans when
   an API can reject the invalid operation.
4. **Keep model graphs declarative.** Model graph files declare typed placement,
   sharding, replication, collective, and execution policies. Reusable graph
   builders and base machinery perform the wiring; model files must not become
   imperative orchestration scripts.
5. **Keep graphs per-device and symmetric.** Compute stages are
   participant-local and cross-device movement is an explicit graph collective.
   Never create nested multi-device subgraphs or hide rank coordination inside
   an ordinary compute stage. An MPI rank may execute on GPUs only on its own
   observed NUMA node, including calibration and storage-only roles. Full-host
   discovery is visibility, not execution ownership. A rank without local GPUs
   participates through its CPU; explicit remote GPU ownership fails admission.
6. **Use one public transfer/coherence authority.** Production callers use
   `TransferEngine`, arena contracts, and event-aware publication APIs. Direct
   `transitionTo()`, ad hoc `ensureOnDevice()`, and manual dirty-state mutation
   are test-only unless an explicitly documented infrastructure boundary owns
   them.
7. **Retire replaced machinery completely.** Remove obsolete launchers,
   entrypoints, generic suites, CLI names, capability checks, and dead code when
   the replacement is installed. Do not preserve a second path "just in case."

### Topology Flexibility

**Derive inference structure from the admitted topology, never from the
development machine's device counts.** Planning, allocation, loading, graph
construction, communication, scheduling and retirement must use the same typed
participant and ownership plan. Support valid positive GPU, CPU socket, MPI
rank and pipeline-stage counts, including singleton stages, unequal stage
widths and composed CPU/GPU TP/EP/PP domains. Do not introduce two-rank,
two-socket or two-stage assumptions, count whitelists such as `2/4/8`, fixed
participant arrays or masks that impose arbitrary limits, or special loading
and execution paths tied to one tested arrangement. Size persistent storage
from admitted membership before execution; this does not permit hot-path
allocation.

Actual hardware, model geometry, numerical contracts and transport/API limits
may constrain a configuration. Express each necessary constraint in the typed
admission contract, document its reason and test its boundary; an unimplemented
case or the number of devices available for testing is not such a constraint.
Kernel specializations may optimize particular geometries without restricting
the engine's supported topology. Preserve original MPI rank and NUMA ownership:
native GPU collectives operate within the actual rank-local homogeneous domain;
cross-rank and CPU-socket communication uses the existing MPI/shmemspin
machinery. Never invent ranks, remote device aliases or ownership bypasses to
make a configuration fit.

Regressions must exercise singleton, odd/non-power-of-two and larger participant
counts, unequal widths, more than two pipeline stages and CPU/GPU compositions
where valid. Device-free topology tests must cover counts beyond the local
hardware; native tests use real ownership and report unavailable configurations
as unqualified. A successful fixed-size fixture does not prove generality.

### Communication Volume

**Communicate only the necessary live data.** In every multi-rank or
multi-device path, collectives (`allgather`, `allreduce`, `alltoall`, broadcast,
reduce-scatter, etc.) and point-to-point transfers must communicate only the
data each actual consumer needs, plus required protocol metadata. Allocation
capacity is never the communication extent. Sending unused capacity, inactive
rows, unowned expert slots, or oversized zero-padded buffers for implementation
convenience is **forbidden** on every backend and transport, within or across
hosts. Legitimate zero-valued tensor elements are data; padding is not.

Graph capture is not an exception: retain admitted worst-case storage where
necessary, but use capture-safe live counts and compact payloads with explicit
ownership. Do not introduce host count readbacks, blocking synchronization, or
recapture to satisfy this rule. Empty participants exchange only the metadata
required for safe progress. Tests must prove actual communication extents for
partial buckets, empty participants, skewed ownership, and large-to-small
replays; correct output alone does not prove economical communication.

### GPU Launch Work

**Size GPU launches to the actual live work.** Every CUDA/ROCm grid, including
captured grids, must cover the live rows, tiles, experts or other work items
required by that invocation. Allocation capacity and maximum admitted shape
are never the launch extent. Capturing or replaying an oversized grid and
discarding excess blocks through bounds checks, sentinels or early returns is
**forbidden**. Skip compute launches when their live work is empty; launch only
the bounded control work genuinely required for protocol progress. Necessary
rounding of the final partial block to the kernel's execution granularity does
not justify additional wholly inactive blocks or empty kernel families.

Graph capture is not an exception: retained storage may cover the worst case,
but launch selection and geometry must follow device-owned live work. Do not
introduce host count readbacks, blocking synchronization or recapture to satisfy
this rule. Tests must verify actual submitted launch dimensions and work
coverage for partial buckets, empty participants, skewed expert loads and
large-to-small replays. Correct outputs or an early-exit guard alone do not
prove economical GPU execution.

### Persistent Megakernel Architecture (Prefill and Decode)

**Persistent cooperative per-layer megakernels are Llaminar's general kernel
architecture for both prefill and decode.** All new kernel development must use
this architecture rather than introducing new fragmented per-op kernel chains.
Legacy fragmented paths will be migrated to persistent megakernels as able and
retired completely once their replacement clears correctness and economy gates.

Each layer collapses participant-local compute between mandatory graph
boundaries (cross-device collectives, standalone attention/KV-cache stages, or
declared heterogeneous boundaries) into resident cooperative launches that share
an arena-owned overlaid scratch bank and eliminate inter-op launch overhead and
intermediate global-memory round-trips:

- **Decode** splits each layer across two persistent megakernels around the
  attention/collective boundary: a **pre-attention megakernel** (norms,
  residual/HC projections, Q/K/V/gate projections, and self-contained linear or
  recurrent attention/state updates) and a **post-attention / FFN / MoE
  megakernel** (residual write/norm/HC read, router + top-k + active-expert
  dispatch, shared and routed Gate/Up/SwiGLU/Down, and deterministic route fold
  + gated combine), including grouped MTP verification with serial-row byte
  equivalence.
- **Prefill** follows the same persistent per-layer megakernel structure across
  chunked live rows: self-contained recurrent/linear layers (e.g., GDN) fuse
  the entire pre-attention-through-output-projection region into one resident
  cooperative megakernel; attention layers fuse pre-attention and
  post-attention/FFN/MoE regions cleanly around the attention stage while
  preserving linear long-context prefill scaling (up to 64K+) and sparse
  attention indexer/selection economies.

Every prefill and decode megakernel must satisfy these invariants:

- **Complete codebook coverage.** Support **all** supported NativeQuantised
  codebooks (plus applicable floating-point weight encodings), never only the
  weight mix of one benchmark model. Compile-time specializations may accelerate
  hot codebook combinations, backed by a complete general entry point—never an
  automatic fallback to legacy unfused stages.
- **Zero spills and TU hygiene.** Pass `cmake/GpuSpillGuard.cmake` with zero
  memory spills on every shipping GPU target and respect the 7,000-line
  translation-unit ceiling (sharding cleanly along cohesive boundaries when
  needed).
- **Capture-safe, live-work, and deterministic.** Execute inside complete
  captured graphs on an exact non-null stream, bound persistent workspace before
  capture, read live row counts on device, size cooperative work to actual live
  work, use fixed-order deterministic reductions, and certify numerical parity
  via the PyTorch/HF frozen-history KLD panel plus explicit
  `ProductionTestPreflight` replay regressions (covering all codebooks, reset,
  partial live rows, and repeated replay).
- **Backend symmetry.** Apply the same fused per-layer design across CUDA, ROCm,
  and CPU (using tensor cores / matrix instructions for GPU prefill where
  supported and physical-core/NUMA/SIMD locality on CPU).

### GPU Execution and Memory

8. **GPU inference is device-resident end to end.** After request admission,
   planning, sampling, MTP verification, state publication, and loop decisions
   stay on device. The ordinary host boundary is one small terminal result. A
   GPU graph API without conditional nodes may additionally publish one fixed-
   size immutable scheduler ticket that names a retained captured transaction;
   it may not expose mutable model, sampler, verifier, KV, or response state.
   Explicit RAM/SSD KV-cache tiers and initial/final I/O are other intentional
   exceptions, not permission for host-owned execution state.
9. **Homogeneous GPU execution uses a complete captured generation policy.**
   Ordinary inference and a conditional-capable MTP backend use one complete
   captured parent. HIP MTP uses retained complete transaction graphs selected
   by an authenticated scheduler ticket because HIP graphs have no conditional
   nodes; the device controller remains the sole decision/state authority and
   the host only submits the named branch. Segmented or eager homogeneous
   execution is a hard error. Segmentation is permitted only at an explicitly
   declared heterogeneous device/collective boundary that cannot be represented
   by one native graph.
10. **Every GPU operation has an exact non-null stream.** Kernel launches,
    libraries, copies, memset, events, and publication APIs must reject null or
    default streams. The producer publishes its exact stream/event and the
    consumer waits on that event; never guess or substitute an unrelated stream.
11. **Use events for ordering, never blocking synchronization in the hot path.**
    No per-stage, per-leaf, per-token, or per-transaction stream/device syncs.
    Keep the producer/consumer DAG visible in one timeline or fluent graph API.
12. **No hot-path allocation or transfer.** CUDA/HIP allocation, free, H2D, D2H,
    host callbacks, temporary workspace construction, and buffer rebinding are
    forbidden during captured execution. Bind arena- or instance-owned
    persistent buffers before capture and reuse them.
13. **Capture identity is complete.** Every embedded pointer, device, workspace
    generation, geometry, policy scalar, and launch mode belongs in graph-cache
    identity. Stale or partial identity is a fatal error, never a reason to
    replay a vaguely compatible graph.
14. **Request reset resets data, not topology.** Reuse proven captured graphs
    across requests and publish new device state through explicit ordered
    lifecycle operations. Do not recapture to avoid proving reset/replay
    equivalence.
15. **Share memory according to concurrency.** Graphs that cannot execute
    concurrently may share arena regions sized for the largest participant;
    concurrently runnable graphs require exclusive ownership. Validate every
    arena plan with a buffer/weight capacity BOM.
16. **Deterministic reductions have a fixed arithmetic order.** Atomics and
    partition-dependent reductions are forbidden in batch-invariant paths
    unless byte determinism is concretely proven. Prefer fixed partitions and
    fixed reduction trees that retain performance without changing arithmetic.

### Correctness and Completeness

17. **Grouped decode means serial-row byte equivalence.** MTP verifier outputs
    must be bitwise/byte identical to serial decode, not merely close. Row replay
    may be a diagnostic oracle but must never execute in production.
18. **Prove the real optimized path.** Correctness tests must exercise production
    graph capture, collectives, stochastic sampling, dynamic depth, prefix
    cache, TurboQuant, and optimized kernels. Test-only deterministic modes or
    disabled optimizations do not certify production.

**The PyTorch/Hugging Face frozen-history KLD panel is the golden accuracy
reference.** Model numerical parity across every backend and topology is
certified against the independent exact-GGUF CPU/FP32 PyTorch/HF reference via
the multi-prompt, frozen-history final-logit KLD panel (`scripts/ci/release_accuracy_panels.py`,
`scripts/ci/release_accuracy_prompts.json`, `scripts/ci/full_vocabulary_metrics.py`,
and `tests/v2/integration/parity/AccuracyPanelHistory.h`), scoring complete FP32
vocabulary logits in FP64 with separate prefill and decode mean KL, top-1
agreement, top-5 overlap, and byte-identical reset replay. Short token-ID smoke
checks do not certify numerical parity, and the legacy single-prompt `kld-canary`
is retired. See `.agents/llaminar-testing/SKILL.md` (and
`.agents/llaminar-testing/references/accuracy-panels.md`) for how to run the
panel and replay divergent histories through every layer and stage.
19. **Coverage is total, not anecdotal.** Sweep every supported tensor
    format/codebook and backend, all grouped operations, dense and MoE models,
    MTP and non-MTP lanes, and representative geometries. Cover M from 1 through
    the supported range and dispatch totality beyond measured points; likewise
    cover N/K geometry, codebook, CPU ISA, and every positive thread count.
20. **Backend symmetry is the default.** CPU, CUDA, and ROCm receive equivalent
    features, tests, diagnostics, and economical kernels unless hardware makes
    a difference explicit. A working implementation on one backend exposes a
    gap on the others; close it rather than silently advertising less support.
21. **Correctness and economy are simultaneous invariants.** A slow serial-style
    grouped kernel is not a finished implementation. First establish exact
    arithmetic, then retain that exactness while making the grouped path
    genuinely economical.
22. **Every discovered defect gets a focused regression.** Reproduce flaky
    failures in a loop (up to 20 iterations when appropriate), reduce them to a
    focused test, then fold the invariant into the all-format/backend sweep and
    canonical integration gate. Every production defect must also have its
    focused regression registered explicitly in the `ProductionTestPreflight`
    suite; broad Unit or backend coverage does not replace that preflight entry.

**Replay tests are standard for controllers and GPU kernels.** New or changed
controllers and GPU kernels must include replay regressions explicitly
registered in `ProductionTestPreflight`. Replay recorded inputs and initial
state through the actual production implementation, preserving the relevant
policy/version, geometry, precision, ordering and execution configuration.
Check decisions, state transitions and outputs against the applicable numerical
contract; cover reset, partial work and repeated replay. Keep controller replay
fast and device-free where possible, and exercise GPU kernels in the explicit
CUDA/ROCm integration suites. Reject incomplete or incompatible traces and
report unsupported candidate paths instead of inventing missing observations.
Replay complements native capture and end-to-end gates; it does not replace them.

Name tests after the contract they prove. Reserve **replay** for replaying
recorded inputs and initial state through the production implementation against
an expected outcome. Repeating a synthetic fixture does not by itself make a
replay test. Construction, ownership, retirement and destruction checks are
**lifecycle** tests; allocation and layout checks are **contract** or **geometry**
tests. Use that distinction consistently in test names, labels and documentation.

### Performance and Observability

23. **Measure production binaries and production workloads.** Canonical server
    E2E and benchmarks use `Release`; `Integration` remains `-O3` with symbols
    and snapshots. Compare end-to-end behavior with relevant external baselines,
    not isolated kernel wins alone.
24. **Profile every new CUDA/HIP kernel.** Use `ncu`/`nsys` or
    `rocprof`/ISA inspection to report occupancy, registers/VGPRs, spills,
    throughput, memory efficiency, and launch geometry. Tune until occupancy
    and throughput are economical; zero spills is the default expectation.

**Use tensor cores for GPU prefill.** Prefill matrix kernels must use tensor
cores, or the architecture's equivalent matrix instructions, on GPUs that
support them. A non-tensor-core implementation is an exception only when
matched measurements prove that tensor cores are not beneficial for the
relevant architecture, precision and workload geometry. Preserve the applicable
numerical contract and retain the comparison evidence with the dispatch policy;
implementation convenience or an untuned candidate does not justify an exception.

25. **Profile CPU kernels with the same rigor.** Use `perf`, IPC/cache evidence,
    physical-core scaling, AVX2/AVX-512 runtime dispatch, and NUMA-aware tests.
    Work must scale sensibly from one thread through the physical cores per
    socket; hyperthreads are not the default worker budget.
26. **PerfStats is the production truth.** Add counters that prove the intended
    path actually ran, including full graph capture, MTP depth, routing mode,
    prefix-cache tier, collectives, transfers, and segmentation. E2E tests assert
    those counters, including no GPU D2H except the terminal result.
27. **Keep profiling evidence isolated.** Profile one exact kernel/ISA/shape/M
    candidate per profiler launch and attach that evidence to its timing record.
    Never contaminate candidate features with unrelated kernels or perturb the
    canonical timing run with profiler overhead.
28. **Optimize the feedback loop too.** Long preprocessing, CV, parsing,
    certification, and corpus adaptation work must use physical-core parallelism
    or efficient accelerator execution. Persistent buffers, graph capture, and
    resumable/additive corpora apply to tooling as well as inference.

### Failure, Testing, and Hygiene

29. **Fail fast and fatally.** Missing events, stale generations, null streams,
    unsupported topology, failed publication, segmented homogeneous replay, or
    incomplete state are fatal. Do not log a warning and limp onward, retry a
    different path, or disguise a deadlock with a huge timeout; collectives use
    the standard 30-second timeout unless a documented protocol requires less.
30. **Unit tests stay fast and device-free.** GPU work belongs in explicit CUDA
    and ROCm integration suites. Unit tests should finish in seconds, use shared
    tensor/arena fixtures, and test interfaces/state machines without loading
    models or occupying accelerators.
31. **Test state machines adversarially.** Transfer, KV-cache, prefix-cache,
    graph-reset, MTP advancement, promotion/demotion, eviction, and multi-stream
    publication suites should stress interleavings and lifecycle boundaries to
    destruction, not only verify a happy path.
32. **Use source sanitizers as architecture tests.** Forbid default streams,
    blocking syncs, direct coherence transitions, dynamic GPU allocation,
    host callbacks, row-replay production calls, and other structurally banned
    patterns. Keep allowlists narrow, named, and limited to true infrastructure.
33. **Logs are proportional to rarity.** Fatal state is `ERROR`, actionable
    anomalies are `WARN`, lifecycle summaries are `INFO`, diagnostics are
    `DEBUG`, and per-token/per-buffer/coherence traffic is `TRACE`. Never let
    logging create hot-path transfers or synchronization.
34. **Build and test with the repository's concurrency.** Use Ninja, ccache, and
    unrestricted `--parallel`; split very large generated kernel families into
    persistent translation-unit shards when that improves compile throughput.
    Do not cap ordinary builds/tests to an arbitrary small worker count.
    **Keep every compiled translation unit under 7,000 lines.** No `.c`, `.cc`,
    `.cpp`, `.cxx`, `.cu`, or `.hip` translation unit under `src/v2/` may
    exceed 7,000 lines (aim for `<= 6,000` lines along cohesive responsibility
    boundaries when growing or splitting a class or kernel family). This limit
    is enforced as a source-policy unit test with no permanent allowlist; keep
    giant generated lookup tables isolated in single-owner `.cpp` TUs and keep
    heavy SIMD/kernel templates out of ubiquitous headers.

### Code and Documentation

35. **Prefer typed, explicit C++ interfaces.** Use scoped enums, designated
    initializers, concepts, structured parsers, and fluent builders where they
    clarify policy. Avoid boolean soups, stringly typed wiring, duplicated mode
    names, and ad hoc pointer conventions.
36. **Document ownership and why.** Every touched source file needs a substantive
    Doxygen file header; public/protected and non-trivial private methods need
    complete Doxygen; inline comments explain lifecycle, arithmetic order,
    event edges, invariants, and performance reasoning so a junior developer can
    follow the implementation.
37. **Keep workflow docs timeless.** Skills describe stable procedures,
    commands, gates, and architecture; dashboards/project plans record current
    progress, measurements, failures, and next steps. Do not turn `SKILL.md` or
    `AGENTS.md` into a task diary.
    **Only tuning dashboards—at-a-glance status references for projects in
    progress—must declare and stay within a byte-size limit.** Use 15,000 UTF-8
    bytes unless another limit is explicitly agreed. Dashboards contain current
    status, comparison matrices, blockers, next actions, and evidence links;
    they never become exhaustive audit logs. Replace superseded entries rather
    than appending a chronology. Put detailed experiments, commands, samples,
    traces, and failure investigations in linked notes or dated records.
    **Regular project plans, design documents, proof documents, investigations,
    and other detailed records have no dashboard size limit.** Classify a
    document by its purpose; do not truncate a plan or proof to meet 15,000 bytes.
38. **Keep names and docs synchronized.** When modes or CLI options change,
    update code, tests, help, `README.md`, `AGENTS.md`, project docs, and source
    sanitizers together. Fully disambiguate execution modes rather than carrying
    historical aliases indefinitely.
39. **Keep changes scoped and the tree clean.** Preserve unrelated user edits,
    avoid incidental rewrites, remove generated debris, and never commit local
    result directories. Checkpoint meaningful green slices; publish large
    certified corpora through Git LFS in `Llaminar/corpora`, the optional
    top-level `corpora/` submodule, never as payloads in this source repository.

**Architecture Note (V2)**: The active architecture is **Llaminar V2** in `src/v2/`, a kernel-centric design with **DeviceGraphOrchestrator** (single-device) and **RankOrchestrator** (multi-device TP/PP) as execution paths.

- For a **high-level architecture map** of tensors, kernels, attention, MPI orchestration, and graph execution, see:
    - `.github/instructions/llaminar-architecture-v2.instructions.md`
- For additional V2-specific implementation details, see:
    - `.github/instructions/llaminar-v2-architecture.instructions.md`

## Branch and Release Workflow

Ordinary development starts from the current `develop` branch on a feature
branch named `feat/short-feature-description`. Use a separate worktree when
needed to preserve unrelated edits. Commit messages and PR titles follow
Conventional Commits: `<type>(<optional-scope>): <description>`, for example
`feat(planning): add explicit topology selection` or
`perf(cuda): improve prefill projection dispatch`.

Use the current protected `develop` workflow definitions and live repository
rulesets when preparing a PR or release from an older checkout. An old feature
branch's workflow files do not define the current release policy.

Push the feature branch and open a PR into `develop`. Draft PRs skip PR jobs;
marking a PR ready for review starts its required checks. Same-repository,
non-draft feature PRs enable native squash auto-merge, which must wait for every
required gate and an up-to-date merge candidate. Only PRs authored by
`dbsanfte` into `develop` may auto-merge without an owner review. The canonical
PR workflow builds AVX2 and AVX512 full-backend model-free test images in
parallel on separate self-hosted runners. Each runs complete device-free `Unit`
plus the canonical preflight `host` lane. AVX2 additionally requires the
complete hardware-qualified `ProductionTestPreflight` inventory in a separate
GPU container, including CUDA, ROCm, mixed-backend and exclusive work. Native
hardware observation and explicit CMake requirements own eligibility; absent
geometries remain unqualified in the receipt. Both GPUs are required, and
failures or skips in selected tests block the gate. The AVX2, AVX512 and
ARM64 checks are required. The native GitHub ARM64 PR check builds the same
`test-runner` and `runtime` targets with NEON and CUDA for GB10. It verifies
the sealed `ARM64PR` Unit
and host preflight results and checks Release startup.
Production certification still requires its own complete hardware qualification.
A successful develop merge builds the AVX512 and AVX2 runtime images in
parallel on standard GitHub-hosted Ubuntu 24.04 runners. Each ISA prepares its
cached toolchain and compiles the Release runtime in separate jobs. A final
job publishes the verified pair. The native ARM64 job builds and smoke-tests the
CUDA+CPU runtime before publishing its ARM64 tags.
These images are development artifacts; this gate does not certify a release.

Only upon explicit user direction, cut a release candidate branch named
`rc/<candidate>` from a develop commit whose AVX512 and AVX2 images have both
published. Master accepts same-repository `rc/*` PRs exclusively; a direct
`develop` → `master` PR is forbidden. RC updates may arrive only through a
same-repository `develop` PR and must preserve that develop source tree exactly.
Fixes belong on develop; cut a fresh candidate when a frozen candidate needs
replacement. If documentation/CI maintenance skipped publication, run
`gh workflow run ci.yml --ref develop --repo Llaminar/llaminar` and wait for
both source-pinned images before cutting the RC.

All RC certification jobs run on `llaminar-xeon-host`. The master PR gate
admits the frozen develop source behind the RC and its published image pair.
It runs complete Unit and production preflight for both ISAs, then multi-prompt
frozen-history PyTorch KLD panels on blessed serial
controls, six five-phase OpenCode sessions on AVX512, and finally benchmark
gates on both images. The only blessed configurations are dense Qwen3.8 and
QFN, each on 4×ROCm TP, 2×CUDA TP and 2×CUDA+4×ROCm+CPU TP-over-PP. The native
model definitions own those selections. The RC workflow runs no standalone
HTTP, token-regression or cross-host suite; OpenCode exercises the real
HTTP/native serving lifecycle. Full model-free preflight stays complete;
real-source admission runs inside the six cells' numerical fixtures. All stages
must pass before the independent RC release-eligibility check can pass. Retain
the panel row/summary CSVs, original full-stage parity CSVs, prerequisite receipts,
OpenCode proof and benchmark evidence, bound to the same source and images.

A certified RC squash merge into master tags a dated GitHub release, promotes
the exact tested image digests and attaches the test-run identity, numerical
accuracy CSVs and complete benchmark/stress evidence. No image is rebuilt on
master. Owner approval covers `rc/*`, `master` and other contributors’
PRs to `develop`. Post-release high-water publication preserves
concurrent develop work and joins the certified master commit as its second
parent. Never open or merge a master release merely because feature checks or develop image builds passed.

Documentation and CI/CD workflow changes may be committed and pushed directly
to `develop` with `[skip ci]` and `git commit --no-verify`. Keep this shortcut
limited to those changes; production code uses the feature-PR gates above.
Restore any temporary maintenance exception in the develop ruleset immediately
after the push.

Other direct protected-branch pushes, force pushes, skipped gates, or ruleset
bypasses require explicit user authorization for that operation. Keep the
active rulesets and `.github/workflows/` authoritative for exact checks and
commands; see `docs/production-ci.md` for workflow ownership and publication
boundaries.

## Project Agent Skills

Project-local skills under `.agents/` are the canonical specialized workflows.
Framework discovery paths are symlinks to these files so their contents remain
single-source.

- `.agents/cpu-tuning/SKILL.md`: CPU profiling, Linux `perf`, ISA analysis,
  physical-core/NUMA/OpenMP scaling, and AVX2/AVX-512 tuning.
- `.agents/cuda-tuning/SKILL.md`: CUDA profiling, Nsight diagnostics, CUDA
  kernel harnesses, and parity-preserving tuning.
- `.agents/rocm-tuning/SKILL.md`: HIP/ROCm profiling, `rocprof`, LLVM ISA
  analysis, and ROCm kernel tuning.
- `.agents/mtp-tuning/SKILL.md`: speculative decode, prefix-cache interaction,
  verifier parity, grouped MTP economics, and depth-controller work.
- `.agents/llaminar-testing/SKILL.md`: Unit/host PR checks, full production
  preflight, RC numerical panels, OpenCode stress and benchmark certification;
  focused parity, generation and HTTP/remote-MPI diagnostics.
- `.agents/nativequantised-gemm-tuning/SKILL.md`: cross-backend NativeQuantised
  GEMV/GEMM exact-overlay tuning, evidence collection, dispatch installation,
  and numerical/performance qualification. Generic fitting is retired; existing
  runtime rules continue to cover unmeasured shapes.
- `.agents/llama-cpp-comparison/SKILL.md`: matched Release comparisons against
  llama.cpp, exact bucket-aligned prompts, paired phase/kernel attribution, and
  overlap-aware performance evidence.

Do not copy skill bodies into `.codex/`, `.claude/`, or `.github/`; add or
update symlinks. Backend profiler commands, metric interpretation, and tuning
workflows belong in the applicable skill, not in this file.

## Sources of Truth

Prefer the narrowest code-owned source instead of copying volatile tables into
documentation.

| Concern | Canonical source |
|---|---|
| Architecture and ownership | `.github/instructions/llaminar-v2-architecture.instructions.md` |
| Build types, options, and targets | `src/v2/CMakeLists.txt` |
| CLI flags and help | `src/v2/config/CliSpec.*`, `OrchestrationConfigParser.*` |
| CLI conflict rules | `src/v2/config/ConfigValidator.*` |
| Lossless config documents and startup publication | `src/v2/config/OrchestrationConfigDocument.*`, `OrchestrationStartupPolicy.*` |
| Auto selection, candidates, and measured cost estimates | `src/v2/planning/AutomaticPlanningStartup.*`, `AutomaticOrchestrationCandidates.*`, `PlanningRequestCostModel.*` |
| Domain/tier grammar and routed-expert policy | `src/v2/config/ExecutionDomainDefinition.*`, `ExpertTierDefinition.h`, `src/v2/execution/config/RoutedExpertPolicy.h` |
| Durable movement defaults and runtime policy | `src/v2/execution/config/RuntimeConfig.h`, `src/v2/execution/moe/DeviceMoERebalancePolicyShared.h` |
| Runtime environment variables | `src/v2/utils/DebugEnv.h` |
| Test names, labels, and registration | `tests/v2/CMakeLists.txt` |
| Golden accuracy reference (PyTorch/HF KLD panels) | `.agents/llaminar-testing/SKILL.md`, `.agents/llaminar-testing/references/accuracy-panels.md`, `scripts/ci/release_accuracy_panels.py`, `scripts/ci/full_vocabulary_metrics.py` |
| Testing workflow | `.agents/llaminar-testing/SKILL.md`, `tests/v2/integration/parity/README.md`, `docs/production-ci.md`, and CMake registration |
| Public docs and release reports | `docs/public/`, `mkdocs.public.yml`, `scripts/ci/build_public_docs.py`; published GitHub release attachments own the evidence |
| Backend tuning procedure | `.agents/*-tuning/SKILL.md` |

Files under `docs/v2/projects/` are dated plans, investigations, and handoffs.
They provide historical context, not the current architecture, unless a live
source explicitly points to one.

### Corpus Repository Boundary

All published corpus families belong in `https://github.com/Llaminar/corpora`,
pinned by the source repository's `corpora/` gitlink. Keep collection work and
local results ignored. Installed policy source and small device-free test
fixtures remain here; corpus payloads do not.

Ordinary source checkouts, builds, container builds, and Unit/preflight gates
must not initialize this optional submodule or download its LFS objects. When
corpus work is requested, initialize metadata with
`GIT_LFS_SKIP_SMUDGE=1 git submodule update --init -- corpora`, then use
`git -C corpora lfs pull --include '<family>/<selected-generation>/**' --exclude ''`.
Publish the corpus commit and LFS objects in the data repository first, then
commit the updated source gitlink. Never restore the old in-source corpus root.

## Architecture Orientation

The active engine is `src/v2/`. Its production execution stack is:

```text
OrchestrationRunner
  -> GlobalOrchestrator       cross-rank named-domain PP/global TP
  -> RankOrchestrator         rank-local TP or local PP
  -> DeviceGraphOrchestrator  one participant/device
  -> ForwardExecutionEngine
  -> ComputeGraph + DeviceGraphExecutor
  -> compute stages -> persistent per-layer megakernels (prefill & decode)
     and explicit attention/collective stages -> CPU/CUDA/ROCm kernels
```

Graphs are participant-local and model-specific wiring is registered through
`GraphBuilderRegistry` and `SchemaFactoryRegistry`. `BufferArena` owns graph
activation/workspace storage, `PreparedWeightStore` owns stable prepared weight
handles, and `TransferEngine` is the public movement/coherence authority. See
the architecture document above before changing orchestration or graph
ownership.

HTTP serving uses one stable inference worker and bounded generation admission,
with independent HTTP capacity for discovery and passive `GET /stats` reads.
Stats project immutable terminal observations and host wall clocks; they must
never call live probes or synchronize devices. `PUT /stats` resets a typed
measurement epoch without canceling inference or clearing caches; an old active
request cannot repopulate new counters. Publication follows request cleanup.
`V2_Integration_HTTPRuntimeStatsAccounting`,
`V2_Integration_HTTPRuntimeStatsResponsiveness` and
`V2_Integration_HTTPRuntimeStatsHandlerLifecycle` explicitly guard these
ownership, reset, freshness and arithmetic contracts in production preflight.

## Build

Optimized `Release` and `Integration` builds reject memory spills in all
project-owned CUDA/HIP kernels, including generated specializations and test
targets. `cmake/GpuSpillGuard.cmake` owns this policy: CUDA uses fatal ptxas
spill warnings; HIP audits final per-architecture code-object spill counts and
LLVM's final per-function stack-slot classifications after compilation or a ccache hit.
Proven ROCm scalar-to-vector register-lane moves are reported, not rejected.
Incomplete allocation evidence fails closed. Do not disable the guard or add kernel
allowlists to make a build pass. Fix register pressure while retaining numeric
correctness and measured performance. Intentional private storage and diagnostic
call frames are distinct from register spills; Debug is not a performance gate.
Integration retains symbols but disables HIP's debug-unwind-only register saves,
which otherwise introduce scratch traffic absent from optimized Release code.
Full intrusive device call-frame unwinding remains available in Debug.
The model-free `GPUSpillCompilation` build dependencies prove spilling kernels
and device helpers fail, while register-only moves and deliberate-local-memory
kernels pass with the actual compilers. Preflight verifies the complete
source/compiler/architecture-bound proof, including every rebuild outcome.
Missing or stale evidence fails; installed test runners never need to carry a
compiler SDK or silently skip compilation-policy coverage.

Spill results are architecture-specific. Before publishing GPU kernel or
compiler-resource changes, compile the complete architecture set declared by
the canonical image build, not only the locally installed GPU's target. Record
the target set with the validation evidence. Passing native-device runtime
tests does not prove register allocation on the other shipped targets.

Spill evidence must also be reproducible. nvcc `--split-compile` partitions a
module nondeterministically, so identical compiles can allocate registers
differently and flip the spill verdict. It is forbidden on every project
target. Large kernel families get compile throughput from persistent
translation-unit shards instead, as CUDA NativeQuantised decode/prefill and
flash attention do. `V2_Integration_DeterministicGPUCompilation` in
`ProductionTestPreflight` checks every CMake declaration and the build's
actual device compile commands.

Parallel full-LTO RCCL builds use the builder-owned fixed linker installed by
`scripts/docker/install-rocm-lto-linker.sh`. Its source/patch pins belong to
`scripts/docker/rocm-release.env`; it recompiles one LLVM backend translation
unit and links the SDK's matching static archives, preserving parallel native
partitions. The installer proves original-code record loss and complete repaired
records on every shipping target, including unchanged final device bytes. Each
ISA has distinct object-partition YAML files; assembly-only diagnostic records
cannot substitute for actual object-backend allocation evidence. The canonical
spill parser reads every final kernel and helper. RCCL is a pinned external
dependency: its complete resource evidence reports physical spill usage and does
not certify zero spills, protocol correctness, native execution or performance.
Absolute zero-spill enforcement remains unchanged for project kernel targets. Host `fmt`/utility links keep
their host role; only the exact RCCL DSO output undergoes the native final-link
audit. `V2_Integration_RCCLFinalParallelLTOResourceEvidence` verifies the
source/compiler/DSO-bound compact proof without an SDK or accelerator. These are
build and test artifacts, not inference-time source hashing or device probes.
Local additional ISA selections require compiler proof for those explicit targets
as well as the shipping set. `RCCL_LTO_LINKER_PREFIX` can name that separately
proved compiler artifact; it cannot select an unqualified linker executable.

ROCm user-space package/source pins and the stable SDK alias belong only to
`scripts/docker/rocm-release.env`. Development and release images use the shared
`scripts/docker/install-rocm.sh` installer; local builds must select that same
SDK rather than mixing distribution libraries with a different compiler.
The host kernel driver is separate and must not be changed by these installers.

ROCm test/tuning builds also require the lightweight profiler-base annotation
closure. `scripts/docker/install-rocm-test-deps.sh` installs its pinned package
from the configured signed ROCm repository in both the compiler builder and
the installed test runner. A full development SDK already provides it. CMake
requires the package's imported target; do not hard-code an unchecked library
filename or add the profiler toolchain to the production serving image.

Use an out-of-tree Ninja build and unrestricted build parallelism. The
container image and workspace environment pin the same Ninja release. Resolve
that active executable once when configuring, record it in
`CMAKE_MAKE_PROGRAM`, and invoke builds through `cmake --build`. Never
alternate Ninja executables on one build tree: incompatible command-log hashes
can make every object appear dirty. If an existing tree names another
executable, reconfigure it once with the active devcontainer path before
building.

The CPU compiler's `OpenMP::OpenMP_CXX` selection also owns its runtime ABI.
Keep GPU compiler-private library directories out of inference `RPATH` and
`LD_LIBRARY_PATH`: an SDK may ship a `libgomp.so.1` compatibility alias that
actually contains LLVM `libomp`, silently replacing the GNU runtime selected
at link time. `V2_Integration_OpenMPRuntimeBinding` in
`ProductionTestPreflight` authenticates the real application's native loader
closure against the configured runtime's ELF SONAME, with a same-filename
shadow negative control. Do not use a benchmark-only preload to certify a
misbound binary; correct its build/runtime search path and rerun unprofiled.

For ROCm qualification, `ROCM_PATH` owns the header and device-bitcode roots as
well as dependency discovery. Every HIP compile/link command binds `--hip-path`
and `--rocm-path` to that same SDK; relocated compiler discovery alone can still
inherit old `/opt/rocm` headers. `V2_Integration_ROCmSDKCompilerBinding` applies
the source-independent validator to the build's complete compile database and
belongs to `ProductionTestPreflight`; its negative controls remain device-free.
Optional component headers use `cmake/ROCmSDKHeaders.cmake` and that same SDK
authority. Do not borrow cached CK or other component headers from `/opt/rocm`
or system include directories when a selected SDK does not provide them.
`V2_Integration_ROCmSDKHeaderDiscovery` proves conflicting SDKs and warmed
build-tree discovery and belongs to `ProductionTestPreflight`.

CUDA builds use the canonical capture-reentry NCCL dependency installed by
`scripts/docker/install-nccl.sh` in both development and release images.
Outside those images, run `sudo bash scripts/docker/install-nccl.sh` before
configuring. The runtime loads the exact NCCL library selected by CMake, with
the dependency's distinct SONAME. Retained parent recording requires its
corrected stream-membership lifecycle. Do not substitute a system library or
search for another installation after dependency admission.
`V2_Integration_NCCLConfiguredLibrary_*` replays the actual loader's configured,
explicit and missing path behavior without loading a runtime. Its original-code
control authenticates the former bare-SONAME search so dependency qualification
cannot certify one library while inference loads another.
The same installer repairs native GIN auto selection when a successful probe
finds no compatible devices. `V2_Integration_NCCLGinSelection` belongs to
production preflight: the dependency builder replays the actual selector and
the original failing code, while installed runners authenticate the resulting
source/DSO-bound proof without an SDK or accelerator.

The server, OpenCode, numerical tests and benchmarks use the same canonical
RCCL and NCCL dependencies. Build RCCL with the pinned upstream commit,
patches, function set and MSCCL setting used by the shipping image. Use
`LLAMINAR_BUILD_RCCL_FROM_SOURCE=ON` to build it locally. CMake verifies the
producing installation's evidence before binding either library by absolute
path. To use extracted shipping libraries in a local checkout, provide
`LLAMINAR_PUBLISHED_COLLECTIVE_IMAGE` with the immutable GHCR manifest
reference. Configuration compares each selected ELF with its image and checks
the upstream pin and patch inputs. OpenCode records the mapped libraries on
the ranks that performed native collectives. Keep the driver and SDK versions
independent of this dependency selection.
Both loaders retain their exact selection until unload and withdraw resolved
callbacks before closing a partially admitted library.
`V2_Integration_NCCLPartialAdmission` and
`V2_Integration_RCCLRetainedLibraryIdentity` replay the actual loader bodies
and their original failures in preflight without loading a GPU runtime.

Native NCCL/RCCL asynchronous groups retain successful thread creation separately
from worker execution state. Partial creation failure signals the existing abort
state, joins every created worker, and only then destroys jobs or their storage.
A failed join is fatal before cleanup; returning an error is insufficient because
some native callers deliberately ignore abort results. The dependency builders
replay the actual native bodies and original-code negative controls.
`V2_Integration_NCCLThreadLifetime` and
`V2_Integration_RCCLThreadLifetimeReplay` authenticate the source/DSO-bound
results in production preflight without SDKs or accelerators. These host-lifetime
proofs complement actual communicator, capture and admission tests.

Apply the canonical RCCL patch chain through
`scripts/docker/apply-rccl-capture-patch.sh`. It validates the entire transition
in a temporary index before updating source, so overlapping patch context cannot
leave a partially updated tree. Fresh sources, the explicitly supported prior
chain and the complete current chain are accepted; repeated application preserves
unchanged file mtimes. `V2_Integration_RCCLPatchChain` guards this contract.

For gfx906, `scripts/docker/install-rocblas-gfx906.sh` compiles matching rocBLAS
and Tensile sources, including the full floating-format kernel inventory.
The host DSO, device code objects and dispatch metadata form one authenticated
runtime closure. Both CPU ISA images copy that closure from the builder; never
graft another release's kernel pack into a newer DSO or ship only the host
library. `V2_Integration_ROCmBLASKernelPackaging` belongs to preflight, alongside
the functional floating-format BLAS/expert tests.

NCCL and RCCL shared-file creators acquire fresh names exclusively and retire
partial file creations before returning failure. Their complete native host
translation-unit replays and literal original controls run in the dependency
builder. `V2_Integration_NCCLSharedFileLifecycle` and
`V2_Integration_RCCLSharedFileLifecycle` authenticate the resulting
source/compiler/DSO-bound evidence in production preflight without an SDK or
GPU. These proofs cover named-file partial creation, not failed GPU registration
or complete communicator retirement.

RCCL protocol defaults are communicator-local values. Do not cache thread limits
or publish partially initialized protocol arrays across communicator lifetimes.
`V2_Integration_RCCLProtocolDefaults` verifies the real native consumers and an
original-code negative control for both architecture orders and concurrent first
use. Its source/DSO-bound proof is produced in the compiler builder; installed
preflight needs neither the vendor source nor an accelerator. An external local
RCCL build must export its compile database and be supplied through
`RCCL_PROTOCOL_BUILD_DIR` alongside the exact `RCCL_LIBRARY` selection.

RCCL per-collective protocol and algorithm selectors use native enum indices.
Their name table must derive from the canonical enum-to-name function rather
than a separately ordered list. `V2_Integration_RCCLCollectiveSelectors` proves
the actual parser against every tunable collective and the original faulty
table. Its builder-only probe captures diagnostics locally without querying HIP;
installed preflight verifies the source/DSO-bound evidence without a GPU or SDK.

RCCL's small-AllGather LL preference is a native, communicator-local policy.
It is published only after a complete blocking `ncclCommInitAll` proves the
four-gfx906, single-process direct-SHM transport configuration. It applies to
at most 16 KiB of live data per rank; explicit selectors and external tuners
retain their native semantics. Channel geometry and other native postpasses
remain owned by RCCL. `V2_Integration_RCCLSmallAllGatherPolicy` verifies the
actual selector and complete-clique publication helper, including the original
enqueue negative control. Its builder-owned proof is source/compiler/DSO bound;
it does not replace real captured-collective, model-parity or performance tests.
`V2_Integration_RCCLSmallAllGatherProofPackaging` rejects incomplete or stale
proofs. A failed rebuild must retire any prior successful proof before it runs.

RCCL bootstrap proves host/process identity before selecting transport storage.
Container launchers pair IPC storage with PID identity: private IPC is the
ordinary policy; explicit host/peer IPC must also join the matching PID namespace.
ROCm SMI's shared recursive mutexes use namespace-local thread IDs, so sharing
their storage across independent PID namespaces can admit two owners and crash.
`V2_Integration_DockerIPCIdentity` in preflight proves the launch contract and
container-scoped retirement even when a shared PID namespace exposes other jobs.
Same-process SHM connections use native mapped pinned backing; cross-process
connections retain real IPC, never an exported raw process pointer. The required
passive storage ABI observes endpoint mappings, not unique physical bytes, and
must never become a second admission ledger. `V2_Integration_RCCLHostTransportStorage_Clique2`
and `V2_Integration_RCCLHostTransportStorage_Clique4` each prove captured replay and both endpoint retirement orders; dependency admission
and source-bound packaging regressions also belong to `ProductionTestPreflight`.

ROCm graph execution also requires the canonical HIP runtime built by
`scripts/docker/install-hip-graph-runtime.sh`. Development and release builders
install the remaining source-bound native graph repairs; Release images copy
that exact DSO from the builder. Outside those images, install the matching SDK
compiler/development closure through the shared installer and build the same
HIP artifact before ROCm gates. Do not disable packet capture
or serialize independent graph builders to hide an unfixed system HIP runtime.
The HIP installation receipt authenticates the public SONAME and link-time
aliases as well as the versioned artifact. The package-stamped filename must
also identify that same repaired DSO; leaving a stock candidate beside it lets
`ldconfig` silently restore unpatched code. A receipt for a file callers do not
load is not qualification evidence.
`V2_Integration_HIPConcurrentGraphIdentity` is the focused preflight proof that
every operation survives concurrent construction and replay.
`V2_Integration_HIPGraphQueuePlacement` additionally proves that independent
branches retain distinct available hardware queues when launch streams change
and other stream owners have uneven reference counts. Logical stream counts
alone do not prove concurrent scheduling. The canonical repair keeps the
existing hardware queue limit; do not raise that limit to hide queue aliasing.
`V2_Integration_HIPGraphBatchPublication` proves every retained kernel dispatch
survives long native packet batches, repeated queue wrap and ordered launch-stream
changes. The canonical runtime copies every AQL body with an invalid header
before release-publishing valid headers; an interior packet is never considered
published merely because the batch's first header is still invalid. Batch
admission preserves the single-packet writer's vacant-slot boundary for the
entire reserved extent; reserved slots are not already published work. Do not
disable packet capture, shrink batching or add inference synchronization to
substitute for this publication contract. Every runtime repair participates in
the installer's authenticated reuse receipt and ships with both CPU ISA images.
`V2_Integration_HIPGraphLaunchOrdering` proves that every independent native
graph root consumes its launch stream's incoming producer frontier, including
external event waits and parent-to-child dependencies. Keep the dependency
fan-out in the native graph authority; do not serialize roots or mirror device
state on the host to compensate for a missing edge. The same regression checks
the complete exit frontier of uneven independent roots and retained children.
Join the actual last submission on each reused FIFO; graph depth or unordered
container iteration must never substitute for the queue's completion frontier.
`V2_Integration_HIPEmptySegmentPublication` proves that an empty captured
segment still publishes a requested native completion signal, including child
graphs and cross-stream consumers. A reserved signal without a producer is a
fatal native lifecycle defect, not permission to add a host synchronization.
`V2_Integration_HIPHostThreadStack` proves retained diagnostic/timeline graphs
admit a client with large initial ELF TLS on a link with native host atomics.
Production MoE kernels publish epoch failure status and trap on fatal routing
contracts without requiring a hostcall listener. Native pthread stack admission owns
that layout; never cap worker stacks below valid client TLS or add retries and
environment overrides to hide a rejected thread. The installer backports the
upstream stack repair when absent from its pinned release.
`V2_Integration_HIPEventProducerLifetime` proves a retained completion remains
usable after its producer stream retires, including concurrent queries,
rerecording and actual native stream-address reuse. Capture metadata borrows
the original monotonic stream identity under the native device registry; an
event must never dereference an unowned producer pointer or retain an otherwise
retired queue merely to inspect capture state. The event retains its own
completion independently of that metadata lifetime.
`V2_Integration_HIPSDMAStreamSharing` proves that mapped round trips and captured
NoCU copies remain byte-exact when independent stream owners outnumber physical
DMA engines. Engine scarcity requires native queue sharing, never silent copy
loss, a compute-blit substitute or host serialization. A completion marker is
not a byte-transfer certificate; verify payloads and exact guarded extents.
`V2_Integration_HIPSDMAEventPublication_*` additionally proves that ordering
receipts for independent NoCU copies can complete while a shared compute queue
is held by an unrelated graph. They retain the exact native SDMA frontier;
real stream dependencies must never be dropped to obtain progress.
`IWorkerGPUContext::createEvent` defaults to `GPUEventPurpose::Ordering`, with
timing disabled, consistently with `IBackend`. Actual profiling callers must
explicitly request `GPUEventPurpose::Timing`. A timestamp barrier is not an
ordinary transfer receipt. CUDA and ROCm native event-purpose tests and the
device-free policy/timeline regressions belong to `ProductionTestPreflight`.
`V2_Integration_HIPGraphWaitConcurrency` proves finite-work graph cost heuristics
never collapse a waiter ahead of its independent producer, in flat and child
graphs and both timeline widths. Validate progress eligibility before applying
an economy heuristic. Keep the native optimization for ordinary finite work;
do not set global scheduling overrides or add synchronization to hide a deadlock.
When rolling the SDK forward, audit which repairs are already upstream and
retain only the remaining authenticated patches. Every listed regression must
still pass against the actual upgraded runtime, not just its source packaging.

`ROCmRuntimeStartup` also prepares the process-wide explicit host-memory ABI
before HIP/HSA initialization: native driver-backed host allocations and pinned
buffer-object registration (`HSA_USERPTR_FOR_PAGED_MEM=0`, `HSA_USE_SVM=0`).
Callers do not set these as tuning flags or substitute HMM-managed host ranges
for TransferEngine ownership. Conflicting or late setup fails ROCm admission;
CPU-only startup must not initialize a GPU to prepare this policy.
ROCm registration also isolates its first/last base pages from neighbouring
huge-page reclaim through `HostRegistrationPageBoundary`. Do not replace this
storage-boundary contract with a global THP setting or a driver-warning
allowlist; interior huge pages remain eligible and TransferEngine retains
registration ownership. Its geometry and captured-replay regressions belong
to `ProductionTestPreflight`.

Full-backend binaries also run on CPU-only cluster members. Keep CUDA Driver
API binding in `CUDADriverApi`, prepared before CUDA graph recording; do not
restore a public `CUDA::cuda_driver` dependency or inject toolkit stubs into
test discovery. Native CUDA execution still requires the real host driver.

```bash
LLAMINAR_NINJA_BIN="$(command -v ninja)"

# Debug: assertions/snapshots, no optimization
cmake -B build_v2 -S src/v2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DCMAKE_MAKE_PROGRAM:FILEPATH="${LLAMINAR_NINJA_BIN}"
cmake --build build_v2 --parallel

# Release: production and performance measurements
cmake -B build_v2_release -S src/v2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_MAKE_PROGRAM:FILEPATH="${LLAMINAR_NINJA_BIN}"
cmake --build build_v2_release --parallel

# Integration: -O3, symbols, assertions, and snapshots
cmake -B build_v2_integration -S src/v2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Integration \
  -DCMAKE_MAKE_PROGRAM:FILEPATH="${LLAMINAR_NINJA_BIN}"
cmake --build build_v2_integration --parallel
```

For ARM port work, `cmake/CPUInstructionSet.cmake` owns the architecture/ISA
compiler envelope; `src/v2/utils/ARMCPUFeatures.h` owns native optional-instruction
observations. The core-free `tests/v2/portability` project uses the normal CPU
architecture regression registrations; see the README's AArch64 checks.
The native Linux ARM64 PR gate also exercises the production CPU paths and
checks startup of the CUDA+CPU release image. Real-checkpoint inference and
GPU execution require their own qualifications.

The supported build types are `Debug`, `Release`, and `Integration`. CUDA and
ROCm are both enabled by default. Disable an unavailable toolchain explicitly,
for example:

```bash
cmake -B build_v2_cpu -S src/v2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Integration -DHAVE_CUDA=OFF -DHAVE_ROCM=OFF \
  -DCMAKE_MAKE_PROGRAM:FILEPATH="${LLAMINAR_NINJA_BIN}"
```

`llaminar2_core` is the core implementation target and `llaminar2` is the
application. Integration and Debug enable snapshots; Release snapshots are
opt-in through the current CMake option. Do not maintain a second option table
here—inspect the CMake file when adding or changing a feature.

## Run and Inspect Configuration

### Start with auto, then measure before overriding

Use the public `plan`, `serve`, `oneshot`, and `benchmark` subcommands. Start
with the model, required context, and only the user's actual constraints.
Automatic planning is the default when no placement is declared; `--auto` is
optional. Do not preselect a device count, strategy, collective, precision,
expert quota, movement policy, or graph bucket to reproduce an old benchmark.
First inspect and measure what the installed production defaults select, then
make explicit, separately measured overrides if needed.

```bash
./build_v2_release/llaminar2 plan --help
./build_v2_release/llaminar2 serve --help

# Direct auto serving; only ROCm compute is permitted in this example.
./build_v2_release/llaminar2 serve \
  -m models/model.gguf --only-backends rocm -c 32768

# Inspect and save the selection for the same inference policy.
./build_v2_release/llaminar2 plan \
  -m models/model.gguf --only-backends rocm -c 32768 \
  --output /tmp/llaminar-plan.json

# Apply exactly that selection, without rerunning auto search.
./build_v2_release/llaminar2 serve --config /tmp/llaminar-plan.json
```

Substitute an existing GGUF and a context that admission can fit. Omit
`--only-backends` to consider all discovered compute backends. Supply the same
intended MTP, KV-cache, and prefix-cache settings to `plan` as to `serve`;
changing capacity-affecting settings afterward requires renewed admission.

Auto reads the GGUF metadata, gathers the MPI cluster inventory, admits
candidates through `PhysicalMemoryAuthority`, and ranks bounded estimates of
prefill and generation cost. These are predictions, not whole-model benchmarks
or a guarantee that every visible device will be selected. A fresh search may
select a different subset; use a saved apply document when comparing one fixed
topology across runs.

Use constraints deliberately:

- `--only-backends cpu,cuda,rocm` restricts compute, not host control/storage.
- `--auto-device-counts cuda=2,rocm=2` requires exact physical compute counts
  for the named backends while leaving endpoint identities, rank ownership,
  layer splits and tier choices to auto. CPU counts mean NUMA endpoints, not
  threads or MPI ranks. Combine with `--only-backends` to exclude other
  backends; unlisted counts are unconstrained. Use this for an actual topology
  requirement, not to reproduce an old default-performance score.
- `--only-strategies single,tp,pp,expert-overlay` restricts candidate families.
  Do not add it merely because a model is MoE. A homogeneous single-domain MoE
  candidate is currently labeled `tp` even though its runtime uses ExpertOverlay;
  an `expert-overlay`-only filter excludes that candidate. Inspect the resolved
  domains and routed-compute policy, not just the strategy label.
- `--prefer-backend` and `--prefer-strategy` are soft tie-breaking preferences;
  they do not override admission or hard constraints.
- `--plan-workload <prefill,generation>` supplies an optional expected request
  horizon for ranking. Both counts must be positive and fit the context; this
  does not limit inference output. Omit it for the initial default baseline.
- `--auto-hosts all` requires compute on every discovered physical host. The
  default permits a host subset; neither form means "use every GPU/rank."

Explicit devices/domains/tiers or an applied plan select apply mode instead.
`--planning-mode apply` may make that intent explicit; do not combine authored
placement with `--auto` or auto-search filters/hints. `plan` requires automatic
intent; inspect authored placement with `serve --dry-run --explain-placement`.
Use `--validate-only` for parsing/configuration checks, not as proof of hardware
fit, graph support, or successful inference. Current help and `ConfigValidator`
remain authoritative; accepted syntax alone is not a capability certificate.

### Execution modes and explicit placement

| Mode | What is distributed | Explicit surface when required |
|---|---|---|
| Single device | The complete model executes on one compute endpoint, without inter-device collectives. | `--device cuda:0`, `rocm:0`, or `cpu:0` |
| Dense TP | Participants cooperate on each layer using tensor shards and collectives. | `--tp-devices` with `--tp-scope`, or a named TP domain |
| Dense PP | Consecutive main-layer intervals execute in ordered domains; a domain may itself use TP. | `--define-domain` plus `--pp-stage` |
| ExpertOverlay | Routed experts of the same layer are placed across one or more domains/tiers; results return to the continuation domain. This is not a layer pipeline. | `--expert-tier` (preferred compact form) |

```bash
# Single GPU. Use rocm:0 for ROCm or cpu:0 for one CPU NUMA endpoint.
./build_v2_release/llaminar2 serve -m models/model.gguf --device cuda:0

# Dense TP within one rank; the device list supplies the degree.
./build_v2_release/llaminar2 serve -m models/dense.gguf \
  --tp-scope rank_local --tp-devices rocm:0,rocm:1

# Dense PP example ONLY for a model with 64 main transformer layers.
# Change the contiguous, inclusive intervals to the actual GGUF geometry.
./build_v2_release/llaminar2 serve -m models/dense-64-layer.gguf \
  --define-domain 'early=rocm:0;scope=rank_local' \
  --define-domain 'late=rocm:1;scope=rank_local' \
  --pp-stage '0=early:0-31' --pp-stage '1=late:32-63'
```

CPU `--device cpu` is special shorthand for all local NUMA endpoints, not one
device; `cpu:N` selects one. Do not combine `--device` with `--tp-devices` or
named domains. An optional `-tp N` must match the device-list length. Named
domains specify their own width, so do not append an unrelated `-tp` degree.

`rank_local` means multiple devices in one MPI process; `node_local` means
participants across ranks on one physical host; `global` spans the selected
MPI ranks, potentially across hosts. These scopes are not interchangeable and
do not describe expert compute distribution. A native GPU TP group uses one
vendor's collective; do not treat CUDA and ROCm as one NCCL/RCCL group. Put
distinct hardware groups in separate domains with an admitted boundary.
For dense PP, stage intervals must cover the main model without gaps/overlaps;
trailing MTP sidecar blocks are not extra pipeline layers. Automatic dense PP
is not a substitute for an MoE expert topology.

### ExpertOverlay tiers, capacity, and compute policy

All multi-device routed MoE uses one ExpertOverlay placement authority,
including a single-tier homogeneous deployment. Start with auto; use compact
tiers only when the user needs an authored placement:

```bash
# One authored homogeneous tier.
./build_v2_release/llaminar2 serve -m models/moe.gguf \
  --expert-tier 'accelerator=rocm:0,rocm:1;priority=0'

# GPU continuation and a two-NUMA-endpoint CPU expert tier.
./build_v2_release/llaminar2 serve -m models/moe.gguf \
  --expert-tier 'accelerator=cuda:0,cuda:1;priority=0' \
  --expert-tier 'capacity=cpu:0,cpu:1;priority=10'
```

Use observed device/NUMA IDs. Bare `cpu` is not a domain/tier participant
address, even though `--device cpu` is valid. Tier names are opaque labels,
never hard-coded "hot/warm/cold" roles. Integer priorities must be distinct:
smaller numbers are preferred and select the default continuation; the greatest
priority is the derived final-coverage tier. Do not write `fallback=true`.
That internal coverage role is neither a CPU requirement nor an error fallback.

The continuation owns the main inference path and receives the combined routed
output; additional expert tiers do not become independent samplers or MTP
controllers. Base-model and shared-expert domains default from continuation.
Scope, ownership, collective and physical expert capacity resolve through the
shared normalization/inventory and `PhysicalMemoryAuthority`, not tier names.

Omit capacity fields (or use `memory-mb=auto`) for automatic admission including
weights, KV/recurrent state, workspaces, prefix storage and movement buffers.
For a deliberate restriction, add `;memory-mb=N` or
`;max-experts-per-layer=N` to a tier. Do not hard-code expert counts to fill
VRAM or subtract another private reserve. Resolved live per-layer quotas are
authoritative: migration changes which experts occupy those slots, not a
promise that every lower-priority tier eventually drains.

Keep these policy axes separate:

- With `--auto` and default dynamic maintenance, the planner selects
  `tensor-sharded` for every MoE family
  whose original weight blocks admit the requested rank-local GPU TP degree.
  For single-request serving on one host, a GPU TP continuation and a CPU TP
  capacity tier each shard the experts they own. Include the predictor's weight
  geometry in admission when serving with MTP. An explicitly authored domain
  uses its declared compute policy. `apportioned` assigns whole experts to
  participants and `replicated` places complete experts on every participant.
  Mapped GPU/CPU `observe` reads executed-row counts from the original
  continuation ticket. A single stationary GPU tier needs a layout with its
  own observation producer when observation is requested.
- `--moe-continuation-dense-policy` changes dense/shared work, not routed expert
  placement. Prefer its resolved automatic policy. Explicit choices include
  `replicated`, `tensor-parallel`, `tensor-parallel-decode-mirrored-embedding`,
  and `prefill-tensor-parallel-decode-replicated`; replication has a memory cost.
- `--moe-routed-expert-owner-order ordinal|random` chooses initial owner ordering;
  it does not enable or disable later movement. `--moe-hot-expert-cache` controls
  optional extra expert replicas, not the number of uniquely owned experts.

Advanced authored roles use `--moe-routed-expert-continuation-domain`,
`--moe-routed-expert-base-model-domain`, and `--moe-routed-expert-shared-domain`.
The expanded forms split the same intent into
`--moe-routed-expert-domain 'name=devices;...'` and
`--moe-routed-expert-tier 'tier@name;priority=N;...'`. Unlike compact tiers,
these require explicit `--moe-routed-expert-placement single-domain` or
`tiered-overlay` to enable placement. Domain options such as `scope`, `owner`,
`ranks`, `backend`, and `expert_compute` override those
particular axes; do not specify them all unless the topology actually requires
it. A routed domain accepts single/rank-local/node-local scope, not a global
TP domain; cross-host overlay connects distinct hardware domains.

### Dynamic residency maintenance and overrides

`--moe-residency-maintenance dynamic` is the default, with default residency
`rebalanced`. The sole overlay authority uses routed demand and migration
economics for cross-tier promotion/demotion and within-tier skew reduction.
Within-tier redistribution requires distinct eligible owners. A fully resident
tensor-sharded tier has one joint owner and stays stationary. For a GPU/CPU
deployment, verify promotions and demotions through completed physical bytes
and committed placement epochs on the original tiers. Measure amortized
inference time over a workload long enough for a transfer to pay off.

For a new placement without an explicit residency policy,
`--moe-residency-maintenance off` defaults residency to `static-by-id`;
`observe` records demand without publishing physical moves.
`--moe-routed-expert-residency` can explicitly override placement policy, but
does not by itself select the maintenance mode. An applied plan retains its
authored residency policy. Prefer changing just the maintenance flag for a
fixed-placement Static/Dynamic A/B rather than supplying redundant flags.

| Tuning purpose | Relevant override |
|---|---|
| Histogram cadence and adaptive growth | `--moe-residency-maintenance-window`, `--moe-residency-maintenance-max-window`, `--moe-residency-maintenance-window-growth` |
| Lifetime over which a move must repay its cost | `--moe-migration-payoff-horizon-tokens` (distinct from the histogram window) |
| Preallocated movement capacity | `--moe-migration-transfer-slots` (more slots also consume admitted memory) |
| Background GPU submission concurrency | `--moe-migration-execution-streams` (positive, no greater than slot count) |
| Active cycles admitted in a wave | `--moe-migration-cycles-per-wave` (positive, no greater than slot count) |
| Skew and benefit thresholds | `--moe-dynamic-imbalance-threshold-permille`, `--moe-dynamic-min-improvement-permille`; inspect help for device-specific economy controls |

Numeric defaults live in `RuntimeConfig.h`, `DeviceMoERebalancePolicyShared.h`
and CLI help, not a second tuning table here. Keep initial baselines at defaults;
then vary one relevant policy, include enough tokens to observe its horizon,
and compare correctness, completed movement, memory footprint and unprofiled
throughput. Do not disable maintenance silently to report a faster default.

Current-batch least-loaded assignment (LLEP) is separate from durable movement.
Domain fields `routed_prefill_assignment` / `routed_decode_assignment` select
`static-owner` or `least-loaded-resident` where supported; grouped MTP verifier
rows are decode work, not ordinary prefill. There is no `llep` value for
`--moe-residency-maintenance`. See `RoutedExpertPolicy.h` and domain validation
for supported combinations rather than treating these policies as synonyms.

An authored homogeneous multi-GPU domain can select projection ownership with
`expert_compute=gate-up-owned-down-columns`. It keeps movable gate/up pairs
with their expert owner and fixes disjoint full-K
down-output columns on every participant. Both exchanges are graph-visible:
proven no-P2P domains use device-counted TransferEngine channels for compact
intermediates; enabled native P2P and completed-column publication retain
NCCL/RCCL. Channels belong to the admitted domain and are reused across
sequential layers and graph families, never allocated per layer. `apportioned` remains the
explicit whole-expert A/B control; never reinterpret that explicit choice.
CPU, heterogeneous, cross-tier and cross-rank projection
execution are not admitted by this implementation. Compare the same model,
topology, precision, MTP, movement and request policy before claiming a benefit.

### Cluster launch and shared runtime policy

Executable entrypoints enter `MPISessionOwner` before MPI/runtime setup. Its
CPU-only sibling `llaminar_mpi_session` owns the actual descendant process tree
and fresh temporary/shared-memory roots through final retirement. Never delete
MPI files at `MPI_Finalize`, scan another job's files, or infer retirement from
a numeric PID or an empty process group. External MPI parents retain their own
job ownership; explicit native launches use the same helper and MPI's `--`
application delimiter. Canonical `add_v2_test` registrations use this owner,
including `NO_MPI` jobs; cancellation must finish native retirement before the
next campaign lane. Keep the matching sibling helper and native component in
runtime/test installation and register changed lifetime behavior in
`ProductionTestPreflight`.

The executable normally bootstraps MPI and installs rank, NUMA, OpenMP, and
BLAS placement. Do not use `--no-mpi-bootstrap` for ordinary execution; it is
only for a debugger or the profiler workflow described by the backend skills.
Use the same frontend for cluster-aware selection permitting ROCm and CPU
compute, then inspect the selected continuation and remote participants:

```bash
./build_v2_release/llaminar2 plan -m /models/moe.gguf \
  --mpi-hostfile /cluster/hosts --only-backends rocm,cpu \
  --auto-hosts all -c 32768 --output /tmp/llaminar-cluster-plan.json
./build_v2_release/llaminar2 serve --config /tmp/llaminar-cluster-plan.json
```

`--hostfile` and `--mpi-hostfile` name the same MPI cluster intent. MPI owns
hostfile slot admission; each rank supplies its actual hardware and worker
geometry. Do not infer physical hosts from rank numbers or copy launcher-local
CPU IDs/widths onto remote hosts. Images/binaries and model paths must already
be provisioned on peers; a hostfile does not distribute them. See the README's
remote-MPI recipe for container transport setup. A node-local channel remains
node-local even when a hostfile is supplied.

`plan` and `serve` share the complete runtime parser. Plan adds only checked
output options; never restore a private MTP, KV, strategy or economy table.
Automatic search runs only on discovery root through `AutomaticPlanningStartup`;
all discovery ranks participate in evidence preparation using one immutable
inventory. Publish the complete apply document before rank admission. Runner
factories remain apply-only; do not repeat search on followers or in a factory.
Saved execution selection retains discovery-rank order and process count; apply
it through `MPIContextFactory::selectRanks` before runner construction. Never
interpret execution device maps as discovery rank IDs or narrow discovery launch
from the selected inference endpoints alone.

Automatic ranking uses the shared `OrchestrationPlanningWorkload` policy
(CLI `--plan-workload`, YAML `planning.workload`). Do not substitute KV capacity
or a frontend-local horizon for that objective. Applied plans contain placement,
not another search policy. Compact tiers also adapt to existing canonical
domain/tier types; they must not acquire a second capacity or role authority.

Production model activations support FP32 only; other activation precision
requests fail as unimplemented. KV precision, allreduce wire precision and expert
weight formats are separate settings. Leave their defaults intact for the
initial auto baseline. Prefix caching is enabled by default. Complete GGUF MTP
heads automatically enable MTP with dynamic depth; `--mtp` requires those heads
and `--no-mtp` explicitly disables prediction while retaining supported
single-device, TP, PP, and multi-device MoE admission. YAML `mtp.enabled: auto`
preserves automatic intent; explicit booleans select the corresponding mode.
`--mtp-depth-policy fixed` requests fixed depth.
MTP verification defaults to `speculative-sampling`, which also specializes
greedy requests without changing their depth economics. Non-greedy requests
must not silently disable MTP. Explicit `--mtp-verify-mode greedy` is a
greedy-request-only restriction; incompatible sampling fails with a diagnostic.
Request admission derives execution policy from the actual sampler while
retaining the startup graph envelope and authored verification capability.

MTP hardware defaults are selected once by `ExecutionPlanBuilder` from the
complete continuation domain and canonical device inventory. Their numeric
source is `execution/config/MTPDepthDefaults.h`. Preserve automatic versus
explicit request intent through CLI/YAML and MPI; never infer an override by
comparing its value with an old default. Other expert tiers cannot select the
continuation policy. Request admission resolves the profile into the existing
device-controller ABI without changing MTP enablement, mode, or graph capacity.

`--mtp-terminal-head-policy auto` is the public default: CPU continuation
domains use vocabulary-sharded heads, while CUDA/ROCm retain mirrored full
heads. Expert-only tiers do not change that choice. Explicit
`vocabulary-sharded` or `mirrored-full-vocabulary` overrides are preserved.
The rank compiler seals the policy before memory admission; graph construction,
saved plans, and physical-weight accounting consume that same resolved value.

## Benchmarking

Use a Release binary and a fixed model, device, prompt bytes, decode length,
sampling policy, and runtime configuration for comparisons.

```bash
# Measure automatic production selection first, with only a backend constraint.
./build_v2_release/llaminar2 benchmark \
  -m models/model.gguf --only-backends rocm \
  --prompt "A fixed prompt used for every comparison." \
  -n 256 --temperature 0 --seed 42

# Use a saved plan when the comparison must retain identical placement.
./build_v2_release/llaminar2 benchmark \
  --config /tmp/llaminar-plan.json \
  --prompt "A fixed prompt used for every comparison." \
  -n 256 --temperature 0 --seed 42
```

Greedy sampling (`--temperature 0 --seed 42`) is not diagnostic kernel
determinism. `--deterministic` also sets `LLAMINAR_DETERMINISTIC=1`, which can
disable optimized kernel dispatch and projection concurrency. Do not use it
as an incidental benchmark convenience or compare that result with normal
production dispatch without identifying the changed policy.

Benchmark mode owns warmup, repeated measurement, cache clearing, prompt
identity, and result reporting. Read `BenchmarkMode`, `BenchmarkRunner`, and
`DebugEnv.h` for current defaults. Use PerfStats to prove production path
selection; use the relevant backend skill for kernel-level attribution and
profiling.

Never compare a Debug/Integration number with a Release number or mix profiler
overhead into the canonical timing sample.

## Testing

Tests are registered in `tests/v2/CMakeLists.txt`. Discover the current names
before choosing a regex; do not copy large generated test-name lists into this
file.

```bash
# List registered tests
ctest --test-dir build_v2_integration -N

# Run the complete configured suite
ctest --test-dir build_v2_integration --output-on-failure --parallel

# Complete Unit gate: build its CMake-owned executable inventory, then run all
# registered script and binary tests.
cmake --build build_v2_integration --parallel --target v2_unit_gate
ctest --test-dir build_v2_integration -R '^V2_Unit_' \
  --output-on-failure --parallel

# Common integration family
ctest --test-dir build_v2_integration -R '^V2_Integration_Parity_' \
  --output-on-failure --parallel

# Run one exact test after discovering its name
ctest --test-dir build_v2_integration \
  -R '^V2_Integration_StageDumpIntegrity$' --output-on-failure
```

The registered pre-commit hook builds `v2_unit_gate` and runs the complete
Unit namespace on every branch. Register the tracked hooks with
`git config --local core.hooksPath .githooks`. See [the hook guide](.githooks/README.md).
The [branch and release workflow](#branch-and-release-workflow) owns the CI
sequence: Unit/host checks plus AVX2 hardware-qualified production preflight on feature PRs,
build-only develop publication, then
the RC gate on the Xeon runner. `.github/workflows/master-pr-certification.yml`
uses `run_published_image_suite.py` for complete preflight, numerical panels,
OpenCode and benchmarks. `certify_release_candidate.py` joins their evidence;
`publish_master_release.py` authenticates it again after the RC merge. Only
that certified release path promotes the images and publishes release
high-water marks. Focused diagnostics and local image certificates cannot
satisfy the required RC checks or authorize release publication.

`scripts/ci/run_production_pipeline.py` remains an explicit standalone image
qualification tool. Its broader generation/HTTP/cross-host sequence is not the
RC release strategy. Mathematical campaigns through
`--diagnostic-mathematical-parity` remain opt-in diagnostics; the blessed
frozen-history numerical panels are mandatory in RC certification. Reviewed
generation controls remain source-pinned in `Llaminar/corpora`; never regenerate
expected tokens automatically. See `docs/production-ci.md` for local commands.
Do not add a second benchmark topology/model list or move these workloads into
pre-commit.

The separate manual `production-e2e.yml` and `production-benchmarks.yml`
workflows are optional diagnostics that consume the branch's existing GHCR
image pair. They use
`run_published_image_suite.py`, canonical typed inventory discovery and the
existing HTTP/benchmark runners. Both entire same-image E2E suites precede
either benchmark. Only complete benchmark results may update the owned README
chart block and compact JSON; this phase evidence is not full image certification.
Never substitute a rebuilt runtime for a missing published image or maintain
a workflow-local model/topology matrix. See the manual published-image section
of `docs/production-ci.md`.

For an isolated model-free gate, `scripts/ci/run_production_prerequisites.py`
delegates to the same complete Unit/preflight authority and preserves its
receipt, CTest logs and JUnit evidence. An installed-builder receipt replaces
build preparation only; it never skips tests or independently certifies an
image. See `docs/production-ci.md` for the local and installed-image invocation.

Naming conventions:

- `V2_Unit_*` must remain fast and device-free.
- `V2_Integration_*` may require models, MPI, CUDA, or ROCm.
- `V2_Perf_*` and standalone performance binaries measure economy, not just
  correctness.
- Source-policy tests are architecture gates; do not weaken their allowlists to
  make a violation disappear.

Use `tests/v2/utils/TestTensorFactory.h` for shared tensor fixtures. A new
defect needs a focused regression and, when applicable, coverage in the broader
format/backend/geometry sweep.

## Diagnostics and Parity

Runtime diagnostics are centralized in `src/v2/utils/DebugEnv.h`. Production
code reads `debugEnv()` rather than scattering `getenv()` calls. When adding or
renaming a setting, update its typed configuration, parser, tests, and any
command help together.

Stage dump and output inspection are diagnostic-only because they may copy
device data to the host or synchronize execution. Their implementation and
gate are:

- `src/v2/execution/debug/StageDumper.h`
- `src/v2/execution/debug/AsyncStageDumper.h`
- `tests/v2/integration/execution/debug/Test__StageDumpIntegrity.cpp`

Use `.agents/llaminar-testing/SKILL.md` for the testing workflow and for how to
run the **golden accuracy reference**: the multi-prompt, frozen-history
PyTorch/Hugging Face KLD panel (`.agents/llaminar-testing/references/accuracy-panels.md`,
`scripts/ci/release_accuracy_panels.py`). For model parity diagnosis, read
`tests/v2/integration/parity/README.md` and discover the exact registered
diagnostic campaigns. On token drift or suspected accuracy errors, select the
matching HF cell and use its CSVs to find the first divergent stage; do not
launch the full mathematical matrix routinely or rebaseline the failing stream.
The aggregate campaign system replaces the historical
hand-picked PyTorch parity baseline: it keeps reference generation, live-path
execution, every checkpoint comparison, CSV evidence, and the shared economy
target in one registered matrix. Before model admission, a build must pass the
complete CMake-owned `V2_Unit_*` suite and the model-free
`ProductionTestPreflight` integration label. Unchanged local diagnostic runs
reuse their canonical receipt across cells; refresh it after a build or test
inventory change, not for every cell. The driver validates receipt freshness
and completeness. Device-free regressions join the
Unit phase automatically; add a focused Integration regression to preflight
when a parity defect establishes a reusable backend lifecycle, graph,
stream/event, collective, or movement invariant. Local reports and result
directories are generated debris and must not be committed.

Optional HTTP needle and long-context diagnostics also derive from the typed
parity definitions: `ModelParityDefinition::e2e_certifiable` selects exact existing
cells and their context profiles. Build `v2_model_parity_matrices`, then use
`scripts/ci/run_model_parity_e2e.py --list` to inspect eligibility. Its non-list
run uses the Release server and the mature HTTP harness; scripts and container
jobs must never maintain a second model/topology matrix. The `e2e` metadata
also selects the blessed serving cells for OpenCode and benchmarks; its name
does not require a standalone HTTP suite in the RC gate. OpenCode owns release
HTTP coverage, while frozen-history panels own numerical acceptance.

For a debugger attached directly to `llaminar2`, pass
`--no-mpi-bootstrap`; otherwise it may attach to the MPI wrapper. Record any
manual affinity needed to reproduce a performance-sensitive problem, because
that direct launch does not reproduce the normal bootstrap environment.

## Project-Specific Implementation Conventions

These are mechanical repository conventions that complement the engineering
maxims above:

- Use `ASSERT`, `ASSERT_MSG`, `ASSERT_NOT_NULL`, and related helpers from
  `src/v2/utils/Assertions.h` for internal invariants. Return structured errors
  for recoverable user input.
- Use `VERIFY_TENSOR*` helpers from `src/v2/tensors/TensorVerification.h` when
  validating numerical tensors; do not add ad hoc NaN scans to hot paths.
- Use `OMP_WORKSHARE_REGION` and its variants from
  `src/v2/utils/OpenMPUtils.h` for kernels that must work both inside and
  outside an existing OpenMP team.
- Use the typed tensor APIs and `typed_data()` accessors. Do not infer element
  layout from an untyped pointer when the tensor type already encodes it.
- Register kernel implementations through `KernelFactory`; stages depend on
  operation interfaces, not concrete backend classes.
- GPU code must keep `V2_Unit_Static_NoDefaultStreamInGPUCode` green. A null
  stream is not an alias for the correct stream.
- Use `libfort` for substantial aligned terminal tables already following the
  repository's table style; ordinary logs should remain simple and structured.
- Keep logging levels proportional to rarity and avoid formatting or data
  materialization that changes hot-path behavior.

## Documentation Hygiene

Keep stable architecture and workflow in `AGENTS.md`, the architecture
instruction, and project skills. Put dated measurements, failures, decisions,
and next actions in a project plan or handoff under `docs/v2/projects/YYYY-MM/`.

When changing CLI names, execution modes, environment variables, or registered
tests, update the code-owned help/registration first and keep prose references
short. Do not add exhaustive tables that must be manually synchronized with
source.

Before handing off a change:

- preserve unrelated worktree changes;
- remove local reports, dumps, profiler captures, and parity-result folders;
- inspect the scoped diff;
- make sure every linked path exists;
- keep architecture claims aligned with installed production paths, not plans
  or compatibility aliases.

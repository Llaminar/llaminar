---
name: llaminar-run-and-configure
description: Run, plan, serve, benchmark, and configure Llaminar V2 across single-device, Dense TP/PP, ExpertOverlay MoE tiers, dynamic residency maintenance, MPI clusters, MTP/KV/precision policies, and HTTP /stats. Use whenever launching llaminar2, crafting or inspecting plans/configs, overriding placement/MoE/MTP policies, or running Release benchmarks.
---

# Llaminar Run, Configuration, Placement & Benchmarking Guide

This skill owns CLI/config workflows (`plan`, `serve`, `oneshot`, `benchmark`), automatic planning, explicit TP/PP/ExpertOverlay placement, dynamic MoE residency maintenance, MPI cluster launch, MTP/KV/precision runtime defaults, HTTP serving/stats, and Release benchmarking.

Canonical code-owned sources remain authoritative: `src/v2/config/CliSpec.*`, `OrchestrationConfigParser.*`, `ConfigValidator.*`, `RuntimeConfig.h`, `RoutedExpertPolicy.h`, `DeviceMoERebalancePolicyShared.h`, `MTPDepthDefaults.h`, and `llaminar2 <cmd> --help`.

## Start With Auto, Then Measure Before Overriding

Automatic planning is the default when no explicit placement is declared (`--auto` is optional). Start with the model, required context, and only actual constraints; inspect and measure installed production defaults before overriding device counts, strategies, collectives, precision, expert quotas, movement policies, or graph buckets.

```bash
./build_v2_release/llaminar2 plan --help
./build_v2_release/llaminar2 serve --help

# Direct auto serving (example restricting compute to ROCm)
./build_v2_release/llaminar2 serve \
  -m models/model.gguf --only-backends rocm -c 32768

# Inspect and save a lossless apply document for the same inference policy
./build_v2_release/llaminar2 plan \
  -m models/model.gguf --only-backends rocm -c 32768 \
  --output /tmp/llaminar-plan.json

# Apply that exact selection without rerunning auto search
./build_v2_release/llaminar2 serve --config /tmp/llaminar-plan.json
```

Key planning rules:
- Omit `--only-backends` to consider all discovered compute backends. Pass the same MTP, KV-cache, and prefix-cache settings to `plan` as to `serve`; changing capacity-affecting settings afterward requires renewed admission.
- Auto gathers the MPI cluster inventory, admits candidates via `PhysicalMemoryAuthority`, and ranks bounded prefill/generation cost estimates (not whole-model benchmarks or a promise to use every visible device). Save an apply document when comparing one fixed topology across runs.
- DeepSeek-V4 auto search compares singleton and expert-overlay placements with full-depth CUDA TP. Each TP proposal uses a single rank-local NCCL tier on distinct GPUs local to the rank’s NUMA node, whole output groups, tensor-sharded routed/shared experts and FP32 collectives. For a TP-only diagnostic use `plan --only-backends cuda --only-strategies tp --no-mtp`; omit the strategy filter for a cost-ranked comparison. Author mixed dense CUDA/CPU tiers explicitly (see `docs/v2/projects/2026-12/DEEPSEEK_V4.md`).
- For standalone CUDA LocalTP, the plan includes peer-push buffers when the original process policy, directed access and simultaneous block capacity admit the selected cohort. Compare `local_collective` on **both** CPU and GPU with the `physical_memory.owner_attestation` planned bytes. A plan quotes capacity, not instantaneous live allocation. Applying it checks the actual communicator again.
- Automatic search runs only on discovery root (`AutomaticPlanningStartup`) using one immutable inventory; runner factories are apply-only. Saved execution selection preserves discovery-rank order and process count (`MPIContextFactory::selectRanks`).
- Explicit devices/domains/tiers or an applied plan select apply mode (`--planning-mode apply`); do not combine authored placement with `--auto` or auto filters/hints. Inspect authored placement with `serve --dry-run --explain-placement`; `--validate-only` checks parsing/config only, not hardware fit or runtime capability.

Deliberate auto constraints:
- `--only-backends cpu,cuda,rocm`: restricts compute, not host control/storage.
- `--auto-device-counts cuda=2,rocm=2`: requires exact physical compute counts per named backend (`cpu` counts mean NUMA endpoints, not threads/MPI ranks); combine with `--only-backends` to exclude unlisted backends.
- `--only-strategies single,tp,pp,expert-overlay`: restricts candidate families. Do not add it merely for MoE—a homogeneous single-domain MoE candidate may be labeled `tp` while using ExpertOverlay at runtime.
- `--prefer-backend` / `--prefer-strategy`: soft tie-breakers only.
- `--plan-workload <prefill,generation>` (YAML `planning.workload`): optional positive ranking horizon fitting context; omit for initial baseline.
- `--auto-hosts all`: requires compute on every discovered physical host (default allows a host subset).

## Execution Modes and Explicit Placement

| Mode | What is distributed | Explicit CLI surface when required |
|---|---|---|
| Single device | Complete model on one compute endpoint, no inter-device collectives. | `--device cuda:0`, `rocm:0`, or `cpu:0` |
| Dense TP | Participants cooperate on each layer using tensor shards and collectives. | `--tp-devices` + `--tp-scope`, or a named TP domain |
| Dense PP | Consecutive main-layer intervals execute in ordered domains (each may use TP). | `--define-domain` + `--pp-stage` |
| ExpertOverlay | Routed experts of the same layer span one or more domains/tiers; results return to continuation (not a layer pipeline). | `--expert-tier` (preferred compact form) |

```bash
# Single GPU (or rocm:0 / cpu:0)
./build_v2_release/llaminar2 serve -m models/model.gguf --device cuda:0

# Dense TP within one rank
./build_v2_release/llaminar2 serve -m models/dense.gguf \
  --tp-scope rank_local --tp-devices rocm:0,rocm:1

# Dense PP (example for a 64-layer model; match actual GGUF main-layer count)
./build_v2_release/llaminar2 serve -m models/dense-64-layer.gguf \
  --define-domain 'early=rocm:0;scope=rank_local' \
  --define-domain 'late=rocm:1;scope=rank_local' \
  --pp-stage '0=early:0-31' --pp-stage '1=late:32-63'
```

Placement rules:
- `--device cpu` means all local NUMA endpoints (`cpu:N` selects one). Do not combine `--device` with `--tp-devices` or named domains; an optional `-tp N` must match device-list length and is not combined with named domains.
- Scopes are distinct: `rank_local` (devices in one MPI process), `node_local` (across ranks on one physical host), `global` (across selected MPI ranks/hosts).
- Native GPU TP groups use one vendor's collective; never place CUDA and ROCm in one NCCL/RCCL group—use separate domains with an admitted boundary.
- Dense PP intervals must cover main transformer layers without gaps/overlaps (trailing MTP sidecar blocks are not pipeline layers).

Image input (vision checkpoints, currently DeepSeek-V4-Flash-Vision-Exp): add `--mmproj <projector GGUF>`
(llama.cpp `mmproj` format). The server accepts OpenAI `image_url` parts with `data:` URLs; single-shot chat
(`--chat-single`) attaches local files with repeatable `--image <file>`. `--image` is rejected in every other
mode. Multi-rank placements reject image prompts. Model-specific limits are in
`docs/v2/projects/2026-12/DEEPSEEK_V4.md`.

## ExpertOverlay Tiers, Compute Policy & Dynamic Residency

All multi-device routed MoE uses one ExpertOverlay placement authority (including single-tier homogeneous deployments). Use compact tiers only when authoring placement:

```bash
# Single homogeneous tier
./build_v2_release/llaminar2 serve -m models/moe.gguf \
  --expert-tier 'accelerator=rocm:0,rocm:1;priority=0'

# GPU continuation + two-NUMA-endpoint CPU expert tier
./build_v2_release/llaminar2 serve -m models/moe.gguf \
  --expert-tier 'accelerator=cuda:0,cuda:1;priority=0' \
  --expert-tier 'capacity=cpu:0,cpu:1;priority=10'
```

Tier & capacity rules:
- Use observed device/NUMA IDs (bare `cpu` is invalid in domains/tiers). Tier names are opaque labels, never hard-coded "hot/warm/cold" roles.
- Integer priorities must be distinct: smallest selects default continuation; greatest is the derived final-coverage tier (never write `fallback=true`).
- Continuation owns the main inference path, sampler, and MTP controller; base-model and shared-expert domains default from continuation.
- Omit capacity fields (or `memory-mb=auto`) for `PhysicalMemoryAuthority` admission across weights, KV/recurrent state, workspaces, prefix storage, and movement buffers. Restrict deliberately via `;memory-mb=N` or `;max-experts-per-layer=N`; never subtract private reserves.

Separate policy axes:
- **Routed compute**: With `--auto` + dynamic maintenance, the planner chooses `tensor-sharded` whenever original weight blocks admit the rank-local GPU TP degree (a GPU TP continuation + CPU TP capacity tier each shard the experts they own). Authored domains use their declared policy (`tensor-sharded`, `apportioned` whole-expert, `replicated`).
- **Projection-split (`expert_compute=gate-up-owned-down-columns`)**: Authored homogeneous multi-GPU domains only (not CPU/heterogeneous/cross-tier/cross-rank). Keeps movable gate/up pairs with expert owners and fixes disjoint full-K down columns per participant, using reusable domain-owned TransferEngine channels (no-P2P) or NCCL/RCCL (P2P/publication). `apportioned` remains the explicit A/B control.
- **Dense continuation**: `--moe-continuation-dense-policy` (`replicated`, `tensor-parallel`, `tensor-parallel-decode-mirrored-embedding`, `prefill-tensor-parallel-decode-replicated`) affects dense/shared work only.
- **Initial order / hot cache**: `--moe-routed-expert-owner-order ordinal|random` sets initial ownership only; `--moe-hot-expert-cache` controls optional extra replicas.
- **Expanded authored syntax**: `--moe-routed-expert-domain`, `--moe-routed-expert-tier`, `--moe-routed-expert-{continuation,base-model,shared}-domain` require explicit `--moe-routed-expert-placement single-domain|tiered-overlay` (routed domains accept single/rank-local/node-local scope, not global TP).

Dynamic residency maintenance & LLEP:
- Default is `--moe-residency-maintenance dynamic` with `rebalanced` residency (`off` defaults new placements to `static-by-id`; `observe` records demand without physical moves). Prefer changing only `--moe-residency-maintenance` on a saved plan for Static vs Dynamic A/B comparisons.
- Do not silently disable maintenance to report a faster default. Measure amortized throughput over enough tokens for transfers to pay off and verify completed physical bytes and committed placement epochs.
- Current-batch LLEP is separate from durable movement: domain fields `routed_prefill_assignment` / `routed_decode_assignment` select `static-owner` or `least-loaded-resident` (grouped MTP verifier rows are decode work, not prefill; there is no `llep` value for `--moe-residency-maintenance`).

| Tuning purpose | Relevant override (defaults in `RuntimeConfig.h` / `DeviceMoERebalancePolicyShared.h`) |
|---|---|
| Histogram cadence & adaptive growth | `--moe-residency-maintenance-window`, `--moe-residency-maintenance-max-window`, `--moe-residency-maintenance-window-growth` |
| Move payoff lifetime | `--moe-migration-payoff-horizon-tokens` |
| Preallocated movement capacity | `--moe-migration-transfer-slots` |
| Background GPU submission concurrency | `--moe-migration-execution-streams` (`1..slots`) |
| Active cycles per wave | `--moe-migration-cycles-per-wave` (`1..slots`) |
| Skew & benefit thresholds | `--moe-dynamic-imbalance-threshold-permille`, `--moe-dynamic-min-improvement-permille` |

## Cluster Launch, Runtime Defaults & HTTP `/stats`

- **MPI Session Ownership**: Entrypoints enter `MPISessionOwner` with CPU-only sibling `llaminar_mpi_session` owning the descendant process tree and fresh temp/shm roots through final retirement. Never bypass MPI bootstrap (`--no-mpi-bootstrap`) for ordinary runs—it is only for direct debuggers or profiler recipes in backend tuning skills.
- **Cluster planning**: `--hostfile` and `--mpi-hostfile` name the same MPI cluster intent (binaries and models must already exist on peer hosts; node-local channels stay node-local):
  ```bash
  ./build_v2_release/llaminar2 plan -m /models/moe.gguf \
    --mpi-hostfile /cluster/hosts --only-backends rocm,cpu \
    --auto-hosts all -c 32768 --output /tmp/llaminar-cluster-plan.json
  ./build_v2_release/llaminar2 serve --config /tmp/llaminar-cluster-plan.json
  ```
- **Precision, Prefix Cache & MTP Defaults**:
  - Production model activations are FP32 only (other requests fail as unimplemented). Leave KV precision, allreduce wire precision, and expert weight format at defaults for initial auto baselines.
  - Prefix caching is enabled by default. DeepSeek-V4.1 keeps whole conversations on its cards instead of blocks in storage tiers: size it with `--prefix-cache-slots` (default 5), not with the budgets.
  - Complete GGUF MTP heads automatically enable MTP with dynamic depth (`--mtp` requires heads; `--no-mtp` explicitly disables; YAML `mtp.enabled: auto` preserves automatic intent; `--mtp-depth-policy fixed` requests fixed depth).
  - MTP verification defaults to `speculative-sampling` (which specializes greedy requests without changing depth economics); explicit `--mtp-verify-mode greedy` restricts to greedy requests only.
  - Hardware MTP profiles resolve once in `ExecutionPlanBuilder` from `execution/config/MTPDepthDefaults.h` using the continuation domain.
  - `--mtp-terminal-head-policy auto` selects `vocabulary-sharded` on CPU continuation domains and `mirrored-full-vocabulary` on CUDA/ROCm (sealed before memory admission).
  - `--mtp-sidecar-dense-policy auto` selects `tensor-parallel` on homogeneous multi-GPU `qwen4exp` (QFN) domains and `replicated-per-participant` elsewhere (sealed before memory admission; override with `tensor-parallel` or `replicated-per-participant`).
- **HTTP Serving & `/stats`**: One stable inference worker with bounded generation admission plus independent HTTP capacity for discovery and passive `GET /stats` (never probes or syncs devices). `PUT /stats` resets a typed epoch without canceling inference or clearing caches (`V2_Integration_HTTPRuntimeStats*` in preflight).

## Benchmarking

Always use a **`Release`** binary with fixed model, device/plan, prompt bytes, decode length, sampling policy, and runtime configuration. Never compare Debug/Integration against Release or mix profiler overhead into canonical timings.

```bash
# Auto production selection with backend constraint
./build_v2_release/llaminar2 benchmark \
  -m models/model.gguf --only-backends rocm \
  --prompt "A fixed prompt used for every comparison." \
  -n 256 --temperature 0 --seed 42

# Fixed saved topology for A/B comparisons
./build_v2_release/llaminar2 benchmark \
  --config /tmp/llaminar-plan.json \
  --prompt "A fixed prompt used for every comparison." \
  -n 256 --temperature 0 --seed 42
```

- Greedy sampling (`--temperature 0 --seed 42`) is **not** diagnostic kernel determinism. `--deterministic` (`LLAMINAR_DETERMINISTIC=1`) can disable optimized kernel dispatch and projection concurrency—never use it casually for benchmarks or compare it with normal production runs without stating the changed policy.
- To repeat a run, pass the report's `launch_configuration` to `benchmark --config` with a new `--benchmark-json-output`. It is the input the runner was created from (the selected layout after an automatic run). `runtime_configuration` records the resolved state and is not an input.
- `BenchmarkMode` / `BenchmarkRunner` own warmup, repeated measurement, cache clearing, prompt identity, and reporting. Use `PerfStats` to verify production path selection (including zero unexpected GPU D2H); use backend tuning skills (`.agents/*-tuning/SKILL.md`) for kernel-level profiling.

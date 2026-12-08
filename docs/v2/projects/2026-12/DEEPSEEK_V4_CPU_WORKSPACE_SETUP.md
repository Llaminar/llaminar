# One-time CPU workspace setup: which step is slow, why, what sizes it

Measurement note, milestone D3 of the ds-4 session (2026-12-08). Question: at the first cold CPU
prefill the master thread spends tens of seconds alone in `CPUGroupedMoEStorageBacking`
(`src/v2/memory/CPUGroupedMoEStorageBacking.cpp:15`) materializing eight scratch roots through
`CPUStoragePlacement::materialize` (`src/v2/memory/CPUStorageRoot.h:86`; map, NUMA first-touch
certification by `NUMAAllocator::prepareExternalReceiveRangeOnNode`, optional zero memset) while 31
workers wait. What is slow, why, and what determines the size?

**Test-model caveat:** all measurements are on the TEST model `/models/dsv4-real-first6.gguf`
(first 6 real layers + real embedding/head; **not** the released model; timings are not the released
model's), `cpu:0`, 32 threads, `taskset -c 0-31`, engine build
`cpu-fit/build-release-d98b63db1` (commit `d98b63db1`). `src/v2/memory` is unchanged between that
commit and the worktree head `3a4116124` (`git log d98b63db1..HEAD -- src/v2/memory` is empty), so
the build measures the current sources; line references cite `3a4116124`. Single timings are good
to about 10 %; all five engine runs were cold. Receipts: `ds-4/d3/{t-long8192,t-short8192,t-short1024,
t-long8192-no-rank-sampler,gdb-long8192}/` (host-local ledger). Full run dates/commands in each
`command.txt`; host state, `cpu.stat`, `/proc/vmstat`, `/proc/buddyinfo` in `before.txt`/`after.txt`;
1 Hz sampling in `sample.tsv` (cols: t, RssAnon GiB, RssFile GiB, AnonHugePages GiB, **master stime s
(proc stat field 15)** — the sampler field-16 column is cutime, meaningless, do not use).

## 1. The eight roots and their sizes (from the source)

All eight are declared by one canonical layout, `CPUGroupedMoEStorageLayout::declare`
(`src/v2/memory/CPUGroupedMoEStorageLayout.h:120-140`), materialized by the backing ctor
(`CPUGroupedMoEStorageBacking.cpp:26-33`), zero-initialized by default. With `rows` = row capacity, `top_k` = 6, `d_model` = 4096,
`expert_intermediate` = 2048, `experts` = 256 (model metadata; Q8_1Block = 36 B, 32 elems/block,
`src/v2/tensors/BlockStructures.h:85-92`), `routes = rows × top_k`:

| # | Root | Element count (formula) | Bytes at `-c 8192` (rows=8192) | Bytes at `-c 1024` (rows=1024) |
|---|---|---|---|---|
| 1 | batch (float) | rows × d_model | 134,217,728 | 16,777,216 |
| 2 | gate (float) | routes × intermediate | 402,653,184 | 50,331,648 |
| 3 | up (float) | routes × intermediate | 402,653,184 | 50,331,648 |
| 4 | output (float) | routes × d_model | 805,306,368 | 100,663,296 |
| 5 | route_outputs (float) | routes × max(d_model, intermediate) | 805,306,368 | 100,663,296 |
| 6 | router_q8 (Q8_1Block) | routes × ceil(d_model/32) = routes × 128 | 226,492,416 | 28,311,552 |
| 7 | swiglu_q8 (Q8_1Block) | routes × ceil(intermediate/32)=routes × 64 | 113,246,208 | 14,155,776 |
| 8 | kernel_router_q8 (Q8_1Block) | rows × ceil(d_model/32) = rows × 128 | 37,748,736 | 4,718,592 |
| | **total** | | **2,927,624,192 B (2.7276 GiB)** | **365,953,024 B (0.3490 GiB)** |

Rounding by `AlignedVector::requiredAllocationBytes` (`src/v2/tensors/AlignedVector.h:664-686`) is
to one page per root (allocation alignment = page size for mapped storage:
`effectiveAllocationAlignment`, :740-761), i.e. negligible. The `physicalBytes()` sum that admission
uses is the same eight terms (`CPUGroupedMoEStorageLayout.h:76-83`).

**Who chooses `rows` and whether it follows `-c`:** `rows` is NOT the prompt length and NOT a fixed
bucket — it is the maximum activation row capacity, which on CPU equals the context length `-c`:

1. `resolveActivationBufferSeqLen(max_seq_len, device)` returns `max_seq_len` for any non-GPU device
   (`src/v2/planning/ActivationBufferSizing.h:20-35`, comment: "CPU keeps the historical full-context
   arena").
2. `InferenceRunnerFactory::resolveMaximumGraphActivationRows` (`InferenceRunnerFactory.cpp:412-430`)
   turns that into `graph_config.max_activation_rows`.
3. `DeepSeekV4Graph::getResolverConfig` sizes the graph to `rows = max(resolver.seq_len,
   config_.max_activation_rows)` (`src/v2/models/deepseek4/DeepSeekV4Graph.cpp:130-146`) — at `-c`
   ≥ prompt length, exactly `-c`.
4. The MoE stage's `params_.seq_len` (= that row count) becomes
   `cpu_workspace_row_capacity_` (`MoEExpertComputeStage.cpp:726`), and
   `MoEExpertComputeStage::getWorkspaceRequirements` declares the layout with
   `workspace_rows = max({1, m, cpu_workspace_row_capacity_})`
   (`MoEExpertComputeStagePrefill.cpp:3293-3315`); the serial family is planned with
   `WorkspaceSizingHints::serial_family_max_rows = activation_seq_len × batch_size`
   (`DeviceGraphOrchestratorRebalance.cpp:1481-1497`) and merged by `planSerialFamily` with
   `max(row_capacity)` (`DeviceWorkspaceManager.cpp:412-425`), then materialized by
   `allocateSerialFamily` (`:749-762`). For these runs `batch_size = 1`, so rows = `-c` exactly
   (8192 in runs 1-2, 1024 in run 3).

Practical check of the -c dependence (already on the baseline facts):
`-c 2048` vs `-c 1024` cold prefill of the same 882-token prompt was 42-53 s vs 32-36 s
(ds-3 M2/M5, D1) — beyond the prompt's own compute, i.e. the setup follows `-c`.

**What the 8 roots are in the full envelope:** only part of the `-c`-sized first-touch. The graph
arena and KV banks (`BufferArena::allocate` → `CPUTensorStorageDeclaration::materialize`,
`src/v2/memory/BufferArena.cpp:567-575`) are also `CPUStorageRoot`-based and row-sized to `-c`.
Observed: peak RssAnon 35.53 GiB at `-c 8192` vs 24.40 GiB at `-c 1024` (same model and prompt) — a
`-c`-sized resident growth of **11.13 GiB**, of which the eight roots are 2.73 GiB and the rest
(~8.4 GiB) is the arena/KV/banks at rows=`-c`.

## 2. The three timed cold starts

All `-n 1`, each under `cpu-lock.sh timing ds-4:d3-*` (lock log entries 2026-12-08 01:52-02:37; all
rc=0; peak cgroup RSS ≤ 36.6 GiB, 60 GiB guard never fired). Engine runs within budget: 4 timed + 1
never-timed gdb run = 5 of 5.

| Run | `-c` | prompt (tokens) | run wall | prefill_ms | `-c`-sized anon growth (window) | rate | Δ throttled time | Δ compact_stall / Δ thp_fault_fallback / Δ pgfault (system-wide) |
|---|---|---|---|---|---|---|---|---|
| `t-long8192` | 8192 | 6,467 | 596 s | **242,550.8 ms** | **+22.76 GiB** in 276-353 s (77 s) | 296 MB/s | 63.6 s (10.7 %) | +10,672 / +21,983 / +76.3 M |
| `t-short8192` | 8192 | 882 | 492 s | **115,994.8 ms** | **+23.05 GiB** in 295-389 s (94 s) | 245 MB/s | 15.6 s (3.2 %) | +10,688 / +19,186 / +64.2 M |
| `t-short1024` | 1024 | 882 | 149 s | **36,635.3 ms** | ≈ +0.4 GiB (no separate burst) | — | 15.9 s (10.6 %) | +1,144 / +4,707 / +40.9 M |

Merely changing `-c` 1024 → 8192 makes the same 882-token prompt's first prefill **3.2 × slower**
(36.6 s → 116.0 s), while prompt length 882 → 6,467 at the same `-c 8192` adds ~127 s (116 → 243 s,
the prefill compute, ~0.06 s/token... i.e. the prompt's own work ≈ 20 ms/token = 127 s ✓). the materialization window is inside the first forward; the engine reports it inside prefill_ms
(`executeCacheMiss` → `ensureDeviceWorkspaceAllocated`, seen in the gdb stacks).

**User vs system time of the master (per-second `/proc/<pid>/task/<pid>/stat`, field 15 = stime):**
during the 276-353 s window of `t-long8192` the master's **system-time slope is 0.63-0.72 s per
wall second**; during the load phase it is ~0.9-1.0; during prefill compute ~0.8-0.9. The setup time
is therefore **kernel/system time** (page faults, THP attempts and compaction, NUMA policy calls),
NOT user-space memset time. The repeat receipt `t-long8192-no-rank-sampler` (same command) gives
prefill 242.6 s at 596 s, matching; its sample column is invalid (guardian pid bug, fixed after).

## 3. Split by step (never-timed gdb run `gdb-long8192`, `cpu-lock.sh heavy`, prompt-long `-c 8192`)

410 master-thread backtraces (depth 25, every 2 s from engine start; 410/410 OK, no failed attach;
never timed; attach stops the process ~0.45-1.4 s per snapshot, so its wall (~803 s) is not a
timing). Snapshot share by phase:

- **Map (mmap/mprotect/madvise policy): ~0.** `AlignedVector::allocate_raw` frames
  (`AlignedVector.h:823-871`: PROT_NONE reservation, mprotect RW, then `MADV_NOHUGEPAGE` for
  exact-node roots / `MADV_HUGEPAGE` for ≥2 MiB heap arena) never appear as the master's top frames;
  the map is microseconds per root.
- **`prepareExternalReceiveRangeOnNode` / `firstTouchPageRangeOnNode` (`NUMAAllocator.cpp:465-625`):
  26 snapshots (6 %).** The exact-node roots only: `madvise(MADV_DONTNEED)`, then per-page store under
  `ScopedThreadNodePlacement` (sched affinity + `MPOL_BIND`, :77-270), batched `move_pages` query
  (1024 pages), per-page `get_mempolicy(MPOL_F_ADDR|MPOL_F_NODE)` resolution (:528-600); parallel
  path with ≤16 extra `std::thread`s for ≥32 MiB roots.
- **Zero initialization (`std::memset` from `CPUStorageRoot.h:158-159`): 261 snapshots (64 %)** —
  198 in `BufferArena::allocate` (the `-c`-sized arena/KV banks; heap `aligned_alloc`, placement
  `local()`, `BufferArena.cpp:567-575` — pages are NOT resident, so the memset itself faults every
  page) and 63 inside the `CPUGroupedMoEStorageBacking` ctor (the 8 roots; pages were already
  touched, so this is the smaller part). The master PC is one tight libc loop (two PCs 0x91 bytes
  apart; exact libc symbol not resolvable — Ubuntu libc has no `.symtab`/debuginfo — but the
  enclosing engine frames are `CPUStoragePlacement::materialize` directly, i.e. the memset call).
- Weight preparation (other threads): 9 snapshots; prefill compute: 95; unclassified/startup: 19.

Coarse split by phase: the arena/KV materialization is ~75 % of the master's setup stack time, the
eight-root backing ~25 % (the published ds-3 M6 "about 54 s in the backing ctor" is on the same
machinery; the gdb run's stretched window is not a timing).

## 4. Answer: which step is slow and why

**The slow step is the physical (first) touch of the freshly declared `-c`-sized pages, and it is
slow because the kernel does the work on the fault path:**
- The bulk (arena/KV at rows=`-c`, ~8-9 GiB at 8192) is `aligned_alloc`-style heap storage whose
  pages become resident only inside the zero `memset`. With `transparent_hugepage=[always]` and
  `defrag=madvise` on this host, **every 2 MiB of first touch attempts a huge page, and under node-0
  fragmentation most attempts stall in compaction and fall back**: per run at `-c 8192` the
  system-wide deltas were compact_stall +10,672 (all but ≤3 failed), thp_fault_fallback +21,983,
  while at `-c 1024` they were +1,144 / +4,707 — the same load phase, the difference is the `-c`-sized
  materialization, and the stall count scales with `-c` (≈8× rows ⇒ ≈9× stalls). A stalled
  compaction attempt costs milliseconds; 10k of them dominate the ~77-94 s window.
- The eight exact-node roots (2.73 GiB at 8192) additionally pay the per-page certification
  (one store per page + batched `move_pages` + per-page `get_mempolicy`/gup resolution,
  ~714,752 pages at rows=8192) — the second measured cost, ~6 % of master samples, and with up to 16
  extra `std::thread`s while the 31 OpenMP workers wait (the OpenMP team is not used because the
  touched pages belong to the first-touch specialization, not a parallel region).
- The master is thus in kernel/syscall work (stime slope 0.63-0.72 during the window) or waiting on
  its helper threads; the map step is negligible and the pure `memset` part (user) is small.

**What was not determined:** the exact libc function owning the dominant PC (stripped libc; no
`perf` counter run on this path; no more engine runs within the 5-run budget). The third observed
libc group (12+2 snapshots at a second PC, 0x104be7 lower) is consistent with a second syscall
path (madvise/mmap wrappers) but is not named.

## 5. Once per process, per context or per request?

**Once per process, sized per context.** The arena and the workspace family are allocated at first
use (graph init / first `executeCacheMiss`) and retained for the process's graph cache: within the
same process the decode loop does not re-materialize (D1: the `-n 256` runs' decode stages show no
setup cost and the cgroup RSS plateaus during decode), and the second benchmark iteration of a run
is not re-attempted (warm-up disabled; the retained primary block is reused,
`WorkspaceAllocator.cpp:1285-1315`). The size follows the process's `-c` (`max_activation_rows`);
a different context needs a different (new) process, not a per-request payment. Not measured:
two forwards with different `-c` in one process, and prefixed-cache/continuation reuse.

## 6. ONE proposal

**Declare the `-c`-sized CPU arena/workspace mappings `MADV_NOHUGEPAGE` before first touch — as the
exact-node roots already do (`AlignedVector.h:855-865`) — instead of letting THP=always
attempt a 2 MiB huge page for each 4 K first-touch over the arena's `aligned_alloc` storage.**
Expected gain: the stalled-compaction THP attempts and their fallbacks are the measured dominant
term (compact_stall 10,672 / thp_fault_fallback 21,983 at `-c 8192` ≈ 30-90 s of the ~77-94 s window
on this host); with base pages the touch becomes ordinary 4 K faults and the setup should approach
the cost of the per-page certification alone (single-digit seconds at `-c 8192` by the measured
per-page rates). Risk: 4 K pages instead of THP for buffers the kernels later stream (TLB pressure;
the arena is streaming and mostly never TLB-hot at 4 K granularity, but this is not measured);
plus the numerics are unaffected (same bytes, same arithmetic order) so byte-exactness by
`memcmp`/`check-exact.sh` is expected, not yet proven. (A parallel variant over the waiting 31-worker team was considered and rejected here: the kernel
fault path serializes on `mmap_lock`, so its gain is bounded; it remains unmeasured.)

## 7. What was not measured

No `perf` counters on the setup path (kernel-time attribution is by the master's stime slope plus
system-wide vmstat; per-thread stime of the 16 helper threads and the OpenMP workers was not
sampled). No user/system split for the 8 roots alone (gdb run is stack-only; timed windows mix arena and
backing). No 43-layer/real-model run (cannot be admitted on node 0). No
`-c` sweep beyond 1024/2048/8192, no 16/24-thread run, no second context in one process, no
warm-starts (only the D1 `-n 256` decode loop shows reuse indirectly). No verification that the `compact_stall` deltas are entirely ours — `/proc/vmstat` is pod-wide and
ds-3's concurrent build may have contributed; the per-process stime slope is the process-specific
evidence. The gdb run's wall is not a timing (attach stops), and the M6 54-s backing figure is a
different-run census estimate, not re-measured here. The libc function behind the dominant PC was
not determined.

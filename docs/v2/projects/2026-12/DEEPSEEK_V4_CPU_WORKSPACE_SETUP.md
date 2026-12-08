# One-time CPU workspace setup: the engine's own huge-page request is the cause

Correction note, milestone D3b (2026-12-08). This file replaces the D3 reading (`DEEPSEEK_V4_CPU_WORKSPACE_SETUP.md`, same file): the D3 measurements are accepted, the reading was not (ds-perf review, `ds-4/d3/review-ds-perf/README.txt`). No source changed: the cause was confirmed by a counting `LD_PRELOAD` shim over `madvise()` that turns only `MADV_HUGEPAGE` into a no-op ("drop") or counts and passes it through ("pass"); the two arms differ only in that mode (arm scripts diff = one line). Build `cpu-fit/build-release-d98b63db1` (commit `d98b63db1`; `src/v2/memory` and `src/v2/tensors/AlignedVector.h` unchanged since; worktree head `27a634217` — line refs cite it). Receipts (host-local): `ds-4/d3b/` (`ab-p-long`, `ab-p-short`, `ab-d-short`, `exact-drop`, shim source/scripts). Six-layer TEST model `dsv4-real-first6.gguf`, `cpu:0`, 32 threads, `taskset -c 0-31`, `-n 1`/`-n 256`, `--no-mtp --no-prefix-cache --temperature 0 --seed 42`. Everything is a 6-layer TEST-model result on one shared host, good to about 10 %.

**Test-model caveat (read first):** all measurements are on the 6-layer test model built from the released GGUF by `scripts/deepseek4/slice_gguf_layers.py` (24,379,339,840 bytes, SHA-256 `9f1959f55ad070d5659a6e98edad359d51767b237fc5a58d9a92549a4da1bbb6`; first 6 real layers + real embedding/head; **not** the released model; its logits and timings are not the released model's). Single-timing precision about 10 %; every timed run carries the cgroup throttling counters (see §3).

## 1. What the D3 note got wrong (corrected labels and timeline)

- The column called `mstate_user_s` in the D3 `sample.tsv` was `/proc` stat **field 15 = SYSTEM time** (field 16 `cutime` was recorded as "sys"). Field 14 (user) was never sampled in D3. In D3b both are sampled and labelled; the D3b sampler reads `/proc/<pid>/stat`, whose fields 14/15/10 are the **process totals** (verified: a 4-thread 3 s probe reports 11.96 s).
- The "+23 GiB burst" of the D3 note is **the weight preparation** — it is the same at `-c 1024` and `-c 8192`; it is not the context-sized window.
- The context-sized cost is the phase **before the weights**: master in kernel time, stack `BufferArena::allocate` during graph construction. In D3b the phases come from the engine log (first log timestamp → `Running 1 benchmark iterations` = "setup"; `result.json` `timing_ms.prefill` = "first prefill"; `decode_windows` = "decode").
- `/proc/vmstat` is **host-wide** (all tenants of the node), never per-process proof. It is context here; the per-process evidence is the utime/stime/minflt sampling and the shim call log.

## 2. Corrected timeline and the cause mechanism

Per-run raw phases (wall from the arm script; setup from log timestamps; prefill/decode from `result.json`):

| Comparison | run | arm | wall (s) | setup (s) | prefill (s) | decode (s) | proc utime (s) | proc stime (s) | minflt (M) | peak AnonHP (GiB) | compact_stall Δ (host-wide) | o9 blocks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P-long `-c 8192`, prompt 6,467 tok, `-n 1` | r1-1-A | A | 804.0 | 562.2 | 237.6 | — | 6193 | 615 | 43.6 | 0.146 | +10 663 | 60→63 |
| | r1-4-A | A | 619.7 | 369.3 | 246.9 | — | 6179 | 447 | 45.3 | 0.152 | +10 664 | 65→68 |
| | r1-2-B | B | 234.0 | 74.3 | 156.4 | — | 6059 | 80.0 | 45.6 | 0.144 | +0 | 62→64 |
| | r1-3-B | B | 235.2 | 74.3 | 158.1 | — | 6088 | 79.1 | 45.2 | 0.148 | +0 | 64→65 |
| | warmup-A/B | A/B | 614.2/230.9 | 367.7/72.9 | 242.3/154.2 | — | 6189/6053 | 437/79.5 | 44.0/45.3 | 0.143/0.143 | +10 674/+0 | 62→62/62→63 |
| P-short `-c 1024`, prompt 882 tok, `-n 1` | r1-1-A | A | 142.4 | 99.8 | 39.1 | — | 2377 | 106 | 33.0 | 0.156 | +1 144 | 69→69 |
| | r1-4-A | A | 145.1 | 105.6 | 37.4 | — | 2370 | 110 | 32.7 | 0.158 | +1 144 | 65→70 |
| | r1-2-B | B | 90.7 | 68.3 | 19.4 | — | 2334 | 60.8 | 33.2 | 0.156 | +0 | 69→69 |
| | r1-3-B | B | 95.2 | 69.8 | 22.4 | — | 2409 | 61.5 | 33.0 | 0.154 | +0 | 69→68 |
| D-short `-c 2048`, prompt 882 tok, `-n 256` | r1-1-A | A | 217.7 | 134.4 | 54.2 | 25.50 | 3194 | 155 | 34.8 | 0.164 | +2 466 | 72→73 |
| | r1-4-A | A | 204.3 | 129.5 | 46.8 | 24.99 | 3155 | 143 | 34.2 | 0.162 | +2 464 | 73→72 |
| | r1-2-B | B | 114.1 | 69.0 | 19.8 | 22.29 | 3022 | 66.0 | 35.3 | 0.164 | +0 | 71→69 |
| | r1-3-B | B | 118.5 | 67.5 | 22.5 | 25.23 | 3122 | 61.1 | 33.6 | 0.164 | +0 | 69→70 |

THP policy in force: `transparent_hugepage/enabled = [always] madvise never`, `defrag = always defer defer+madvise [madvise] never`, `khugepaged/defrag = 1` — read, never touched. Node 0 had 60–73 free order-9 (2 MiB) blocks (120–146 MiB) during D3b, and 0 at the review probe: almost no free 2 MiB blocks in any run, against 11 GiB requested by the anonymous arena. Whether the request helps when free 2 MiB blocks are plentiful stays in the unknowns (§6).

**Mechanism:** the engine itself calls `madvise(MADV_HUGEPAGE)` for every non-exact-node anonymous allocation of ≥ 2 MiB (`src/v2/tensors/AlignedVector.h:878`) and at six further sites (inventory §3). With `defrag=madvise` exactly that request makes each first-touch fault of those mappings enter **direct compaction**: host-wide `compact_stall` Δ (+10 664 at `-c 8192`, +1 144 at `-c 1024`, +2 464 at `-c 2048`) all but vanish to **+0** when the advice is dropped, while the byte count, the minor-fault count (≈45 M at `-c 8192` in both arms) and the peak AnonHugePages (≈0.14–0.16 GiB in both arms — production pays the stall and gets no huge pages either) stay the same. The **setup** phase loses 295 s at `-c 8192` (369→74 s), 31 s at `-c 1024`, 62 s at `-c 2048`, i.e. ~37–44 MB/s of anonymous arena materialization (11.02 GiB at `-c 8192`, 1.38 GiB at `-c 1024` per the shim byte counts) that spent the time stalled in kernel compaction; the first prefill that follows loses 86 s (`-c 8192`) / 17 s (`-c 1024`) too, because part of the arena/workspace first touch happens inside the first forward. The cost is SYSTEM time (process stime Δ ≈ 534 s at `-c 8192`, 45 s at `-c 1024`, 85 s at `-c 2048`); the user-time Δ is ≈130 s at `-c 8192` and ≈0 at `-c 1024`. The shim tests **"no hint"**, which is **not** `MADV_NOHUGEPAGE`: under THP `always` such pages may still become huge without direct compaction; under THP `madvise` they never would.

## 3. The three verdicts (fixed ab-run rule, A = production, B = request dropped)

METRIC is `prefill_ms` (P-*) or `decode_latency_ms.mean` (D-short):

| Comparison | A values (ms) | A median | B values (ms) | B median | spread A/B | band | speed-up | verdict |
|---|---|---|---|---|---|---|---|---|
| P-long (`-c 8192`, long prompt, `-n 1`) | 237 636 / 246 906 | 242 271 | 156 405 / 158 120 | 157 263 | 3.8 % / 1.1 % | 10.0 % | 1.541× | **B FASTER** |
| P-short (`-c 1024`, short prompt, `-n 1`) | 39 072 / 37 375 | 38 224 | 19 449 / 22 416 | 20 932 | 4.4 % / 14.2 % | 14.2 % | 1.826× | **B FASTER** |
| D-short (`-c 2048`, short prompt, `-n 256`) | 99.6 / 97.6 | 98.61 | 87.1 / 98.6 | 92.81 | 2.0 % / 12.4 % | 12.4 % | 1.062× | **NO MEASURABLE DIFFERENCE** |

**All measured runs of all three comparisons are throttling-flagged** (pod-scope cgroup `throttled_time` deltas > 2 % of run wall; per-run values in the `run.json` receipts; e.g. P-long r1-1-A 384.6 s, r1-2-B 72.9 s, r1-3-B 78.7 s, r1-4-A 80.2 s — the counters are pod-scope, so co-tenant builds count too). The verdicts are reported as computed; the spread and the phase table are the raw evidence. First token identical across arms within each comparison (32974 short, 50845 long).

**Exactness (drop shim in the environment): EXACT.** `ab/check-exact.sh` against the pinned 2026-12-07 baseline: observer exit 0, `complete/native_retired/reset_byte_equal` all true, `archive-a15`, `archive-b33`, `needle-127` `cmp` equal — the engine's output bytes are unchanged when the advice is dropped (page size cannot change arithmetic; shown anyway).

**Per-site attribution (addendum requirement):** the shim logs every intercepted call (return address, resolved by `dladdr`/`addr2line` to file offset and symbol; start address and length). All calls came from `libllaminar2_core.so` at four return addresses; per-arm call/byte counts were identical A vs B (same requests, one advice kept/dropped):

| Site (VMA offset at `d98b63db1`) | Source | Covers | CPU-only reached? | calls / bytes `-c 8192` | calls / bytes `-c 1024` |
|---|---|---|---|---|---|
| `AlignedVector<float>::allocate_raw` +0xae | `AlignedVector.h:878` | anonymous float arena + float workspace roots (batch/gate/up/output/route_outputs) | yes | 36 / 11 015 110 656 | 31 / 1 378 697 216 |
| `AlignedVector<int>::allocate_raw` +0x1f2 | `AlignedVector.h:878` | integer workspace roots | yes | 2 / 19 247 104 | 1 / 2 097 152 |
| `PhysicalMemoryPlanBuilder::add` +0x7db | Q8 roots materialization in `CPUGroupedMoEStorageLayout` | router_q8/swiglu_q8/kernel_router_q8 | yes | 3 / 377 487 360 | 3 / 47 185 920 |
| `MmapRegion::create` +0x31b | `MmapRegion.h:671,693` | the 24.38 GB model file mapping | yes | 1 / 24 379 339 840 | 1 / 24 379 339 840 |
| `ImmutableRowTable.cpp:389` | RAM row table (≥ 4 MiB) | vocabulary/row table | **no** (default SSD memory-mapped backing) | 0 | 0 |
| `TransferEngine.cpp:2448` | mapped-host transfer staging | device-to-host copies | **no** (no GPU rank) | 0 | 0 |
| `MoEOverlayNodeLocalDeviceControllerFabric.cpp:1132` | shared-memory overlay fabric | multi-rank MoE overlay | **no** (single CPU rank) | 0 | 0 |

The `PhysicalMemoryPlanBuilder::add` row's source line is **not resolved** (addr2line gives the function, not a line: the build has symbols but no line tables; the three calls' byte totals equal exactly the Q8 root formulas; whether an `AlignedVector<Q8_1Block>::allocate_raw` instance is inlined there cannot be shown from the binaries). Per-site **bytes** are known; per-site **time** is not (the shim drops the advice globally and the counters are per-run), so the finding is **"the huge-page advice"**, not one site; the anonymous sites (`AlignedVector` and the Q8 materialization) are the ones whose fault path the evidence directly implicates, and the file-mapping site is expected inert for a regular file (file-backed THP does not apply) — not separately attributed.

## 4. What this means for the earlier notes

The cold prefill and one-time-setup figures of the CPU-baseline, attribution, dense-kernel and decode notes were taken on this affected pod with the advice in force: they are **confounded on the affected pod**, not invalid — they remain what was measured here. Named (not edited, per the milestone rules): `DEEPSEEK_V4_CPU_SHORT_MODEL_BASELINE.md`, `DEEPSEEK_V4_CPU_SHORT_MODEL_PREFILL_ATTRIBUTION.md` (ds-3), `DEEPSEEK_V4_CPU_DENSE_PREFILL_KERNEL.md` (ds-3), `DEEPSEEK_V4_CPU_SHORT_MODEL_DECODE_ATTRIBUTION.md` (D1). Steady decode shows no measurable difference (1.06× inside a 12.4 % band, D-short) and the D1 decode stage table is not touched by this. The D3 note's own size table, root formulas and capacity rule (`rows = -c` on CPU) were accepted and stay as published.

## 5. Options for the owner (none chosen; nothing implemented)

- **A. Do not request huge pages for these anonymous roots on CPU** (drop/guard the advice at the `AlignedVector`/Q8 materialization sites on the CPU path). Matches the measured result: setup 369→74 s at `-c 8192`, stall counters 10.7k→0, bytes and exactness unchanged. Risk: on hosts with plentiful migratable 2 MiB blocks, or with a different `defrag`, the request may help (TLB); unmeasured. Not `MADV_NOHUGEPAGE` (which also blocks khugepaged collapse; under THP `madvise` the two differ). A host-or-context-wide default is the owner's decision.
- **B. Request only where a measurement shows a gain** (typed site policy + a measurement gate). Risk: biggest measuring burden; needs a definition of "measured" before rollout.
- **C. Typed host policy** (an explicit CPU page-policy setting through admission/config, validated and scoped). Risk: new configuration surface; the default that spans hosts, NUMA and GPU allocations is the owner's decision.

All options keep unchanged: the exact-node binding and its `MADV_NOHUGEPAGE` (`AlignedVector.h:845-857`), the page-registration boundaries (`src/v2/memory/HostRegistrationPageRange.h:102`) and the `PhysicalMemoryAuthority` ledger.

## 6. What is not known — and what was not measured

- Other hosts; hosts with plentiful free huge pages (where the request may help); GPU and mixed lanes (`TransferEngine`, fabric sites); the real 43-layer model; `MADV_NOHUGEPAGE` vs no-hint (not tested; the shim only drops the advice).
- Master-thread-only user/system per arm were **not** recorded in D3b (the sampler recorded process totals of fields 14/15/10, verified aggregate); the D3 receipts' field-15 (master system time) is usable and consistent with the reviewer's 284 s / 45 s split; master user time was never sampled in either milestone.
- No time attribution per shim site; no `perf` counters on the kernel path; no repeat on a quiet pod (all runs throttling-flagged); the D3 gdb run's wall is not a timing.

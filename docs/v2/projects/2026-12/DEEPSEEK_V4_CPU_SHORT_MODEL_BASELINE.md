# DeepSeek-V4 CPU short-model baseline

Status 2026-12-07, ds-3 session on the PCAI pod (CPU only, no GPU). One clean
baseline of the 6-layer DeepSeek-V4 TEST model at repository commit
`bd0ddab02` (branch `feat/deepseek-v4-flash-vision`, PR #71).

**The subject is a TEST model, not the released model.** It is
`dsv4-real-first6.gguf` (24,379,339,840 bytes, SHA-256
`9f1959f55ad070d5659a6e98edad359d51767b237fc5a58d9a92549a4da1bbb6`): the
first 6 real main layers of DeepSeek-V4-Flash-Vision-Exp-UD-Q8_K_XL plus the
real embedding and head, cut from the real file by the host-local
`cpu-fit/slice-gguf-layers.py`; the repository layer-slice tool published in
M1 (`scripts/deepseek4/slice_gguf_layers.py`, commit `bd0ddab02`) produces
byte-identical output (M1 acceptance b). Its logits are **not** the released
model's, because the output head follows layer 5 instead of the final layer. Never present results on it as
real-model accuracy.

## 1. What was built

CPU-only Release build at the branch tip, by
`cpu-fit/build-cpu-release.sh` into `cpu-fit/build-release-bd0ddab02`
(HAVE_CUDA=OFF, HAVE_ROCM=OFF, `-DLLAMINAR_CPU_ISA=AVX512`, ccache, Ninja,
`-j 32`), then target `llaminar_model_kld_canary` in the same tree. Build
window 2026-12-07 15:11:02Z–15:13:35Z.

| Binary | SHA-256 |
|---|---|
| `llaminar2` | `59e69190f4ef7cb38a70c33e48bb0694353c650299406ecd04635f5c4f691cbb` |
| `llaminar_model_kld_canary` | `6717fa85c6122c84f60a9d0ce1d837c2ac7b19b59e2cda3d4624146334e5be45` |
| `libllaminar2_core.so` | `171d2983c59f7b0a5f662a812f2eb22f5ba14f1d3c48b3eb82c12c319e11f9cb` |
| `llaminar_mpi_session` | `5d83a8076cc5c1a8065b52d7080e6f18cdf17257f628052ca5eae6bdd5edccf2` |

## 2. Reference observation (PyTorch, 10 panel rows)

Descriptor `cpu-fit/short6-parity/workload.json` used in place (private token
IDs, never copied or printed), commands from `scripts/ci/deepseek4_frozen_panel.py`:

```
taskset -c 0-31 <torch python 2.11.0+cu128> -B scripts/ci/deepseek4_frozen_panel.py \
  collect --execution incremental-cached --threads 4 <workload> ds-3/m2/reference
```

Receipt `ds-3/m2/reference/reference.json`: schema
`llaminar.deepseek4-frozen-reference.v1`, `complete=true`,
`native_retired=true`, `reference_execution=incremental_cached`, `threads=4`,
`torch_version=2.11.0+cu128`, `descriptor_sha256=420cf5a0…5dfb5b`.
Three banks: `archive-a15.f32` (3 rows: prefill + decode 0..1),
`archive-b33.f32` (3 rows), `needle-127.f32` (4 rows: prefill + decode 0..2) —
10 rows, vocabulary 129,280.

**Byte-comparison with `cpu-fit/short6-parity/reference/` (2026-12-06 run):
EQUAL for all three `.f32` files** (same SHA-256s:
`80b4b84e…268ec`, `53ace4d5…61237`, `0a1046e8…42f7`). The reference is
byte-reproducible.

## 3. Engine observation

```
llaminar_model_kld_canary --workload <workload> --output ds-3/m2/engine -- \
  -m cpu-fit/short-model/dsv4-real-first6.gguf --device cpu:0 -c 1024 \
  --threads 32 --no-mtp --no-prefix-cache
```

with the `run-cpu-fit.sh` environment (`PATH`, `LD_LIBRARY_PATH`,
`LLAMINAR_MPI_PROCESS_IDENTITY=proc-directory`, `CUDA_VISIBLE_DEVICES=`,
`taskset -c 0-31`). Receipt `ds-3/m2/engine/logits.json`: schema
`llaminar.deepseek4-frozen-observation.v1`, `complete=true`,
`native_retired=true`, **`reset_byte_equal=true`** (independent reset replay
of `archive-a15` is byte-identical). Same three banks, 10 rows.

**Byte-comparison with `cpu-fit/short6-parity/engine/` (2026-12-06 run, commit
`fc305607f`): EQUAL for all three `.f32` files.**

## 4. Per-row comparison (engine vs reference)

Host-local `ds-3/m2/compare.py` imports `scripts/ci/full_vocabulary_metrics.py`
unchanged; output `ds-3/m2/comparison.json`. KL in nats (FP64), total
variation, same top token, top-5 overlap, reference top-1/top-2 logit margin.

| Row | KL | TV | Same top-1 | Top-5 overlap | Reference margin |
|---|---|---|---|---|---|
| archive-a15:prefill | 5.51e-3 | 3.89e-2 | no | 0.80 | 0.0148 |
| archive-a15:decode:0 | 1.37e-6 | 2.56e-4 | yes | 1.00 | 2.887 |
| archive-a15:decode:1 | 4.34e-5 | 3.99e-3 | yes | 1.00 | 1.847 |
| archive-b33:prefill | 1.11e-5 | 1.93e-3 | yes | 1.00 | 1.345 |
| archive-b33:decode:0 | 7.34e-4 | 1.65e-2 | yes | 1.00 | 1.483 |
| archive-b33:decode:1 | 1.55e-6 | 2.62e-4 | yes | 1.00 | 3.952 |
| needle-127:prefill | 2.68e-4 | 1.05e-2 | yes | 1.00 | 0.937 |
| needle-127:decode:0 | 3.16e-5 | 1.60e-3 | yes | 1.00 | 4.448 |
| needle-127:decode:1 | 1.41e-3 | 2.38e-2 | yes | 1.00 | 1.055 |
| needle-127:decode:2 | 9.15e-7 | 1.39e-4 | yes | 1.00 | 4.442 |

**No pass/fail claim: no accuracy limits exist for this test model.** KL
5e-7–5.5e-3 nats; 9 of 10 rows agree on the top token (the
archive-a15 prefill row disagrees and has the largest KL). This matches the
2026-12-06 first results.

## 5. Prefill timing

Public prompts built from repository text (README.md, repeated and cut on a
sentence boundary; no private token IDs): `ds-3/m2/prompt-short.txt`
(3,404 bytes) and `prompt-long.txt` (25,947 bytes). Runner
`ds-3/m2/run-benchmark.sh` (modelled on `cpu-fit/run-cpu-fit.sh`, that file
not edited): `llaminar2 benchmark --device cpu:0 --threads 32
--no-mtp --no-prefix-cache --temperature 0 --seed 42 -n 8`,
short prompt `-c 1024`, long `-c 8192`, no warm-up iteration, one measured
iteration, one run at a time. Before each run: node-0 MemFree, the node-0
zone-Normal order-9 (2 MiB blocks) buddyinfo count, and loadavg where the
sample was recorded.

| Run | Prompt tokens | Prefill ms | Decode tok/s | MemFree before (GiB) | 2 MiB blocks | loadavg 1 min | Peak RSS (GiB) |
|---|---|---|---|---|---|---|---|
| short run 1 | 882 | 35,711.5 | 11.76 | 75.98 | 17 | n/a | 25.24 |
| short run 2 | 882 | 32,046.5 | 13.41 | 78.94 | 22 | n/a | 25.26 |
| long run 1 | 6,467 | 206,849.2 | 9.37 | 81.04 | 65 | 26.83 | 36.38 |
| long run 2 | 6,467 | 223,883.6 | 9.67 | 91.72 | 139 | 36.73 | 36.37 |

Host state: cgroup limit 200 GiB; node-0 MemFree 75.98–91.72 GiB before the
runs; node-0 allowed only (`Mems_allowed_list: 0`); 2 MiB blocks never below
17; no allocation probes, cache drops or host tuning were used. The pod
hosts sibling sessions (`ps` shows other live `pi`/`herdr` processes; host
1-minute load was 26.8 before the faster long run, 36.7 before the slower
one, and above 28 between runs); `NUMPY_MADVISE_HUGEPAGE=0` was set for all
Python and the buddyinfo 2 MiB count was recorded with every timing. The
6-layer engine run peaks are 25.2–36.4 GiB RSS, under the 60 GiB limit;
kernel page cache of the 22.7 GB model file (~48 GiB baseline, reclaimable)
raised the cgroup *usage* readings to 63.8–83.1 GiB, which is not process
memory.

**Repeat spread: short 10.8 %, long 7.9 %** (of the pair mean: 33,879 ms and
215,366 ms) — outside the 5 % target. Per the roadmap, the runs were not
repeated to chase the target. Likely reason: the pod is shared and sibling
sessions were active (the slower long repeat ran with loadavg 36.73 vs 26.83
for the faster one; host load exceeded 28 at times during the runs). The
short runs' loadavg was not captured (sampler gained it afterwards), but the
same shared-host conditions apply. The two runs per prompt used the identical
prompt file, so this is run-to-run host noise, not a prompt difference. Where
useful, treat each prefill number as one noisy sample.

## 6. What these numbers cannot be used for

- **Not real-model accuracy.** The model is a test slice; logits differ from
  the released model, and the 9/10 top-token agreement has no limit and no
  release meaning.
- No release gate, no benchmark against other engines or machines, no
  LLM-perf-style claim. These are single-host samples on a shared pod with
  concurrent sibling activity; they are not clean isolation numbers.
- No relative engine-vs-reference accuracy verdict: no accuracy limits exist
  for this model, and byte-equality with yesterday is measurement only.
- No MTP or prefix-cache performance claim (both disabled by design), no
  long-context (64K) claim, no serving/throughput claim, no multi-request or
  concurrent-request claim.
- No CPU-kernel attribution: no `perf`, no tuning claim.

## 7. What was not run

- Nothing beyond M2. No M3 (chunk-size invariance), M4, M5.
- No full `ctest` on this pod (same as M1); the M2 work used direct runs of
  published scripts and binaries only.
- No real 43-layer model (it cannot be admitted on node 0), no GPU, no
  serving, no MPI cluster.
- No layer-major reference execution (only the canonical
  `incremental-cached`), no warm-up iterations, no third repeat of any prompt.
- No profiling, no host tuning, no cache drops, no allocation probes.
- No accuracy pass/fail gates (nothing to gate against).

Receipts: `ds-3/m2/` (`build-hashes.txt`, `reference/`, `reference.log`,
`reference-memory.tsv`, `engine/`, `engine.log`, `engine-memory.tsv`,
`compare.py`, `comparison.json`, `prompt-*.txt`, `run-benchmark.sh`,
`timing-short-1/`, `timing-short-2/`, `timing-long-1/`, `timing-long-2/`).

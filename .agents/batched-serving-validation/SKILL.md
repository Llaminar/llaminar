---
name: batched-serving-validation
description: Run and evaluate canonical vLLM-equivalent continuous-batched serving performance, >=384-token MTP/no-MTP exact token-ID parity, batch scaling, late mid-batch admission, early client dropout, multi-seat tool-calling & prefix-cache efficiency (including merged tool-step continuity), and live multi-session OpenCode coding-agent stress across Llaminar V2 and external OpenAI/vLLM baselines. Use whenever validating serving changes, comparing Llaminar vs vLLM, benchmarking batched throughput/TTFT/ITL/TPOT/E2EL/goodput, verifying MTP parity over long generations, testing tool-calling prefix cache reuse across seats, or onboarding a model/backend to paged serving.
---

# Llaminar Batched Serving Benchmark & Validation

## Purpose

Use this skill to validate and benchmark **any** Llaminar V2 model and serving backend (CUDA, ROCm, CPU; single-device, TP, PP, or hybrid GPU+CPU; embedded MTP or external DSpark/NextN drafter) through the live `llaminar2 serve` HTTP/SSE server using the canonical harness:

- [scripts/benchmarks/batched_serving_benchmark.py](../../scripts/benchmarks/batched_serving_benchmark.py)

Always run canonical performance and parity certification against a **`Release`** build (`build_v2_release/llaminar2`), never a `Debug` binary.

## Mandatory Validation Gates

A batched serving change or model/backend onboarding passes only when all five core suites (`--suites all`) pass with zero failures; for full real-agent stability certification (recommended before release or major serving changes), run `--suites full` (or add `--include-opencode` / `--suites opencode_stress`) to include Suite 6:

1. **Full `>= 384`-Token Exact Token-ID Parity (`parity`)**
   - Uses `return_token_ids: true` and `return_runtime_summary: true` on `/v1/chat/completions` so raw runner token IDs are compared directly (never relying on lossy text re-tokenization).
   - Verifies **100% exact token-ID equality** across `>= 384` generated tokens (default `--parity-tokens 384`; refuses `< 384` unless `--allow-short-parity` is explicitly passed for quick smoke tests):
     - Solo (`B = 1`) no-MTP vs batched (`B = 2, 4, 8, ...`) no-MTP (**batch invariance**).
     - Solo (`B = 1`) MTP vs solo no-MTP (**M=1 speculative equivalence**).
     - Batched (`B = 2, 4, 8, ...`) MTP vs solo no-MTP (**continuous-batched speculative equivalence**).
   - Covers **both** greedy (`temperature = 0`) and seeded stochastic (`temperature = 0.7, top_p = 0.95, seed = fixed`) sampling, and asserts every parity prompt actually generated `>= 384` tokens (preventing early-EOS false passes).

2. **Batch Scaling & vLLM-Equivalent Serving Metrics (`scaling`)**
   - Sweeps concurrent cold SSE requests across `--batch-sizes` (e.g., `1,2,4,8` or `1,2,4,8,16`) for both `--no-mtp` and MTP/speculative lanes sequentially (no VRAM or compute contention).
   - Emits exact **`vllm bench serve` / `benchmark_serving.py`-equivalent metrics** so Llaminar and vLLM JSON reports compare apples-to-apples:
     - Request throughput (`req/s`), input/output/total token throughput (`tok/s`), steady-state aggregate decode throughput (`tok/s`) & scaling factor vs `B = 1`, per-client decode throughput (`tok/s/req`), and `prefix_cache_hit_rate` (`cached_tokens / input_tokens`)
     - **TTFT**, **TPOT**, **ITL**, and **E2EL** (`mean`, `median`/`p50`, `p90`, `p95`, `p99`, `max`, `std` in ms)
     - **Goodput** (`goodput_req_s` and `goodput_ratio` matching vLLM `--goodput ttft:X tpot:Y e2el:Z` via `--slo-ttft-ms`, `--slo-tpot-ms`, `--slo-e2el-ms`)
     - **MTP speedup vs no-MTP** at every batch size `B`, normalized server telemetry deltas (auto-detecting Llaminar `/stats` or vLLM Prometheus `/metrics`), runtime startup cost-curve calibration log, and auto-detected GPU telemetry (`nvidia-smi` / `rocm-smi`).
   - Add `--include-prefix-cache` to also measure a warm shared-prefix wave.

3. **Dynamic Late Admission (`late_admission`)**
   - Injects new streaming clients mid-flight while an active base batch is decoding.
   - Verifies **non-blocking admission** (`late.first_tok_t < max(base.finish_t)`), measures late TTFT and base-batch prefill-induced ITL transition jitter (`steady` vs `transition` ITL), and proves **100% exact output parity** against solo runs for both base and late clients.

4. **Early Client Dropout & Seat/KV Reclamation (`early_dropout`)**
   - Abruptly terminates half the active batch mid-stream with hard TCP `SO_LINGER` `RST` sockets at staggered chunk offsets, then immediately admits replacement clients into the freed seats.
   - Verifies zero errors/hangs on survivors, **100% exact output parity** on both survivors and replacements vs solo runs, reclamation-to-first-token latency, and healthy post-test `/health`.

5. **Multi-Seat Tool-Calling & Prefix-Cache Efficiency (`tool_prefix_cache`)**
   - Exercises real OpenAI `tools` + streaming `delta.tool_calls` + `role: "tool"` across `B` concurrent seats (`--tool-prefix-seats`, default `min(parallel, 4)`) and 4 sequential tool-call steps in **both**:
     - **`interleaved`** turn-by-turn history (`assistant -> tool -> assistant -> tool`) plus a fresh **cross-seat shared-prefix probe** (verifying a new seat reuses the shared system+tools KV prefix).
     - **`merged`** collapsed multi-step history (`assistant(tool_calls=[c1..ck])` followed by `[tool(c1)..tool(ck)]`), directly catching PR #150-style prefix-cache breaks where collapsed client tool steps drop to `0%` cached tokens and linearly growing TTFT.
   - Measures tool-call emission rate, valid JSON argument rate, server step-scoped ID format (`call_<16-hex>_<ord>`), per-step & per-seat continuation cache hit rates (`min`/`max` across seats to detect cross-seat cache eviction/thrashing), **step-over-step `incremental_step_cache_rate`** (fraction of prior tool-turn prompt growth actually cached on steps `>= 3`, invariant to static system-prompt length so PR #150-style frozen-prefix regressions drop to `0.0%` vs `100.0%` interleaved), `ttft_growth_ratio` (`step4 / step2`), vLLM-equivalent `ttft_ms`/`tpot_ms`/`itl_ms`/`e2el_ms`, and normalized Llaminar `/stats` or vLLM `/metrics` prefix-cache deltas.
   - Uses generous `--tool-prefix-max-tokens` (default `1024`) so thinking models (e.g. Qwen4, DeepSeek-V4) complete `<think>...</think>` reasoning before emitting tool calls, and fails closed if interleaved reuse or `incremental_step_cache_rate` `< --min-tool-prefix-reuse` (default `0.50`), merged reuse or `incremental_step_cache_rate` `< --min-merged-tool-prefix-reuse` (default `0.50`), tool emission `< --min-tool-emission-rate` (default `0.75`), or any seat suffers cross-seat thrashing.

6. **Multi-Session OpenCode Coding-Agent Stress (`opencode_stress`)**
   - Delegates directly to Llaminar's canonical OpenCode harness (`tests/v2/e2e/server/opencode_tool_stress.py`) using the qualified OpenCode CLI (`1.18.34-llaminar.1`, built via `scripts/ci/install_opencode_client.py --destination /usr/local/bin/opencode`).
   - Launches multiple simultaneous isolated multi-turn coding-agent sessions (`--opencode-sessions`, `--opencode-concurrency`, `--opencode-phases 5|10`) against the live continuous-batched server with realistic tool calling (`write`, `read`, `edit`, `bash`, `glob`, `grep`, `todowrite`), streaming usage accounting, and prefix-cache reuse.
   - Enforces the canonical `--opencode-gate stress` policy (complete phases, intact wire/tool-continuation protocol, required tool coverage, and `< 5%` unique emitted model tool errors), computes exact cross-seat in-flight overlap AND per-seat wire prefix-cache reuse (`continuation_cache_hit_rate`, `min`/`max` across seats) and tool-call efficiency (`tool_calls_per_minute`, `tool_calls_per_exchange`, `agg_output_tok_s`, `exchange_e2el_ms`) from raw `exchange-*.json`/`.sse` artifacts, samples GPU telemetry + normalized `/stats` or vLLM `/metrics` deltas, and verifies healthy post-stress `/health` with zero leaked active seats (`post_active_requests == 0`).
   - Use `--opencode-context-length` (e.g. `65536` or `131072`, matching what `PhysicalMemoryAuthority` admits for the model/topology) when running alongside a smaller `--context-length` for `parity`/`scaling`; in managed mode, the harness cleanly restarts the server at the admitted OpenCode context length for Suite 6.

## Canonical Commands

### 1. Single-GPU or Auto-Planned Model with Embedded MTP (e.g., Qwen4Exp on CUDA / ROCm / CPU)

```bash
python3 scripts/benchmarks/batched_serving_benchmark.py \
  --binary ./build_v2_release/llaminar2 \
  --model /path/to/model.gguf \
  --parallel 8 \
  --batch-sizes 1,2,4,8 \
  --parity-batch-sizes 1,2,4,8 \
  --parity-tokens 384 \
  --include-prefix-cache \
  --output-json /tmp/batched_serving_report.json
```

Omit `--device` to test production `--auto` planning, or pass `--device cuda:0`, `--device rocm:0`, or `--device cpu:0` to pin a specific backend. For models with host Engram/PLE immutable tables (e.g., `Qwen4-35B-A3B`) running inside seccomp-restricted containers that block `get_mempolicy()` (`EPERM`), `--ngram-storage auto` automatically detects blocked exact-node NUMA binding and selects `MemoryMapped` with a warning (pass `--server-extra-args "--ngram-storage mmap --ngram-mmap-window-bytes 16777216 --ngram-mmap-window-count 1024"` to pin mmap explicitly and silence the warning).

### 2. Model with External Drafter (e.g., DeepSeek-V4 + DSpark / NextN)

```bash
python3 scripts/benchmarks/batched_serving_benchmark.py \
  --binary ./build_v2_release/llaminar2 \
  --model /path/to/DeepSeek-V4-00001-of-00004.gguf \
  --mtp-model /path/to/dspark-BF16.gguf \
  --mtp-depth-policy dynamic \
  --mtp-draft-tokens 5 \
  --device cuda:0 \
  --parallel 8 \
  --context-length 4096 \
  --batch-sizes 1,2,4,8 \
  --parity-batch-sizes 1,2,4,8 \
  --parity-tokens 384 \
  --output-json /tmp/dsv4_batched_serving_report.json
```

### 3. Explicit Multi-GPU TP / PP / Hybrid GPU+CPU Topologies

Pass topology flags cleanly via `--server-extra-args` (or `--config /path/to/plan.json`):

```bash
python3 scripts/benchmarks/batched_serving_benchmark.py \
  --binary ./build_v2_release/llaminar2 \
  --model /path/to/model.gguf \
  --server-extra-args "--expert-tier accelerator=cuda:0,cuda:1;priority=0 --expert-tier capacity=cpu:0,cpu:1;priority=10" \
  --parallel 8 \
  --batch-sizes 1,2,4,8 \
  --parity-tokens 384 \
  --output-json /tmp/hybrid_serving_report.json
```

### 4. Multi-Session OpenCode Batched Serving Stress (`opencode_stress` / `--suites full`)

First ensure the qualified OpenCode CLI (`1.18.34-llaminar.1`) is installed once per host:

```bash
python3 scripts/ci/install_opencode_client.py --destination /usr/local/bin/opencode
```

Then run either standalone multi-session OpenCode stress against the batched server:

```bash
python3 scripts/benchmarks/batched_serving_benchmark.py \
  --binary ./build_v2_release/llaminar2 \
  --model /path/to/DeepSeek-V4-00001-of-00004.gguf \
  --mtp-model /path/to/dspark-BF16.gguf \
  --mtp-depth-policy dynamic \
  --mtp-draft-tokens 5 \
  --device cuda:0 \
  --parallel 8 \
  --context-length 65536 \
  --suites opencode_stress \
  --opencode /usr/local/bin/opencode \
  --opencode-sessions 4 \
  --opencode-concurrency 4 \
  --opencode-phases 5 \
  --opencode-gate stress \
  --output-json /tmp/dsv4_opencode_stress_report.json
```

Or run all 5 suites end-to-end (`--suites full`) with a dedicated large context for OpenCode:

```bash
python3 scripts/benchmarks/batched_serving_benchmark.py \
  --binary ./build_v2_release/llaminar2 \
  --model /path/to/model.gguf \
  --parallel 8 \
  --context-length 4096 \
  --suites full \
  --opencode /usr/local/bin/opencode \
  --opencode-context-length 65536 \
  --opencode-sessions 4 \
  --opencode-concurrency 4 \
  --output-json /tmp/full_batched_serving_report.json
```

### 5. External Server & vLLM vs Llaminar Side-by-Side Comparison

Run the exact same workload against a running vLLM server (auto-detects Prometheus `/metrics`) and a running Llaminar server (auto-detects `/stats`), then compare:

```bash
# 1. Measure vLLM baseline
python3 scripts/benchmarks/batched_serving_benchmark.py \
  --base-url http://127.0.0.1:8000 \
  --backend-label vllm \
  --parallel 8 \
  --batch-sizes 1,2,4,8 \
  --suites scaling,late_admission,early_dropout,tool_prefix_cache,opencode_stress \
  --include-prefix-cache \
  --output-json /tmp/vllm_report.json

# 2. Measure Llaminar candidate
python3 scripts/benchmarks/batched_serving_benchmark.py \
  --base-url http://127.0.0.1:8080 \
  --backend-label llaminar \
  --parallel 8 \
  --batch-sizes 1,2,4,8 \
  --suites scaling,late_admission,early_dropout,tool_prefix_cache,opencode_stress \
  --include-prefix-cache \
  --output-json /tmp/llaminar_report.json

# 3. Print side-by-side comparison table (throughput, TTFT/TPOT/ITL/E2EL, goodput, tool prefix cache, OpenCode)
python3 scripts/benchmarks/batched_serving_benchmark.py \
  --compare-json /tmp/vllm_report.json /tmp/llaminar_report.json
```

## Interpreting Results & Failure Triage

- **Runtime startup calibration check**: Confirm managed server logs contain `[Serving] Calibrated runtime step cost ledger ...` with realistic positive microsecond values for the hardware on hand (no hardcoded GPU curves).
- **Parity mismatch**: The report prints the exact `index`, `expected_token`, and `actual_token`. If `batchN_nomtp` fails against `solo_nomtp`, investigate batch-invariance (cross-seat page/ring aliasing or non-deterministic reductions). If only `mtp` fails against `no_mtp`, investigate verifier undo, accepted-state commit, or RNG position-keying (see `.agents/mtp-tuning/SKILL.md`).
- **Late-admission overlap failure**: Indicates static batching or prefill starvation preventing admission until active decoders finish. Check chunked prefill scheduling in `ServingStepRules.h`.
- **Early-dropout survivor mismatch or hung replacement**: Indicates seat/page cancellation leaked frames or corrupted a neighboring seat's KV/recurrent/drafter state.
- **MTP slower than no-MTP at high `B`**: Inspect the calibrated startup cost ledger (`target_base_us`, `target_row_us`, `draft_start_us`, `draft_per_us`) and dynamic draft gate decisions in `ServingStepRules.h` / `ServingDraftScheduler.h`.
- **Tool-calling prefix-cache failure (`tool_prefix_cache`)**:
  - If `interleaved` achieves `incremental_step_cache_rate ~ 100%` while `merged` drops to `incremental_step_cache_rate ~ 0%` (cached tokens freeze at the static system+user prefix and `ttft_growth_ratio` climbs `~2.0x` vs `~1.05x`), the server is failing to preserve prefix continuity across collapsed multi-step tool histories (PR #150 pattern — inspect `ToolCallParser` step-scoped IDs and `ChatCompletionHandler::parseRequest()`). Note that hybrid recurrent models (e.g., Qwen4 GDN) save cross-seat sparse checkpoints starting at `512` tokens (`512, 1024, 2048, 4096, ...` in `PooledRecurrentCheckpoints.cpp` / `ServingStepRules.h`), so `shared_prefix_hit_rate` is expected to be `0%` only for shared prefixes shorter than `512` tokens while single-seat continuation (`interleaved`) hits `100%` step-over-step.
  - If `min_seat_continuation_hit_rate` collapses while `max_seat_continuation_hit_rate` stays high, seats are evicting each other's prefix cache blocks (cross-seat thrashing — inspect prefix-cache VRAM/RAM budgets or seat-scoped key pollution).
- **OpenCode stress failure**: Inspect the raw artifact directory printed under `Artifacts:` (`stress.json`, `session-XXXX-webapp/result.json`, `exchange-NNNN.json`, `exchange-NNNN.sse`, `exchange-NNNN.progress.json`). Separate `protocol_passed` (engine/wire/tool-parser/streaming-usage/continuation bugs — always fatal) from `task_passed` / `tool_error_rate` (model coding quality under quantization). Also inspect `prefix_cache.continuation_cache_hit_rate` per session, `overlap.peak_concurrent_sessions`, and `post_active_requests == 0` to verify cross-seat cache efficiency, simultaneous batching, and clean seat drainage.

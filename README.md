# 🚿 Llaminar

Llaminar runs large language models on CPUs, NVIDIA GPUs, AMD GPUs, or a mix of
all three. Written in C++, it pairs a **persistent cooperative per-layer
megakernel architecture** (for both prefill and decode) with its own
NativeQuantised kernels, device-resident captured GPU graphs, and automatic
multi-GPU / cluster placement.

Give Llaminar a GGUF model and a context size, and its auto planner chooses how
to use your hardware. You can start serving immediately, or save the plan to
inspect and reuse it. Tensor parallelism, pipeline parallelism, and MoE expert
placement let you make use of additional GPUs and CPU memory as your needs grow.

Llaminar is in **alpha**. Expect rough edges while development continues.

[Latest release & Docker images](#latest-release--docker-images) · [Supported models](#supported-models) ·
[Megakernel architecture](#persistent-cooperative-megakernel-architecture) ·
[Quickstart](#quickstart) · [Documentation](https://llaminar.github.io/llaminar/) ·
[Tested configurations](#tested-auto-recipes) · [Planning and topology](#planning-and-topology) ·
[Run a benchmark](#benchmarks) · [Development](#development) · [Architecture](#llaminar-architecture)

**Discord:** https://discord.com/channels/1404857025854312528/1519609695793446979

## Supported Hardware

The current builds target the following hardware:

| Hardware | Support |
|---|---|
| x86-64 CPUs | Separate `AVX512-VNNI` and `AVX2` images (CPU + CUDA + ROCm) |
| ARM64 CPUs & DGX Spark | Native Linux `ARM64` (`NEON`) image with NVIDIA GB10 (`sm_121`) CUDA support |
| NVIDIA GPUs | CUDA `sm86` (RTX 3090 / 3080) and `sm_121` (GB10 / DGX Spark) |
| AMD GPUs | ROCm `gfx906` (Instinct MI50) and `gfx1100` (Radeon RX 7900 XTX) |

You can combine supported CPUs and GPUs in the same deployment, including
NVIDIA and AMD cards together. The [recipes below](#tested-auto-recipes)
show the certified and tested configurations.

## Supported Models

Llaminar is focused on and certified for the following flagship GGUF model families:

* **Qwen 4 35B-A3B (MoE)** — `qwen4exp` architecture (`40` trunk layers + inline `blk.40` MTP layer, 256 experts top-8, GDN + QSA + PLE) with persistent cooperative prefill and decode megakernels across CUDA, ROCm, and CPU, full NativeQuantised + floating (`UD-IQ1_S` through full `BF16`) coverage across all 23 Unsloth GGUF quants, Q8_1 Hadamard KV cache, inline dynamic MTP speculative decoding, and single-GPU, multi-GPU TP/PP, hybrid CPU/GPU ExpertOverlay, or `2×CPU` TP=2 placement.
* **Qwen 3.8 Flash Next (QFN, MoE)** — persistent cooperative prefill and decode megakernels, NativeQuantised support across the full quant spectrum (`UD-IQ1_M` through `Q8_0`), Q8_1 Hadamard KV cache, shared MTP speculative decoding (`--mtp-model`), and multi-GPU TP / ExpertOverlay placement (`4×MI50`, `4×MI50 + 2×CPU`, `8×MI50 PP 4+4`, `2×RTX 3090`, `2×RTX 3090 + 2×CPU`).
* **NemoChonk Nano 95B-A7B (Mistral 5 MoE)** — persistent cooperative prefill and decode megakernels across ROCm, CUDA, and CPU, Gated Delta Product + NoPE sparse MQA/DSA hybrid attention, wide-residual latent-shortcut MoE, built-in `blk.40` dynamic MTP speculative decoding, 64K linear scaling, and PyTorch/HF KLD + 10-stage OpenCode certification on `4×MI50` and `2×RTX 3090`.
* **Qwen 3.8 27B (Dense)** — persistent megakernels, dynamic MTP speculative decoding, vocabulary-sharded LM head, and single-GPU, TP, PP, and mixed-vendor CUDA + ROCm serving.
* **DeepSeek-V4-Flash and Flash-Vision-Exp (MoE)** — CPU and CUDA, concurrent requests on one CPU participant and a single request elsewhere, image prompts, authored dense TP and speculative decoding for a single request on one CPU participant or two CUDA cards. ROCm is experimental: text on one GPU that holds the whole `UD-Q8_K_XL` model, no other quant. See `docs/v2/projects/2026-12/DEEPSEEK_V4.md` for supported placements.

Earlier GGUF families (Qwen 3.5 / 3.6 dense and MoE, Qwen 3 dense, and Qwen 2.5 dense) remain supported for backward compatibility.

## Latest release & Docker images

Every vetted release updates this section automatically after passing parallel
Xeon certification (**PyTorch/HF full-vocabulary KLD panels**, **production
benchmarks**, and **10-phase OpenCode stress**) across `4xMI50` (ROCm TP=4) and
`2xRTX 3090` (CUDA TP=2), promoting the exact vetted `AVX512`, `AVX2`, and
`ARM64` GHCR runtime images without rebuilding.

<!-- latest-release:begin -->

**Latest vetted release:** [`2026-12-15.1`](https://github.com/Llaminar/llaminar/releases/tag/2026-12-15.1) (2026-12-17) · commit [`c89d87c21afc`](https://github.com/Llaminar/llaminar/commit/c89d87c21afcafc48209e236bafa77101d480403) · [Release docs & certificates](https://llaminar.github.io/llaminar/releases/latest/)

| Platform / CPU | Pinned release (`2026-12-15.1`) | Latest `master` |
|---|---|---|
| Linux x86-64 (`AVX512-VNNI`, CPU + CUDA + ROCm) | `ghcr.io/llaminar/llaminar:2026-12-15.1` | `ghcr.io/llaminar/llaminar:master` |
| Linux x86-64 (`AVX2`, CPU + CUDA + ROCm) | `ghcr.io/llaminar/llaminar:2026-12-15.1-avx2` | `ghcr.io/llaminar/llaminar:master-avx2` |
| Linux ARM64 (`NEON`, CPU + CUDA `sm_121` / DGX Spark) | `ghcr.io/llaminar/llaminar:2026-12-15.1-arm64` | `ghcr.io/llaminar/llaminar:master-arm64` |

Certified in parallel on `llaminar-xeon` ([certification run](https://github.com/Llaminar/llaminar/actions/runs/49942372886)) across `4xMI50` (ROCm TP=4) and `2xRTX 3090` (CUDA TP=2) for full-vocabulary PyTorch/HF KLD accuracy, production benchmarks (MTP Off + Dynamic MTP on realistic prose & C++20 code prompts), and 10-phase OpenCode stress:

| Lane | Quant | Prefill · MTP Off (tok/s) | Decode · MTP Off (tok/s) | Decode · Dynamic MTP Prose (tok/s) | Decode · Dynamic MTP Code (tok/s) | KLD Prefill (mean) | KLD Decode (mean) | OpenCode 10-Phase |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4xMI50 (ROCm TP=4) · QFN UD-Q4_K_XL | `UD-Q4_K_XL` | 2,471.4 | 148.7 | 201.5 | 220.5 | `0.027282` | `0.021710` | PASS (122 reqs) |
| 2xRTX 3090 (CUDA TP=2) · QFN UD-IQ1_M | `UD-IQ1_M` | 3,207.5 | 129.3 | 209.5 | 280.7 | `0.009325` | `0.011478` | PASS (80 reqs) |

_Benchmarks report median tok/s of 3 measured runs (1 warmup, 256 decode tokens, greedy `temp=0`) on realistic non-repetitive prose (437 tok) and C++20 code (743 tok) prompts._

[![Latest release benchmark results (2026-12-15.1)](https://llaminar.github.io/llaminar/releases/latest/assets/benchmarks.svg)](https://llaminar.github.io/llaminar/releases/latest/assets/benchmarks.svg)

[GitHub release & assets](https://github.com/Llaminar/llaminar/releases/tag/2026-12-15.1) · [Release notes & test certificates](https://llaminar.github.io/llaminar/releases/latest/) · [Benchmark your own hardware](#benchmarks)

<!-- latest-release:end -->

## Quickstart

The easiest way to get started is with Docker. You will need a Linux x86-64 or
ARM64 machine, a supported GGUF model (such as **Qwen 3.8 Flash Next** or
**Qwen 3.8 27B Dense**), and enough RAM or GPU memory to hold it. The image
includes Llaminar and its runtime libraries. Install your GPU's driver on the
host and download the model separately.

The three steps below start an OpenAI-compatible HTTP server. Run the setup
commands in the same **Bash** terminal so their variables stay available.

### 1. Choose the image and model

Choose the image that matches your **CPU**, even if you will run inference on a
GPU. Both x86-64 images support CPU, NVIDIA, and AMD execution; the ARM64 image
supports NEON CPU and NVIDIA GB10 (`sm_121`). If your x86-64 CPU does not
support AVX512-VNNI, use the AVX2 image.

| Host CPU | Latest `master` (default) | Pinned release tag |
|---|---|---|
| x86-64 `AVX512-VNNI` | `ghcr.io/llaminar/llaminar:master` | `ghcr.io/llaminar/llaminar:<tag>` |
| x86-64 `AVX2` | `ghcr.io/llaminar/llaminar:master-avx2` | `ghcr.io/llaminar/llaminar:<tag>-avx2` |
| ARM64 `NEON` (DGX Spark / GB10) | `ghcr.io/llaminar/llaminar:master-arm64` | `ghcr.io/llaminar/llaminar:<tag>-arm64` |

Use `master` / `master-avx2` / `master-arm64` for the latest build from `master`.
Every push to `master` builds and publishes updated branch and source-SHA runtime
images across all three architectures. To pin a deployment to a vetted, certified
release, use the release tag advertised in [Latest release & Docker images](#latest-release--docker-images)
or the [GitHub Releases page](https://github.com/Llaminar/llaminar/releases/latest).

Set `MODEL_DIR` to the folder where you downloaded your model. Docker makes
that folder available as `/models` inside the container, so `LLAMINAR_MODEL`
uses the same filename with a `/models/` prefix. Replace the example filename
with your own GGUF.

```bash
export MODEL_DIR=/opt/llaminar-models
export LLAMINAR_MODEL=/models/Qwen3.8-27B-IQ4_XS.gguf
export LLAMINAR_IMAGE=ghcr.io/llaminar/llaminar:master
# For an AVX2 host, use ghcr.io/llaminar/llaminar:master-avx2 instead.
# For a pinned certified release, use a release tag from the table above.

docker pull "$LLAMINAR_IMAGE"

COMMON_RUN=(
  --network host
  --shm-size=16g
  --security-opt seccomp=unconfined
  --cap-add SYS_NICE
  -v "$MODEL_DIR:/models:ro"
)
```

`COMMON_RUN` holds the Docker options shared by the examples below, including
the model folder and the network settings.

### 2. Expose the hardware

Expand the option that matches your machine and run its setup commands. These
give the container access to your GPUs; Llaminar will decide how to use them
when it loads the model.

<details>
<summary>NVIDIA GPUs (CUDA)</summary>

Use this on a host with the NVIDIA driver and NVIDIA Container Toolkit installed.

```bash
DEVICE_ARGS=(--gpus all)
```

</details>

<details>
<summary>AMD GPUs (ROCm), or a mix of AMD and NVIDIA GPUs</summary>

This exposes the AMD GPU devices and gives the container access to their device
groups. The group IDs are read from your host automatically.

```bash
DEVICE_ARGS=(--device=/dev/kfd --device=/dev/dri --cap-add SYS_PTRACE)
for node in /dev/kfd /dev/dri/card* /dev/dri/renderD*; do
  if [[ -e "$node" ]]; then
    DEVICE_ARGS+=(--group-add "$(stat -c '%g' "$node")")
  fi
done
```

If the same machine also has NVIDIA GPUs, add access to those after running
the AMD block:

```bash
DEVICE_ARGS+=(--gpus all)
```

</details>

<details>
<summary>CPU only</summary>

The same image works without GPU drivers. No device mappings are needed:

```bash
DEVICE_ARGS=()
```

</details>

<details>
<summary>Host setup and container permissions</summary>

Install [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) first.
NVIDIA hosts need a compatible driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
AMD hosts need the AMDGPU kernel driver and accessible `/dev/kfd` and `/dev/dri`
nodes; see [ROCm container setup](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/how-to/docker.html).
The image supplies the user-space GPU libraries; their pinned versions live in
the [Dockerfile](Dockerfile) and its install scripts.

The image runs as a non-root user. The AMD block supplies the host's actual
device-group IDs instead of assuming a particular `render` or `video` GID.
`SYS_NICE` and the seccomp setting permit NUMA/placement operations;
`SYS_PTRACE` is included for ROCm runtime access. Normal launches do not need
`--privileged`.

The examples use host networking and a private 16 GiB shared-memory allowance
for MPI/GPU collectives. Do not add Docker `-p` port mappings with host networking,
or combine `--ipc=host` with `--shm-size` expecting it to resize the host's memory.
Keep private IPC for independent containers: ROCm SMI's shared recursive mutexes
identify owners by thread ID. If IPC sharing is explicitly needed, pair
`--ipc=host` with `--pid=host`, or pair `--ipc=container:NAME` with
`--pid=container:NAME`, so unrelated threads cannot appear to own the same lock.

</details>

### 3. Serve and send a request

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" \
  --name llaminar "$LLAMINAR_IMAGE" serve \
  -m "$LLAMINAR_MODEL" --context-length 8192 \
  --host 127.0.0.1 --port 8080
```

Llaminar checks the model and available memory, then chooses a device layout
automatically. The server stays in the foreground so you can see its startup
progress. The 8,192-token context allows room for both your prompt and the
generated answer.

You can add these options to the command when you need them:

| What you want | What to add or change |
|---|---|
| Use only AMD, NVIDIA, or CPU compute | `--only-backends rocm`, `cuda`, or `cpu` |
| Allow a longer conversation | Increase `--context-length`, within available memory |
| Require multi-token prediction (MTP) | Add `--mtp`; the GGUF must include complete MTP weights |
| Disable MTP on a GGUF with MTP weights | Add `--no-mtp` |
| Connect from another machine | Change to `--host 0.0.0.0` and use the server's IP address |
| Accept images (vision checkpoints) | Add `--mmproj <projector GGUF>`; send OpenAI `image_url` parts with `data:` URLs. Single-shot chat (`--chat-single`) attaches files with `--image <file>` (repeatable) |

QFN can explicitly partition its original native table by head with
`--ngram-storage vram --ngram-distribution fixed-head-sharded`. This requires
full-main homogeneous rank-local GPU tensor parallelism of degree2,4,or8 in
its declared communicator order. PP, CPU, mixed backends, cross-rank TP and
hosted/adaptive storage are rejected before preparation. Native shard lengths
follow original head offsets and may differ; PMA admits the complete fixed
execution plus original native ranges after higher-priority owners are frozen.
`--ngram-distribution replicated` remains the default, including whole-VRAM
replication; Automatic never selects head sharding. This component is not a
qualification claim for distributed serving.

Models with native ngram tables select storage with `--ngram-storage auto`
(the default), `vram`, `ram`, or `mmap`. Automatic admission first fixes model
weights, expert placement, KV/context, graph rows, workspace and every other
consumer, then chooses VRAM, RAM, or bounded SSD mmap from the remaining
canonical memory plan. VRAM keeps one original native-format table on each GPU
that executes PLE; a real CPU PLE consumer makes VRAM ineligible. RAM and mmap
share one rank-local host table. Explicit choices must fit and never retry a
cheaper mode. The mmap mode reads the original GGUF through bounded read-only
file mappings; model-file staging is a separate source-storage policy.
`--ngram-mmap-window-bytes` sets the page-aligned mapping extent (default 65,536
bytes), and `--ngram-mmap-window-count` sets the maximum retained mappings
(default 1,024). The resolved mode stays fixed after admission, including on an
allocation or SSD-read failure.

`--ngram-storage host-adaptive-ram-ssd` explicitly selects one CPU-owned native
RAM cache over that bounded SSD source. It supports CPU lookup and the existing
hosted GPU lookup service; it does not create GPU cache pools or change Automatic
selection. Set both `--ngram-cache-max-rows` and `--ngram-cache-bytes` to bound the
optional cache; the latter includes its native payload and all slot/index/policy
metadata. Both default to zero, which is a valid SSD response service without
RAM cache slots. Mandatory SSD windows, request metadata and lookup execution
are admitted before expert quotas; optional slots use only the final complete
PMA plan after other owners are fixed. Admission can resolve fewer slots than
the requested ceilings without changing mode, model placement or graph rows.
`--ngram-cache-aging-accesses` (65,536),
`--ngram-cache-protected-numerator` (3), and
`--ngram-cache-protected-denominator` (4) freeze the experimental policy: aged
frequency controls admission and probation/protected logical recency controls
eviction. These fields are valid only for this explicit mode. Native source
identity and row bytes are preserved, and SSD/source failure is fatal. GPU
adaptive residency, cross-rank cache sharding and adaptive no-SSD are not
implemented by this host mode.

`--ngram-storage gpu-adaptive-vram-ram-ssd` is the explicit experimental
GPU-coordinated native cache over a local subordinate CPU RAM/SSD source. Its
admission scope includes one full-main CUDA or ROCm continuation and homogeneous
ConsumerLocal TP2/4/8, request batch1. The cohort retains one CPU provider, optional RAM cache and I/O
worker, with disjoint request frames and a local GPU cache for each participant.
This source-backing choice does not expand admitted compute/transport topology. Auto
and host-adaptive storage do not select it. Each newly admitted degree still requires native
admission, execution, numerical and performance qualification; its declaration
alone does not establish any of those results.

`--ngram-gpu-cache-placement consumer-local` explicitly retains that original
policy. A declared storage cohort uses, for example,
`--ngram-gpu-cache-placement '0:cuda:0/64/1048576,0:rocm:0/64/1048576@0:cuda:0'`:
ordered `rank:backend:ordinal/maximum_rows/byte_ceiling` owners precede the exact
`@rank:backend:ordinal` coordinator. YAML uses `ngram.gpu_cache_placement` with
the same grammar. This arm uses per-owner ceilings and requires both consumer-local
GPU ceilings to remain zero. Storage owners do not become compute or expert domains. The
coordinator must be the original sole PLE consumer and have an explicit owner
entry, including at C0. Cross-rank and same-vendor remote materialization reject.
Opposite-vendor declarations still require the original admitted directed
transport and complete retained remote transaction implementation; declaration,
source-owner initialization and checked geometry alone do not qualify inference.

A declared shared pool can additionally request **participant-local hot caches**
with `--ngram-local-cache-max-rows` and `--ngram-local-cache-bytes`. This is a
separate optional arm: omission retains shared-only execution; explicitly setting
zero keeps the combined C0 path and its mandatory miss/response storage. It is
valid only with declared rank-local placement, and cannot be combined with the
independent `consumer-local` placement. Local caches belong to actual PLE
consumers, not to storage-only pool owners. Lookups follow local native VRAM,
then the shared GPU pool, then the original RAM/SSD source. Full-RAM backing
ends at RAM and retains no redundant bounded RAM cache.

Local caps cover native payload plus local slot/directory/policy metadata,
independently of pool and source-cache caps. All mandatory obligations, including
the bounded local miss/response/ready roots, must fit first. Optional local slots
are admitted before optional pool slots, followed by RAM cache slots; frozen
model, expert and KV grants are never reopened. Opaque setup/event resources
remain separately charged by the same physical-memory authority. A positive
ceiling is not a guaranteed grant.

`--ngram-local-cache-aging-accesses`,
`--ngram-local-cache-protected-numerator` and
`--ngram-local-cache-protected-denominator` retain the existing deterministic
frequency/probation/protected policy (defaults 65,536/3/4). YAML uses
`ngram.local_cache_max_rows`, `local_cache_bytes`, `local_cache_aging_accesses`,
`local_cache_protected_numerator` and `local_cache_protected_denominator`.
The lossless configuration's
`ngram_table_policy.gpu_adaptive.local_hot_cache` record can additionally carry
`consumer_overrides`, using the existing participant/row/byte-ceiling records;
duplicate or non-consumer endpoints reject. An absent or null record preserves
shared-only intent, while an explicit zero-valued record preserves combined C0.
Speculative fetches must not receive consumed-demand policy credit. Declaration
or metadata/BOM tests alone do not qualify native execution, MTP, read-ahead,
numerics or performance for this combined path.

Use `--ngram-gpu-cache-max-rows` / `--ngram-gpu-cache-bytes` for GPU payload plus
metadata, and `--ngram-source-cache-max-rows` / `--ngram-source-cache-bytes` for
the subordinate CPU cache. Both ceilings per cache default to zero, preserving
the same explicit mode and mandatory original source response path. `--ngram-source-backing ssd`
(the default; YAML `ngram.source_backing: ssd`) retains bounded SSD mappings with
the optional bounded RAM cache. `--ngram-source-backing ram` materializes the
entire original native table once in the existing host source owner, shared by
all declared consumers; it is not an oversized cache or a separate table per
GPU. Full-RAM backing requires both source-cache ceilings to be zero and rejects
redundant RAM caching. GPU cache placement/ceilings and all existing source,
PMA, graph/event and terminal-retirement requirements stay in force. Insufficient
RAM is a hard admission failure, never a switch to SSD. Full-RAM source observations
use `gpu_subordinate_full_ram` and must report zero mapping-window work.
Mandatory source,
protocol and request scratch precede expert/KV grants; optional GPU slots then
RAM slots fit only after higher priorities freeze. Positive requested limits
are ceilings, not guaranteed reservations. Each prefix has independent
`-aging-accesses`, `-protected-numerator`, and `-protected-denominator` options
with defaults 65,536/3/4. Existing `--ngram-cache-*` options belong solely to the
host-adaptive mode and cannot be mixed into this arm, regardless of flag order.
YAML `ngram` keys are `storage`, `gpu_cache_max_rows`, `gpu_cache_bytes`,
`gpu_aging_accesses`, `gpu_protected_numerator`, `gpu_protected_denominator`,
`source_cache_max_rows`, `source_cache_bytes`, `source_aging_accesses`,
`source_protected_numerator`, and `source_protected_denominator`; the unchanged
`mmap_window_bytes` / `mmap_window_count` bound the original SSD service.

MTP is enabled automatically when the GGUF includes complete learned MTP heads.
Dynamic depth is the default and adapts how many tokens the model proposes and
verifies at a time. `--no-mtp` supports ordinary decoding on the same GGUF across
single-device, TP, PP, and multi-device MoE layouts. It works with ordinary temperature-based
chat sampling and greedy requests; you do not need an extra verification flag.
Prefix caching, which reuses work from
previous prompts, is enabled by default. If you expose the server to other
machines, use a trusted network or an authenticated proxy.

Chat requests use the loaded model card's general text sampling recommendations;
explicit request values take precedence per field. Embedded GGUF identity selects
the audited `qwen4exp` (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`), `deepseek4`, and
`nemochonk` profiles in `src/v2/models/ModelGenerationPolicy.cpp`. Pinned official
sources and independent numeric expectations live in
`tests/v2/unit/models/Test__ModelGenerationPolicy.cpp`. Task-specific coding or
vision presets remain explicit client overrides.

The omitted thinking option uses the model's default. Both `enable_thinking` and
`chat_template_kwargs.enable_thinking` select the sampling and template mode;
conflicting values are rejected.

`repetition_penalty` is a positive finite factor, with 1 meaning neutral. It
scales logits for tokens in the prompt or generated output before additive
presence/frequency penalties, which count generated tokens only.
Clients can send earlier assistant reasoning in `messages[].reasoning_content`.
Template policy follows the loaded architecture (`qwen4exp` uses its embedded
GGUF template, `deepseek4` and `deepseek41` use their native encoders, and `nemochonk` uses
Mistral InstructTokenizerV15). An explicit `--chat-template` selection takes
precedence.

Head placement is automatic too: CPU tensor-parallel execution splits the
vocabulary projection across participants. Qwen Flash Next's native Q8_0 head
also uses vocabulary shards on four local MI50s with RCCL, equal full-model
tensor-parallel shares, batch size one, and MTP disabled with no reserved draft
capacity. DeepSeek-V4 uses vocabulary shards on two or more local CUDA cards
under the same conditions. Other CUDA and ROCm configurations keep a mirrored
head.
For experiments, `--mtp-terminal-head-policy vocabulary-sharded` or
`--mtp-terminal-head-policy mirrored-full-vocabulary` overrides that choice.
Similarly, `--mtp-sidecar-dense-policy auto` defaults to `tensor-parallel` on
homogeneous multi-GPU Qwen Flash Next domains (reusing the TP-sharded predictor
weights and shifted KV cache) and `replicated-per-participant` elsewhere, and
can be overridden with `--mtp-sidecar-dense-policy tensor-parallel` or
`--mtp-sidecar-dense-policy replicated-per-participant`.

Wait for the server to become ready, then use another terminal:

```bash
curl --fail http://127.0.0.1:8080/health

curl --fail-with-body --no-buffer http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role":"user","content":"Explain tensor parallelism in two sentences."}],
    "max_tokens": 128,
    "temperature": 0,
    "enable_thinking": false,
    "stream": true
  }'
```

The answer streams back as it is generated. Remove `"stream": true` if you
prefer to receive one complete JSON response.

For OpenAI-compatible apps, set the base URL to `http://127.0.0.1:8080/v1`.
You can query `http://127.0.0.1:8080/v1/models` to find the loaded model's name.
Stop the server with Ctrl+C, or run `docker stop llaminar` from another terminal
before trying another example on the same devices.

### Serve several requests at once

By default the server runs one request at a time. `--parallel N` runs N
requests at the same time with continuous batching. Up to 32 more requests
wait in arrival order (or are still being delivered); beyond that the server
answers HTTP 503. N is exact: if the system cannot run N requests at once,
startup fails instead of serializing. A server on one CPU, and one whose model is
split among CPU ranks by tensor parallelism, pipeline stages or both, uses
continuous batching even at `--parallel 1`. So does a server on one CUDA GPU that holds
the whole model (`qwen4exp` with or without MTP) or a CUDA tensor-parallel group
serving `deepseek4`. Every other runner, including ROCm and single-GPU `nemochonk`,
runs its requests one after another and rejects larger values. `/stats`
names the mode of the server. Legacy non-megakernel architectures (`qwen2`,
`qwen3`, `qwen35`, and `qwen35moe`) are retired; all production GPU serving runs
on persistent per-layer megakernel architectures (`qwen4exp`, `deepseek4`,
`deepseek41`, `nemochonk`).

On a single CPU participant the server keeps the KV cache of all requests in one
shared paged pool instead of a separate cache per request. This choice follows
from the topology and model alone, and holds for every supported model family,
with MTP and with image prompts. A cached prefix with an image is reused only for
the same image, and an image must fit in one prompt chunk
(`--prefill-max-bucket-size`). With MTP the pool also holds the predictor's
history of every request; both are cached, shared and moved together.

On one CUDA GPU the pool lies in GPU memory, and requests are planned, computed and sampled
on the device. New requests join, and tokens are delivered, after every window of 8 steps.
Cached prefixes stay in GPU memory until running requests need it. With
`--prefix-cache-storage ram` or `tiered` every finished prompt also goes to RAM, and with
`tiered` from there to disk, where a restarted server finds it. When GPU memory is short,
the youngest request moves to RAM and returns later. `disk` without RAM is refused there.
For a hybrid model (`qwen4exp`) a prefix is reused where its recurrent state was saved: at the end of an
earlier prompt, at its last full page, or at 4096 tokens and their doublings. A quarter of the RAM
budget holds saved recurrent states, so a larger `--prefix-cache-ram-budget-mb` keeps more prompts reusable.
With MTP a request drafts at most 3 tokens before each step there. `--mtp-depth-policy` chooses
how many for each request by itself, and dynamically gates to `k=0` under high concurrency. A request with DRY drafts none.
`--prefix-cache-block-size` must be a multiple of 16 there. Image prompts are refused, and a request can have 16 stop tokens and 32 DRY
sequence breakers.

With several CPU ranks every rank has such a pool for its part of the attention
heads or for the layers of its pipeline stage, and a subdirectory of its own on
disk. The budgets below are per rank, and all ranks use the smallest pool that any
of them can hold. A step passes through all pipeline stages before the next one
starts, so stages share out the memory of a model and do not add speed. Pipeline
stages need a prefix cache without disk storage, one stage per rank, an attention
layer in each stage, and `--no-mtp` for a model with MTP. Models with routed
experts, DeepSeek-V4, NemoChonk and `qwen4exp` do not run over ranks this way yet.
In all these cases requests run one after another. No server of several ranks takes
image prompts.

The prefix-cache flags size the pool:

| Flag | Meaning |
|---|---|
| `--prefix-cache-ram-budget-mb` | Upper limit for all KV in RAM, running requests and cached prefixes alike. On CPU this covers the pool, retained terminal rows and, for a hybrid model, its recurrent checkpoints (at most a quarter of the budget). Without the flag the pool starts at 4096 MB, grows to hold one full-context request, shrinks to what the machine admits, and startup reports the size it chose. A value you set is exact: one the machine cannot admit, or one too small for a full-context request, is refused. |
| `--prefix-cache-disk-budget-mb`, `--prefix-cache-disk-dir` | Upper limit and directory of the disk tier (default 32768). Each model, codec and page geometry gets its own subdirectory. |
| `--prefix-cache-storage` | Which tiers keep cached prefixes (table below) |
| `--prefix-cache-terminal-state on\|off` | On (default) retains one unsampled FP32 vocabulary row per pooled prefix record, and with MTP the hidden state of the last token. An exact hit samples with the new request’s settings without running prefill. Off leaves the final prompt token to compute. |
| `--prefix-cache-slots` | DeepSeek-V4.1 only: conversations kept on the cards (default 5). From 3 on, one of them may hold a system prompt that several conversations share. `0` turns prefix reuse off. |
| `--no-prefix-cache` | Turns prefix reuse off; every request starts fresh |

| `--prefix-cache-storage` | Discrete GPU | Unified memory | CPU |
|---|---|---|---|
| `device` | GPU | GPU | RAM |
| `ram` | GPU + RAM | GPU | RAM |
| `disk` | GPU + disk | GPU + disk | RAM + disk |
| `tiered` (default) | GPU + RAM + disk | GPU + disk | RAM + disk |

The table describes the shared pool. Runs that do not use it yet keep the
previous prefix cache: `ram` and `tiered` behave as before, `device` leaves
the cache off, and `disk` is refused. To disable prefix caching, use
`--no-prefix-cache`; `disabled` is not a storage mode. The shared CPU pool keeps
the encoding of `--kv-cache-precision` in RAM and on disk; nothing is converted
when a prefix moves. Choose `ram` to keep all retained prefixes in memory.

DeepSeek-V4.1 keeps whole conversations on its cards instead, each in a slot, and
its only storage is `device`, which is also its default. A prompt continues a slot
when it begins with every token of the prompt saved there; the answer behind that
prompt is read again. Of two conversations with the same beginning, only a shared system
prompt with its tools is reused, in `serve` and from 2,048 tokens on: the first
conversation saves it, and one slot keeps it until another system prompt comes.
A slot takes 890 bytes per token of the context and 3 MiB on every card, so five
slots cost 154 MiB at 32,704 tokens.

A page covers `--prefix-cache-block-size` tokens. DeepSeek-V4 stores one row for up
to 128 tokens, so its pages cover the next multiple of 128. DeepSeek-V4 and
NemoChonk fix the format of their attention state themselves; `--kv-cache-precision`
does not change it.

Hybrid models, NemoChonk, DeepSeek-V4 and `qwen4exp` also have state that cannot be
rewound. Their prefixes are therefore reusable only where that state was saved: at
the last full page before the prompt end, at the prompt end (with terminal state on), and at
4096, 8192, 16384… tokens. When memory for these checkpoints runs out, fewer
prefixes are reusable; requests still run and give the same output.

For pooled CPU chat requests, `prompt_cache_options.ttl` accepts `30m` or
`12h`. The older `prompt_cache_retention` accepts `in_memory` (no priority)
or `24h`. If both are present, the longer duration applies. A successful
attachment renews the cached prefix's priority, including a RAM hit.
Expiry removes priority, not data: idle entries yield to running work
under pressure even before expiry.

The shared pool keeps up to 256 idle prompts besides the running ones, fewer in a
small pool. Within that number the RAM and disk budgets decide what stays. A
prompt that finds no room when it finishes is not cached; its request is not
affected.

When memory runs out, the least useful prompts give up exactly the missing
pages, last page first. With a disk tier a prompt is written once, before its
first page leaves RAM, and pages that several prompts share are written once.
Disk work runs beside the requests: only a request that needs those pages
waits. If the disk fails, requests continue, and prompts stay cached in RAM as
long as there is room.

Requests whose longest possible answers do not fit in RAM together can still
run together when there is a disk tier. That is the normal case for clients
that send no `max_tokens`. If an older request then really needs memory and no
cached prompt can yield, the youngest request pauses and its last pages move to
disk, only as many as are missing. It continues with exactly the same result
once there is room, before any new request starts. The oldest request is never
paused. Without a disk tier, or when its budget is full, requests wait for each
other instead.

Prompts on disk survive a restart, including a crash. A server adopts only
complete entries written by the same build on the same CPU instruction set, so
an upgrade starts with an empty disk cache. If the disk budget was lowered, the
prompts that no longer fit are dropped. A normal shutdown first writes the
prompts that are only in RAM, the most useful ones first, as far as the disk
budget goes; a crash loses them. A damaged entry fails the one request that
needed it, with the reason, and is then forgotten.

Each running server writes its entries to one file that never grows beyond the
budget. Servers with the same model and settings also read each other's files:
a prompt that one of them has moved to disk is a cache hit for the others. The
file of a stopped server continues with the next one that starts. Until then it
counts against the budget of the running servers, and it is removed when they
need the space.

See `llaminar2 serve --help` for the exact syntax.

## Planning and topology

### Inspect a plan, then apply it

You can ask Llaminar to show its choice before starting a server. The `plan`
command checks your hardware and saves the selected layout to a JSON file.
Later, `serve --config` uses that layout without repeating the search.

Using the variables from Quickstart, create a plan, copy it out of the
container, and start a server from it:

```bash
docker run "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" \
  --name llaminar-plan "$LLAMINAR_IMAGE" plan \
  -m "$LLAMINAR_MODEL" --context-length 8192 \
  --output /tmp/llaminar-plan.json

docker cp llaminar-plan:/tmp/llaminar-plan.json ./llaminar-plan.json
docker rm llaminar-plan

docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" \
  -v "$PWD/llaminar-plan.json:/config/plan.json:ro" \
  "$LLAMINAR_IMAGE" serve --config /config/plan.json
```

The planning container is kept until `docker cp` has retrieved the file, then
removed. You can open `llaminar-plan.json` to review the selection before
running the final command.

Use the same context size, KV-cache precision, and MTP settings when planning
and serving: each affects how much memory the model needs. To guide the
planner, add any of these options to `plan` or to an automatic `serve` command:

| Intent | Option |
|---|---|
| Only ROCm compute | `--only-backends rocm` |
| Exactly two ROCm devices, with automatic placement | `--only-backends rocm --auto-device-counts rocm=2` |
| Two automatic PP stages with four devices each | `--only-strategies pp --auto-pipeline-stage-widths 4,4` |
| Consider only tensor or pipeline parallelism | `--only-strategies tp,pp` |
| Prefer AMD when two choices have similar estimated performance | `--prefer-backend rocm` |
| Optimize for roughly 512 prompt tokens and 384 output tokens | `--plan-workload 512,384` |
| Require compute on every discovered host | `--auto-hosts all` |

Auto may choose fewer devices if it expects them to be faster. Set
`--auto-device-counts` when you want an exact count; otherwise leave it out.
`--auto-pipeline-stage-widths` fixes the ordered stage participant counts and
restricts selection to pipeline parallelism. Every width must be positive;
repeated widths and other stage counts are supported. The planner selects physical
devices and assigns one contiguous layer range per stage, proportional to its
participant count. Integer remainders are assigned deterministically, with at
least one layer per stage. Explicit applied plans retain their own layer ranges.
Combine it with exact backend counts to constrain
the whole pipeline, for example `--only-backends rocm --auto-device-counts rocm=8
--auto-pipeline-stage-widths 4,4`. YAML uses `planning.pipeline_stage_widths: 4,4`.
A width hint cannot be combined with applied placement or a strategy filter that
excludes PP; incompatible complete device totals fail before discovery.
Independent candidate admissions use the configured OpenMP worker budget in
bounded batches. Capacity checks and final selection remain deterministic.

For CPUs, a device count means NUMA nodes: groups of CPU cores with their own
local memory, often one per socket. It does not mean a thread count.

Automatic GPU placement samples directed physical transfers at startup using a
small, fixed set of payload sizes and repeats. The same measurements serve every
candidate; the planner does not benchmark every possible GPU group. Direct peer
copies and measured host-staging legs remain distinct from native collective
timings. Allreduce, equal allgather, and counted gathers have separate native
measurements. Cost estimates include live payloads, required control traffic,
and observed shared PCIe link limits; unmeasured subsets remain estimates.
The resulting placement estimate can prefer faster measured links over
switch locality. Equal-cost choices favor mutually accessible cards with shorter
observed PCIe paths. Startup logs report calibration setup and sampling time.

`--plan-workload` helps estimate performance for your expected request size;
it does not send a prompt or limit the output. You can
[benchmark the selected layout](#benchmarks) to see how it performs in practice.

<details>
<summary>Choosing a parallelism strategy</summary>

| Strategy | How the work is shared |
|---|---|
| Single device | One GPU or CPU NUMA node runs the model. |
| Tensor parallelism (TP) | Devices work together on each layer, each computing part of it. |
| Pipeline parallelism (PP) | Devices run different consecutive sections of the model's layers. |
| ExpertOverlay | An MoE model's experts are spread across device groups, which can include both GPUs and CPUs. |

For most uses, let auto choose the strategy too. The recipes below constrain
it so you can try a particular tested configuration.

One naming detail matters when you supply `--only-strategies`: a group of
same-vendor devices running MoE is listed as `tp` by the planner, although its
experts use ExpertOverlay. The two-GPU MoE recipes use that spelling. The
`expert-overlay` filter selects layouts with separate expert groups or tiers.

Auto filters guide a new selection. When using `--config` or specifying devices
and tiers yourself, omit those filters because the placement is already given.

</details>

### Tested auto recipes

Choose your model, then expand the hardware configuration you want to try.
The flagship recipes below cover **Qwen 4 35B-A3B (MoE)**, **Qwen 3.8 Flash
Next (QFN)**, and **Qwen 3.8 27B Dense** across our certified and tested GPU,
hybrid GPU+CPU, and CPU topologies. Each local command starts one server using
the image and Docker options you set up in [Quickstart](#quickstart).

Before running a recipe, download its named GGUF into `MODEL_DIR` and select
the matching NVIDIA, AMD, mixed-GPU, or CPU-only `DEVICE_ARGS` setup. Model
activations remain FP32. Native GPU TP sums default to FP16 transport for dense
and MoE models, including decode rows. Use `--tp-allreduce-precision fp32` for
an explicit FP32 policy. DeepSeek-V4 declares FP32 TP sums itself and rejects
any other explicit precision.

The commands ask auto to use a particular device count and strategy. The
planner still chooses the individual devices, how layers or experts are
distributed, and how much memory each group can use. For unrestricted selection,
use the shorter [Quickstart command](#3-serve-and-send-a-request).

#### Qwen 4 35B-A3B (MoE)

Qwen 4 35B-A3B (`qwen4exp`, 40 trunk layers + inline `blk.40` MTP predictor,
256 experts top-8, GDN + QSA + PLE) runs persistent cooperative prefill and
decode megakernels across ROCm, CUDA, and CPU with full-vocabulary PyTorch/HF
KLD certification, `2K → 64K` linear scaling, 10-phase OpenCode stress, and
all-23 Unsloth quant (`UD-IQ1_S` through full `BF16`) verification across
seven blessed topologies (see roofline dashboards under
`docs/v2/projects/2026-12/QWEN4_35B_*.md`).

<details>
<summary>4 ROCm GPUs (4xMI50) · Q8_0 · 64K context + inline Dynamic MTP</summary>

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --context-length 65536 --only-backends rocm --only-strategies tp \
  --auto-device-counts rocm=4 --ngram-storage ram
```

</details>

<details>
<summary>1 ROCm GPU (1xMI50 32 GB) · UD-Q5_K_M · 64K context + inline Dynamic MTP</summary>

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen4-35B-A3B-GGUF/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf \
  --context-length 65536 --only-backends rocm --only-strategies single \
  --auto-device-counts rocm=1 --ngram-storage ram
```

</details>

<details>
<summary>2 CUDA GPUs (2xRTX 3090) · Q8_0 · 64K context + inline Dynamic MTP</summary>

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --context-length 65536 --only-backends cuda --only-strategies tp \
  --auto-device-counts cuda=2 --ngram-storage ram
```

</details>

<details>
<summary>1 CUDA GPU (1xRTX 3090 24 GB) · UD-Q3_K_XL · 64K context + inline Dynamic MTP</summary>

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
  --context-length 65536 --only-backends cuda --only-strategies single \
  --auto-device-counts cuda=1 --ngram-storage ram
```

</details>

<details>
<summary>Hybrid 4xMI50 + 2xCPU or 2xRTX 3090 + 2xCPU · Q8_0 · 64K ExpertOverlay</summary>

```bash
# 4xMI50 + 2xCPU ExpertOverlay
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --context-length 65536 --only-backends rocm,cpu --only-strategies expert-overlay \
  --auto-device-counts rocm=4,cpu=2 --ngram-storage ram

# 2xRTX 3090 + 2xCPU ExpertOverlay
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --context-length 65536 --only-backends cuda,cpu --only-strategies expert-overlay \
  --auto-device-counts cuda=2,cpu=2 --ngram-storage ram
```

</details>

<details>
<summary>2 CPU sockets (2xCPU TP=2) · Q8_0 · 64K context + inline Dynamic MTP</summary>

```bash
docker run --rm "${COMMON_RUN[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --context-length 65536 --only-backends cpu --only-strategies tp \
  --auto-device-counts cpu=2 --ngram-storage ram
```

</details>

#### Qwen 3.8 Flash Next (QFN, MoE)

Qwen 3.8 Flash Next is certified in parallel on every RC release across `4xMI50`
(ROCm TP=4) and `2xRTX 3090` (CUDA TP=2) for full-vocabulary PyTorch/HF KLD
accuracy, production benchmarks, and 5-phase OpenCode stress. Supply the shared
MTP sidecar (`--mtp-model`) for dynamic speculative decoding.

<details>
<summary>4 ROCm GPUs (4xMI50) · UD-Q4_K_XL · 64K context + shared MTP</summary>

Run QFN `UD-Q4_K_XL` all-GPU across four 32 GB MI50 cards with RAM ngram storage
and the shared Q8_0 MTP sidecar.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --mtp-model /models/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --context-length 65536 --only-backends rocm --only-strategies tp \
  --auto-device-counts rocm=4 --ngram-storage ram
```

</details>

<details>
<summary>2 CUDA GPUs (2xRTX 3090) · UD-IQ1_M · 48K context + Q8_1 KV + shared MTP</summary>

Run QFN `UD-IQ1_M` all-GPU across two 24 GB RTX 3090 cards with Hadamard-rotated
Q8_1 KV cache, RAM ngram storage, and the shared Q8_0 MTP sidecar.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.8-Flash-Next-GGUF/UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00001-of-00003.gguf \
  --mtp-model /models/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --context-length 49152 --only-backends cuda --only-strategies tp \
  --auto-device-counts cuda=2 --kv-cache-precision q8_1 --ngram-storage ram
```

</details>

#### Qwen 3.8 27B (Dense)

Start with one GPU if the model fits. The multi-GPU examples let you try
splitting work within each layer (TP) or placing different layers on different
GPUs (PP). They use an 8K context; the single-ROCm example uses 32K.

<details>
<summary>1 CUDA GPU · 8K context</summary>

Run the entire model on one NVIDIA GPU. This avoids the cost of exchanging
intermediate results between GPUs.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.8-27B-IQ4_XS.gguf --context-length 8192 \
  --auto --only-backends cuda --auto-device-counts cuda=1 \
  --only-strategies single --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic
```

</details>

<details>
<summary>1 ROCm GPU · 32K context</summary>

Run the entire model on one AMD GPU with room for a longer conversation.
This 32K configuration is tested on a 32 GB MI50.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.8-27B-IQ4_XS.gguf --context-length 32768 \
  --auto --only-backends rocm --auto-device-counts rocm=1 \
  --only-strategies single --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic
```

</details>

<details>
<summary>2 CUDA GPUs · tensor parallel</summary>

Both NVIDIA GPUs work on each model layer together. The planner chooses two
available cards and divides the layer's tensors between them.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.8-27B-IQ4_XS.gguf --context-length 8192 \
  --auto --only-backends cuda --auto-device-counts cuda=2 \
  --only-strategies tp --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic
```

</details>

<details>
<summary>2 ROCm GPUs · tensor parallel</summary>

Both AMD GPUs work on each layer together, sharing intermediate results through
ROCm's collective communication library.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.8-27B-IQ4_XS.gguf --context-length 8192 \
  --auto --only-backends rocm --auto-device-counts rocm=2 \
  --only-strategies tp --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic
```

</details>

<details>
<summary>2 CUDA GPUs · pipeline parallel</summary>

One NVIDIA GPU runs the earlier layers and the other runs the later layers.
The planner chooses where to split the model.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.8-27B-IQ4_XS.gguf --context-length 8192 \
  --auto --only-backends cuda --auto-device-counts cuda=2 \
  --only-strategies pp --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic
```

</details>

<details>
<summary>2 ROCm GPUs · pipeline parallel</summary>

One AMD GPU runs the earlier layers and the other runs the later layers.
The planner chooses where to split the model.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.8-27B-IQ4_XS.gguf --context-length 8192 \
  --auto --only-backends rocm --auto-device-counts rocm=2 \
  --only-strategies pp --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic
```

</details>

<details>
<summary>2 CUDA + 2 ROCm GPUs · combined tensor and pipeline parallelism</summary>

Use both GPU vendors in one deployment. The two NVIDIA cards cooperate on one
section of the model and the two AMD cards cooperate on another. The planner
chooses the layer split and the order of those sections.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.8-27B-IQ4_XS.gguf --context-length 8192 \
  --auto --only-backends cuda,rocm \
  --auto-device-counts cuda=2,rocm=2 --only-strategies pp \
  --kv-cache-precision fp16 --mtp --mtp-depth-policy dynamic
```

</details>

#### Qwen 3.6 MoE 35B

This mixture-of-experts (MoE) model uses a subset of its experts for each token.
The GPU examples keep the model on one card. The CPU example shares experts
across two NUMA nodes. All three use an 8K context.

<details>
<summary>1 CUDA GPU · whole model on one card</summary>

Run the model and all of its experts on one NVIDIA GPU, with dynamic MTP enabled.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf --context-length 8192 \
  --auto --only-backends cuda --auto-device-counts cuda=1 \
  --only-strategies single --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic
```

</details>

<details>
<summary>1 ROCm GPU · whole model on one card</summary>

Run the model and all of its experts on one AMD GPU, with dynamic MTP enabled.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf --context-length 8192 \
  --auto --only-backends rocm --auto-device-counts rocm=1 \
  --only-strategies single --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic
```

</details>

<details>
<summary>CPU only · 2 NUMA nodes, typically two sockets</summary>

Use both CPU NUMA nodes on the same machine, with one worker process per node.
Experts can move between them to spread the load more evenly. Select the
Quickstart's CPU-only setup (`DEVICE_ARGS=()`) before running this command.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf --context-length 8192 \
  --mpi-procs 2 --auto --only-backends cpu \
  --auto-device-counts cpu=2 --only-strategies tp \
  --kv-cache-precision fp16 --mtp --mtp-depth-policy dynamic \
  --moe-routed-expert-owner-order ordinal --moe-residency-maintenance dynamic
```

</details>

#### Ornith 1.5 MoE 35B

Ornith is a fine-tune of the Qwen 3.6 MoE family. Download
`Ornith-1.5-35B-Q4_K_M.gguf` for these examples; they all use an 8K context.

<details>
<summary>1 ROCm GPU · whole model on one card</summary>

Keep Ornith and all of its experts on one AMD GPU. This is the simplest
Ornith configuration in the test suite.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Ornith-1.5-35B-Q4_K_M.gguf --context-length 8192 \
  --auto --only-backends rocm --auto-device-counts rocm=1 \
  --only-strategies single --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic
```

</details>

<details>
<summary>2 CUDA GPUs · experts shared across both cards</summary>

The planner splits each expert across both NVIDIA GPUs. The two cards
work on every selected expert together. They form one resident tier, so
there is no destination tier for a promotion or demotion.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Ornith-1.5-35B-Q4_K_M.gguf --context-length 8192 \
  --auto --only-backends cuda --auto-device-counts cuda=2 \
  --only-strategies tp --kv-cache-precision fp16
```

</details>

<details>
<summary>2 ROCm GPUs · experts shared across both cards</summary>

Both AMD GPUs hold a shard of each expert. As in the NVIDIA example, the
planner enables dynamic MTP when the GGUF includes a complete predictor.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Ornith-1.5-35B-Q4_K_M.gguf --context-length 8192 \
  --auto --only-backends rocm --auto-device-counts rocm=2 \
  --only-strategies tp --kv-cache-precision fp16
```

</details>

<details>
<summary>CPU only · 2 NUMA nodes, typically two sockets</summary>

Run Ornith across two CPU NUMA nodes on one machine. Each node has its own
worker process and local expert weights. Use the CPU-only setup
(`DEVICE_ARGS=()`) first.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Ornith-1.5-35B-Q4_K_M.gguf --context-length 8192 \
  --mpi-procs 2 --auto --only-backends cpu \
  --auto-device-counts cpu=2 --only-strategies tp \
  --kv-cache-precision fp16 --mtp --mtp-depth-policy dynamic \
  --moe-routed-expert-owner-order ordinal --moe-residency-maintenance dynamic
```

</details>

#### Qwen 3.5 MoE 122B

This larger model is split across four GGUF files. Download all four
`Qwen3.5-122B-A10B-UD-Q8_K_XL` parts into `MODEL_DIR` and pass the first part
to `-m`, as shown below. Each recipe uses an 8K context and two MPI worker
processes on the same machine.

ExpertOverlay lets different groups of devices hold different experts. The
planner chooses which group runs the main model and generates the answer
(the *continuation*), then uses the other groups for additional expert work.
It also sets their memory budgets. Dynamic movement can promote frequently
used experts to a faster tier. If a tier uses tensor sharding, its
participants share the work of each expert placed there.

<details>
<summary>2 CUDA GPUs + 2 CPU NUMA nodes</summary>

Combine two NVIDIA GPUs with CPU memory and compute on both NUMA nodes.
Choose the NVIDIA Docker setup; CPU access needs no additional device flags.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.5-122B-A10B-UD-Q8_K_XL-00001-of-00004.gguf \
  --context-length 8192 --mpi-procs 2 --auto \
  --only-backends cuda,cpu --auto-device-counts cuda=2,cpu=2 \
  --only-strategies expert-overlay --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic \
  --moe-routed-expert-owner-order ordinal --moe-residency-maintenance dynamic
```

</details>

<details>
<summary>2 ROCm GPUs + 2 CPU NUMA nodes</summary>

Combine two AMD GPUs with the two CPU NUMA nodes. Use the AMD Docker setup;
the planner decides how many experts each group can hold.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.5-122B-A10B-UD-Q8_K_XL-00001-of-00004.gguf \
  --context-length 8192 --mpi-procs 2 --auto \
  --only-backends rocm,cpu --auto-device-counts rocm=2,cpu=2 \
  --only-strategies expert-overlay --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic \
  --moe-routed-expert-owner-order ordinal --moe-residency-maintenance dynamic
```

</details>

<details>
<summary>4 ROCm GPUs + 2 CPU NUMA nodes</summary>

Use four AMD GPUs and both CPU NUMA nodes for expert work. This adds GPU
capacity while still allowing the model to use CPU memory. Choose the AMD
Docker setup.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.5-122B-A10B-UD-Q8_K_XL-00001-of-00004.gguf \
  --context-length 8192 --mpi-procs 2 --auto \
  --only-backends rocm,cpu --auto-device-counts rocm=4,cpu=2 \
  --only-strategies expert-overlay --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic \
  --moe-routed-expert-owner-order ordinal --moe-residency-maintenance dynamic
```

</details>

<details>
<summary>2 CUDA + 4 ROCm GPUs · GPU-only expert placement</summary>

Keep the model's compute on six GPUs. NVIDIA and AMD cards each form their own
group, and auto chooses which group runs the main model. Use the mixed-GPU
Docker setup so both vendors' devices are visible.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.5-122B-A10B-UD-Q8_K_XL-00001-of-00004.gguf \
  --context-length 8192 --mpi-procs 2 --auto \
  --only-backends cuda,rocm --auto-device-counts cuda=2,rocm=4 \
  --only-strategies expert-overlay --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic \
  --moe-routed-expert-owner-order ordinal --moe-residency-maintenance dynamic
```

</details>

<details>
<summary>2 CUDA + 4 ROCm GPUs + 2 CPU NUMA nodes · three tiers</summary>

Use all three types of hardware: NVIDIA GPUs, AMD GPUs, and CPUs. Auto assigns
their roles and memory budgets, and dynamic movement can rebalance experts
within and between the groups. Start with the mixed-GPU Docker setup.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.5-122B-A10B-UD-Q8_K_XL-00001-of-00004.gguf \
  --context-length 8192 --mpi-procs 2 --auto \
  --only-backends cuda,rocm,cpu --auto-device-counts cuda=2,rocm=4,cpu=2 \
  --only-strategies expert-overlay --kv-cache-precision fp16 \
  --mtp --mtp-depth-policy dynamic \
  --moe-routed-expert-owner-order ordinal --moe-residency-maintenance dynamic
```

</details>

#### Qwen 3.6 MoE 35B · cross-host CPU experts

You can also run the main model on a local AMD GPU while remote CPU machines
compute some of its experts. We test this with one and two remote CPU hosts,
using both a saved plan and direct automatic serving.

These examples need a prepared cluster. Each machine must have the matching
Llaminar image and model file, and the containers must be able to communicate
over MPI and SSH. Run the commands inside the GPU host's runtime container,
where `/cluster` contains your hostfiles and is writable for saving plans.
See [MPI cluster setup](#mpi-cluster-setup) below for the prerequisites and an
example hostfile.

<details>
<summary>1 ROCm GPU + 1 remote CPU host · auto plan/apply or direct serve</summary>

Use a hostfile at `/cluster/hosts-1` listing the GPU machine and one remote CPU
machine. `--auto-hosts all` tells the planner to use both hosts.

First set the options shared by planning and serving:

```bash
REMOTE_ARGS=(
  --mpi-hostfile /cluster/hosts-1 --auto-hosts all
  --only-backends rocm,cpu --auto-device-counts rocm=1,cpu=1
  --only-strategies expert-overlay --context-length 8192
  --kv-cache-precision fp16 --mtp --mtp-depth-policy dynamic
  --moe-routed-expert-owner-order ordinal --moe-residency-maintenance dynamic
)
```

To inspect a plan before starting the server:

```bash
llaminar2 plan -m /models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf \
  "${REMOTE_ARGS[@]}" --output /cluster/remote-1.json
llaminar2 serve --config /cluster/remote-1.json
```

Or start the server directly, letting it plan during startup:

```bash
llaminar2 serve -m /models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf "${REMOTE_ARGS[@]}"
```

</details>

<details>
<summary>1 ROCm GPU + 2 remote CPU hosts · auto plan/apply or direct serve</summary>

Use a hostfile at `/cluster/hosts-2` listing the GPU machine and two separate
CPU machines. The planner distributes expert work across all three hosts.

First set the shared options:

```bash
REMOTE_ARGS=(
  --mpi-hostfile /cluster/hosts-2 --auto-hosts all
  --only-backends rocm,cpu --auto-device-counts rocm=1,cpu=2
  --only-strategies expert-overlay --context-length 8192
  --kv-cache-precision fp16 --mtp --mtp-depth-policy dynamic
  --moe-routed-expert-owner-order ordinal --moe-residency-maintenance dynamic
)
```

To inspect and save the plan, then serve it:

```bash
llaminar2 plan -m /models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf \
  "${REMOTE_ARGS[@]}" --output /cluster/remote-2.json
llaminar2 serve --config /cluster/remote-2.json
```

Or let the server plan during startup:

```bash
llaminar2 serve -m /models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf "${REMOTE_ARGS[@]}"
```

</details>

<details>
<summary>Advanced: choose devices and expert tiers yourself</summary>

**Explicit placement when needed**

If you need a specific layout, you can choose devices directly. These examples
reuse the Quickstart Docker options. Check the GPU IDs on your machine before
copying them; the auto recipes handle that selection for you.

**Single device:** `--device rocm:0` or `cuda:0` selects one GPU; `cpu:0` selects
one CPU NUMA endpoint. Bare `--device cpu` selects all local CPU NUMA endpoints.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m "$LLAMINAR_MODEL" --device rocm:0 --context-length 8192
```

**Dense tensor parallelism:** devices cooperate on each layer. The device list
sets the degree; no separate degree flag or forced collective is needed.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m "$LLAMINAR_MODEL" --tp-scope rank_local \
  --tp-devices rocm:0,rocm:1 --context-length 8192
```

For two NVIDIA cards, change the list to `cuda:0,cuda:1` and expose NVIDIA
devices. One native GPU TP group uses one vendor, not a CUDA/ROCm mixture.

**Dense pipeline parallelism:** successive layer ranges run on different
domains. This example requires a dense model with **64 main transformer layers**;
adapt the contiguous, inclusive ranges to your GGUF. MTP sidecar blocks are not
extra pipeline layers.

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m "$LLAMINAR_MODEL" --context-length 8192 \
  --define-domain 'early=rocm:0;scope=rank_local' \
  --define-domain 'late=rocm:1;scope=rank_local' \
  --pp-stage '0=early:0-31' --pp-stage '1=late:32-63'
```

**MoE ExpertOverlay:** distribute whole experts between groups of devices.
Here, two AMD GPUs run the main model and two CPU NUMA nodes provide additional
capacity for expert work:

```bash
docker run --rm "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" "$LLAMINAR_IMAGE" serve \
  -m /models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf --context-length 8192 \
  --expert-tier 'accelerator=rocm:0,rocm:1;priority=0' \
  --expert-tier 'capacity=cpu:0,cpu:1;priority=10'
```

Each `--expert-tier` names a group of devices and gives it an integer priority.
Lower numbers are preferred. In this example, priority `0` selects the GPUs
to run the main model and generate tokens; priority `10` adds CPU capacity.
The names `accelerator` and `capacity` are labels you can choose yourself.
You can also define a single GPU tier without any CPU experts.

Llaminar calculates how many experts fit in each group. To impose a smaller
budget, add `;memory-mb=N` or `;max-experts-per-layer=N` to that tier.
Tier declarations need individual device addresses such as `cpu:0,cpu:1`;
use the IDs present on your host.

Dynamic expert movement is enabled by default. It considers moving busy experts
to faster tiers and spreading work more evenly among devices in the same tier.
Moves are made when their estimated benefit justifies the transfer cost.

Use `--moe-residency-maintenance off` to keep experts in their initial positions,
or `observe` to collect demand information without moving them. The separate
`--moe-routed-expert-owner-order ordinal|random` option chooses the initial
layout. Extra cached copies of experts are controlled by `--moe-hot-expert-cache`,
which is off by default.

With the default dynamic maintenance policy, automatic planning selects
`tensor-sharded` for every MoE model on a
homogeneous GPU TP group owned by one MPI rank when the weights can be
split into native blocks. It also selects this layout for single-request
serving with a GPU TP continuation and a CPU TP expert tier on the same
host. Each tier splits every expert it owns across its participants.
Dynamic maintenance can promote or demote a whole expert, repartitioning
its weights for the destination tier. A single fully resident tier keeps
its experts in place. Startup enables dynamic MTP when the model provides
complete learned predictor weights, either embedded or in a supplied sidecar.
CPU-only automatic TP currently distributes whole experts across sockets.
If you select `observe`, a GPU/CPU plan can collect demand from the sharded
continuation's routing tickets. A single GPU TP tier uses a layout with
per-expert observation support.

On the tuned four-MI50 Qwen Flash Next layout with 640 intermediate columns,
each card owns 160 routed and 160 shared expert columns. Small FP32 reductions
use direct peer transfer when the driver confirms every directed peer link.
Manual placement continues to follow the declared domain policy.
To compare against whole experts on the same GPU tier, use
`--moe-routed-expert-compute apportioned` (or add `;expert_compute=apportioned`
to that tier). The `gate-up-owned-down-columns` alternative requires GPUs
from the same backend and MPI rank.

Domain policy keys identify the expert work explicitly: `expert_compute` chooses
the weight layout, `expert_phase` chooses phase behavior, and
`expert_decode_assignment` / `expert_prefill_assignment` choose row assignment.
`apportioned` distributes complete experts; `tensor-sharded` splits every
expert's matrices across the domain and combines its partial outputs. The tier
limit counts logical experts in either mode. A declared policy still requires
a supported execution path for its topology.

For more tuning options, see `serve --help` and the
[configuration guide](AGENTS.md#run-and-inspect-configuration). To inspect
your explicit layout before serving, add `--dry-run --explain-placement`.

</details>

#### MPI cluster setup

<details>
<summary>Prepare a GPU host and remote CPU hosts</summary>

MPI coordinates the worker processes on your machines. Before using the remote
recipes, prepare each host with the same version of Llaminar and the GGUF at the
same path. You can use the AVX2 image on one host and AVX512 on another, provided
they are from the same release. Set up passwordless SSH between the runtime
containers and make sure MPI can communicate over your private network.

A hostfile lists the machines that may take part. For a GPU host at
`10.10.0.10` and two CPU hosts, the file looks like this:

```text
10.10.0.10 slots=1
10.10.0.21 slots=1
10.10.0.22 slots=1
```

For the one-CPU-host recipe, keep only the first two lines and save it as
`/cluster/hosts-1`. For the two-CPU-host recipe, use all three lines in
`/cluster/hosts-2`. Replace the addresses with your own. Each `slots=1` entry
allows one MPI worker process on that host.

Mount the hostfile into the GPU container and run one of the remote recipes
there. The hostfile describes the cluster; you still need to start and connect
the remote containers and provide their model files. MPI workers must run
inside those containers so they use the same runtime libraries.

For a working example of this setup, the
[Azure cross-host workflow](docs/production-ci.md#azure-resources-for-cross-host-e2e)
prepares VMs, transfers the image and model, runs the remote tests, and manages
the VMs afterward.

</details>

### MPI runtime files

MPI selects the native local-copy mechanism for the installed host and runtime
(for example, CMA on supported Linux hosts). Llaminar preserves explicit native
MPI settings in both self-launched and externally launched jobs; standard MCA
environment or launcher options remain available to the operator.

Llaminar enters its process owner before MPI or model startup. The same owner
retains temporary runtime files and shared-memory backing until the application,
MPI launcher and their local daemon children have exited. Each run uses fresh
private directories, so a reused PID cannot reopen another run's files.

If you launch MPI yourself, keep that launcher's ownership explicit:

```bash
llaminar_mpi_session --session-base /tmp -- mpirun -np 2 -- llaminar2 describe
```

The inner `--` separates native MPI options from application arguments. The
owner sets runtime file locations; MPI `--tmpdir`, location MCA overrides and
exports of those location variables conflict with that ownership and are
rejected. Native `mca_base_env_list` exports are also unsupported in this owned
launch contract; use `-x` for non-location variables. Application arguments after
the native `--` remain untouched. A bare external `mpirun` remains responsible for its own job files;
an application rank never deletes its parent launcher's files or live peers.
Install the matching `llaminar_mpi_session` helper beside Llaminar on each host,
with its `llaminar_mpi_components/mca_schizo_llaminar.so` asset. Owned launches
require this native component built for the selected OpenMPI 4.1.6 ABI. Its
native fork hook publishes each daemon's own temporary/shared roots to that
daemon's ranks; ranks authenticate this publication before MPI initialization.
OpenMPI's default component selection remains intact. An explicit SCHIZO
selector must include `llaminar` (or avoid excluding it); replacing the owned
component search path or disabling dynamic components is rejected.

Project shared-memory creators (ShmemSpin and the two node-local MoE channels)
use regular mmap files inside the authenticated owner directory. Participants
validate the creator's original file identity and exact extent before mapping.
These creators reject an unowned external MPI launch; use the wrapper above.
Native communication-library file lifetimes remain part of their separately
qualified SDK closure.

The default exact process identity policy is `pidfd`. On Linux systems with
proc task-directory descriptor signalling but without `pidfd_open`, explicitly
set `LLAMINAR_MPI_PROCESS_IDENTITY=proc-directory` on the owned launcher or
frontend. This policy requires procfs for the current PID namespace and a
kernel that accepts **readable task-directory descriptors** in `pidfd_send_signal`.
The original proxy and guardian are observed through retained task descriptors,
including zombie detection independent of inherited control sockets. Only a
child authenticated by the sole, wait-owning subreaper can acquire a signalling
descriptor; signals never use bare PIDs. Both policies use the same native MPI
root publication and `waitpid` retirement proof. The explicit policy does not
admit a bare external MPI launch or switch policies on a failed check.

The guardian also handles abrupt application or launcher exits. If the guardian
itself is killed, it cannot certify retirement, so its original private roots
remain for explicit recovery. New runs use different roots; no startup scans or
deletes unrelated files in `/tmp` or `/dev/shm`.

## Benchmarks

Want to see how your own hardware performs? The `benchmark` command loads the
model, warms it up, and measures prompt processing and answer generation.
It uses the same production runtime as the server. Stop other inference jobs
on the same devices before running it.

For an ordered prompt/MTP request sweep under one admitted runtime, use
[`--benchmark-campaign`](docs/benchmark-campaigns.md). It retains one immutable
sampling cohort, validates every input before the first request, and preserves
completed cell JSON files if a later request fails.

### Run a benchmark and save the result

Using your Quickstart settings, this command chooses a layout automatically
and requests up to 256 output tokens from a built-in prompt. It prints a timing
table and saves a JSON report. The next two commands copy the report to your
current directory and remove the finished container.

```bash
docker run "${COMMON_RUN[@]}" "${DEVICE_ARGS[@]}" \
  --name llaminar-benchmark "$LLAMINAR_IMAGE" benchmark \
  -m "$LLAMINAR_MODEL" --context-length 8192 \
  --n-predict 256 --temperature 0 --seed 42 \
  --benchmark-json-output /tmp/benchmark.json

docker cp llaminar-benchmark:/tmp/benchmark.json ./benchmark.json
docker rm llaminar-benchmark
```

To use your own prompt, add `--prompt "your text"`, or put a text file in
`MODEL_DIR` and use `--prompt-file /models/benchmark-prompt.txt`. The benchmark
reads that text directly. Leave enough context space for both the prompt and
the requested output.

<details>
<summary>Run the same benchmark from a source build</summary>

Build in Release mode for representative performance:

```bash
./build_v2_release/llaminar2 benchmark \
  -m models/model.gguf --context-length 8192 \
  --n-predict 256 --temperature 0 --seed 42 \
  --benchmark-json-output /tmp/benchmark.json
```

</details>

Models with complete MTP weights use dynamic MTP by default. Add `--no-mtp` to
measure ordinary decoding and save a separate result for comparison.

`--parallel N` runs the prompt in N requests at the same time and reports their
tokens together. On one CPU, and on the CPU ranks described above, this measures the
same continuous batching as the server. Other runners support it with MTP only and
stop with an error otherwise.

### Read the numbers

- **Prefill tok/s:** how quickly the model reads the prompt. The report gives
  its actual token count, which is usually much smaller than the context limit.
- **Decode tok/s:** how quickly the model generates the answer.
- **Repeated measurements:** by default, one warmup is followed by three timed
  runs. Loading the model and preparing it for inference are excluded.
- **Fresh prompts:** cached prefixes are cleared between runs so each prefill
  measurement processes the whole prompt.

The JSON report includes the individual runs, token counts, generated token IDs,
and selected settings. Check that `success` is true before using a result.

### Repeat a benchmark from its report

`launch_configuration` in the report is a complete configuration file. After an
automatic run it holds the selected layout, so the search is not repeated:

```bash
jq .launch_configuration benchmark.json > launch.json
llaminar2 benchmark --config launch.json \
  --benchmark-json-output repeated.json
```

The file keeps every path and option of the first run, including the report path,
so set a new `--benchmark-json-output`. Environment variables such as
`LLAMINAR_BENCHMARK_ITERATIONS` are not part of it. `runtime_configuration` in the
same report is a record of what ran, including expert placement bound to that
hardware. Do not pass it to `--config`.

<details>
<summary>Repeatable comparisons and more benchmark options</summary>

For a longer sample set, pass `-e LLAMINAR_BENCHMARK_ITERATIONS=5` before the
Docker image name; `LLAMINAR_BENCHMARK_WARMUP_ITERATIONS` controls warmup count.
With a local binary, supply these as ordinary environment variables.

When comparing two builds, keep the model, prompt, output length, context, and
runtime options the same. A saved plan helps keep the device layout fixed:
pass `--config` instead of `-m` and the placement flags, using the plan mount
from the [planning example](#inspect-a-plan-then-apply-it). Include MTP when
creating the plan if you intend to benchmark it.

The examples use `--temperature 0 --seed 42` for greedy sampling. Avoid adding
`--deterministic` just for a benchmark: it also changes kernel selection.
For sampled generation, set `--temperature`, `--top-k`, and `--top-p` explicitly;
the same sampling settings apply with MTP on or off.
Leave profiling and debug options off while measuring throughput.

For offline diagnosis of adaptive MTP decisions, use the bounded
[controller trace replay workflow](tests/v2/unit/mtp/README.md).

For comparisons with other engines, the JSON field
`throughput_tokens_per_sec.decode_after_prefill` excludes the first output
token produced at the end of prefill. Use matching token counts and timing
boundaries in both engines.

See the [llama.cpp comparison workflow](.agents/llama-cpp-comparison/SKILL.md)
for matching workloads and profiling across engines.

</details>

### Release results and reports

The [Latest release & Docker images section near the top of this page](#latest-release--docker-images)
is updated automatically on every vetted release publication and links to the
release, promoted GHCR images (`AVX512`, `AVX2`, `ARM64`), benchmark chart, and
attached KLD, benchmark, and OpenCode certification reports.

<details>
<summary>CI benchmark report recorded in this checkout</summary>

This separate report is updated by benchmark CI and belongs to the source
revision shown below. Use the release links above for the current release's
results. Each configuration's AVX512 result sets the scale for its pair of bars.

<!-- published-benchmarks:begin -->

![Published-image prefill and decode benchmarks](benchmarks/production/published/benchmarks.svg)

Tested image source: [`557f0f97d15d`](https://github.com/Llaminar/llaminar/commit/557f0f97d15d447850b77b7ce4e91bb0663331b3). Both AVX512 and AVX2 passed the full HTTP E2E suite before measurement.
[Exact configurations, image digests and samples](benchmarks/production/published/results.json). This is E2E/benchmark evidence, not full production-image certification.

<!-- published-benchmarks:end -->

</details>

Tagging a protected `master` commit as an RC (`YYYY-MM-DD.N-rc.M` or
`vX.Y.Z-rc.M`) runs parallel Xeon certification across `4xMI50` (`UD-Q4_K_XL`)
and `2xRTX 3090` (`UD-IQ1_M`) covering full-vocabulary PyTorch/HF KLD panels,
production benchmarks, and 5-phase OpenCode stress. Once both lanes pass, the
workflow promotes the vetted `AVX512`, `AVX2`, and `ARM64` GHCR images without
rebuilding, publishes the full GitHub release, untags the RC, updates this
README, and publishes the public docs archive. See the
[production CI guide](docs/production-ci.md) for the release process and the
[testing workflow](.agents/llaminar-testing/SKILL.md) for running its checks.

## HTTP diagnostics

Query lightweight serving statistics while a generation is running:

```bash
curl -s http://localhost:8080/stats | python3 -m json.tool
curl -X PUT http://localhost:8080/stats
```

`GET /stats` reports the admitted model, topology, context and cache budgets;
active/queued requests; cumulative and last-request token counts, timings,
prefix reuse and MTP acceptance; and actual HTTP status-code counts. It reads
bounded host observations and never queries or synchronizes the GPU. The
response lease stays charged until the HTTP writer finishes or disconnects,
even if generation has already released its slot. Independent HTTP capacity
keeps stats and discovery available while generations wait. On pooled CPU
runners, `prompt_cache_key` only labels a group of requests: identical prefixes
are shared whatever their keys. Enabled lookups
count both hits and misses. The per-request `usage.prompt_tokens_details.cached_tokens`
and `prefix_cache.matched_tokens` count restored tokens, not allocated pages.

`resources` contains process RSS/peak RSS, anonymous/file/shared RSS, swap,
threads, open descriptors, CPU time/interval utilization and I/O counters;
host memory, load averages and pressure; cgroup memory limits/events and CPU
counters; and capacity, available space and inodes for the working, model and
enabled cache filesystems. Filesystem figures describe the containing volume;
prefix-tier occupancy remains in `prefix_cache.storage`. RSS, cgroup file cache
and shared-memory mappings describe different scopes and must not be summed.

One background sampler collects these OS observations every five seconds.
GET and PUT only use its cached publication and never trigger or wait for an
OS probe. `resources.collection` reports sample time, age, cadence, attempts,
staleness and the last collection error. A failed refresh retains the last
successful sample with its original timestamp. Unavailable sections are
explicit, rather than reporting zero usage. PUT does not reset OS gauges.

`PUT /stats` starts a new measurement epoch and returns its `epoch` number.
It resets counters and the last-request record without clearing the prefix
cache, changing the model, or interrupting inference. A request already
executing remains visible under `requests.active`, but its eventual outcome
is excluded from the new epoch. `active_in_current_epoch` counts the active
requests that started in the current epoch, making that boundary explicit.
A request that still waits for others is active too, in phase `setup`;
`inference_queue.queued` counts only those.
Uptime and request sequence numbers continue across resets.

With continuous batching (`--parallel` N > 1) several requests
are active at once: `requests.active` is their count, `active_requests` lists
each with its own `sequence`, `phase`, `seconds` and `in_current_epoch`, and
the scalar `active_phase`, `active_sequence` and `active_seconds` describe the
oldest active request. `inference_queue.mode` is `continuous_batching`, or
`one_at_a_time` for a runner without a page pool. `response_buffers`, admitted
`responses`, `accepted_capacity` (running plus waiting), `executing`, `parallel`,
running `active` and `queued` requests follow. `suspended` counts active requests
whose memory older ones needed, `suspensions` all of them so far, and
`committed_bytes` is what `PhysicalMemoryAuthority` granted for responses.

| Field | Meaning |
|---|---|
| `timings.ttft` | Time from chat-route arrival to the first nonterminal model token observed by the handler, including reasoning; measured at native batch publication boundaries |
| `timings.first_output` | Time to the first successfully written SSE text, reasoning or tool delta; role announcements and usage/finish frames do not count |
| `timings.queue`, `service`, `latency` | Route arrival to handler start, handler lifetime including cleanup, and their sum |
| `throughput.prefill_tokens_per_second` | Sum of logical uncached prompt tokens divided by summed prefill wall time, including cache lookup/restore |
| `throughput.effective_prompt_tokens_per_second` | Full prompt tokens divided by the same prefill time, showing cache-assisted effective throughput |
| `throughput.decode_tokens_per_second` | Committed output tokens, including stop tokens, divided by decode/publication wall time |
| `prefix_cache.request_hit_rate` | Requests with a full or partial match divided by eligible lookups |
| `prefix_cache.token_reuse_rate` | Matched tokens divided by requested tokens, weighted across requests |
| `prefix_cache.storage.tiers.ram`, `.disk` | Enabled/initialized state, payload `used_bytes`, `capacity_bytes`, and `utilization_percent`; RAM sums participant bytes, while shared disk archives count once |
| `prefix_cache.storage.churn` | Completed RAM-to-disk demotions, disk-to-RAM hydrations, per-tier capacity evictions, actual disk payload writes and metadata-only backing reuse; each has `operations` and `bytes` |
| `mtp.acceptance_rate` | Accepted speculative draft tokens divided by all attempted draft tokens; rejected transactions do not count discarded suffix tokens |
| `last_request` | Atomically published terminal outcome, with sequence, age in seconds, usage and per-request rates; remains the previous outcome while the next request runs |
| `http.status_codes` | Finished responses from all routes, including errors and stats calls; an SSE generation error can follow HTTP 200 headers |

Cache occupancy remains visible after `PUT /stats`; churn counters start from
zero. A background transfer committed after the reset belongs to the new epoch,
even if its request began earlier. Disabled tiers report zero capacity/usage and
null utilization. Enabled tiers report null usage/utilization until their cache
initializes. The RAM gauge counts installed payload keys; outstanding restore or
writer aliases can retain physical storage after a key retires. The disk gauge
counts active payloads, excluding append history, metadata and retained obsolete
inodes. Per-instance revisions and observation ages describe the owner's last
publication; HTTP polling does not refresh them. Statistics cover the serving
rank and its process-shared archives. Peer-process archive changes appear when
the archive owner next refreshes its index during normal work. No stats request
scans storage, hashes payloads, joins maintenance or contacts remote ranks.

Timing distributions contain sample counts, totals, averages, minima and maxima.
Rates without a denominator and unobserved timings are `null`. Throughput uses
ratios of totals; it never averages per-request rates. Prefill token counts are
logical request-authority observations, not padded or per-device kernel work.
Failed requests without a terminal summary do not invent token/cache counters.
HTTP counts update after transmission, so each stats/reset response enters the
next snapshot. `schema_version`, `epoch`, `snapshot_unix_seconds`,
`collection_seconds` and `last_request.age_seconds` identify freshness and scope.

For debugging or automated checks, the API can also return token IDs and
runtime statistics alongside an answer.

RAM and disk prefix payloads are immutable and carry an opaque version identity.
Reuse checks only that identity, layout and section metadata; it never hashes or
checksums cache payloads. Disk restore reads consumed sections once into their
final RAM owners. Archive format 3 keeps the metadata journal in `.kvcache` and
immutable payload files in the adjacent `.blocks` directory. Durable eviction
unlinks retired payloads immediately; readers retain only their selected inodes.
Compaction copies metadata only, so ongoing writes cannot accumulate obsolete
payload copies while maintenance catches up. Small metadata records retain
integrity checks. Older formats are rejected intact; use a fresh cache directory
when upgrading the archive format.

<details>
<summary>Request token IDs, prefix-cache statistics, and MTP details</summary>

Non-streaming `/v1/chat/completions` requests may include
`"return_token_ids": true` to receive the actual templated prompt IDs and committed
completion IDs, including framing/stop tokens. Counts agree with `usage` even
when displayed text omits those tokens.

`"return_runtime_summary": true` independently adds the completed request's
prefix-cache and MTP observations. Both options are rejected for streaming
requests; ordinary responses omit these diagnostic payloads. The summary is
available without enabling profiling or INFO logging.

Within `prefix_cache`, `hit` and `partial_hit` are mutually exclusive.
Optional `expert_movement` records are cumulative over `model_lifetime`, not
per-request deltas: do not sum successive responses. Movement axis and physical
transfer direction are distinct; unknown ranks are `null` and estimated weight
bytes are labeled as estimates. Export reads the existing immutable journal
without driving maintenance.

</details>

## Development

### CI and branch approvals

PRs into `master` build AVX512 and AVX2 test images in parallel on separate
self-hosted runners (alongside the native ARM64 check). Each runs the complete
device-free Unit suite and the host lane of production preflight; all three
checks and owner approval are required. AVX2 also runs every hardware-supported
production preflight test in a separate GPU container, including CUDA, ROCm,
mixed-backend and exclusive lanes. Explicit hardware requirements record
unavailable topologies as unqualified; missing GPUs, selected-test failures and
skips block the gate. After merge to `master`, standard GitHub-hosted Ubuntu
runners build the AVX512, AVX2, and ARM64 Release runtime images in parallel and
publish `master`, `master-avx2`, `master-arm64`, and source-SHA tags. Tagging a
protected `master` commit as an RC (`YYYY-MM-DD.N-rc.M` or `vX.Y.Z-rc.M`) triggers
parallel Xeon certification (`4xMI50` ∥ `2xRTX 3090`: KLD, benchmark, and 5-phase
OpenCode), automatically promotes all three vetted GHCR images to the full
release tag, publishes the GitHub release, untags the RC, and updates `README.md`
and public docs. Different PRs can run concurrently; a new `master` push cancels
any older image build. See [the CI workflow](docs/production-ci.md).

### Build from source

The recommended development environment is the repository's
[devcontainer](.devcontainer/README.md). It supplies the toolchains and patched NCCL. The local build command below
prepares RCCL from the same pinned sources and settings as the runtime image. Open it in VS Code and run
the Build Release or Build Integration task, or follow the
[terminal/SSH workflow](.devcontainer/SSH_CODEX.md).

For a Release build inside that environment:

```bash
LLAMINAR_NINJA_BIN="$(command -v ninja)"
cmake -B build_v2_release -S src/v2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMINAR_BUILD_RCCL_FROM_SOURCE=ON \
  -DCMAKE_MAKE_PROGRAM:FILEPATH="${LLAMINAR_NINJA_BIN}"
cmake --build build_v2_release --parallel
```

Use a separate `build_v2_integration` tree with `CMAKE_BUILD_TYPE=Integration`
for instrumented tests. Configure and build with the devcontainer's same Ninja
executable; alternating versions can cause needless full rebuilds. See
[AGENTS.md](AGENTS.md#build) for native-build dependency requirements and gates.

To build a local full-backend runtime image instead of pulling GHCR:

```bash
scripts/docker/build-runtime-image.sh --cpu-isa AVX512 --tag llaminar:local
```

Use `--cpu-isa AVX2` for an AVX2 image. A local image is not CI-certified merely
because it built successfully.

### Linux ARM64 runtime

On DGX Spark, use the native ARM64 CPU and CUDA image. The runtime includes
CUDA code for GB10 (`sm_121`) and baseline NEON CPU kernels.

```bash
docker pull ghcr.io/llaminar/llaminar:master-arm64
docker run --rm --gpus all ghcr.io/llaminar/llaminar:master-arm64 --help
```

To build the same runtime locally on an ARM64 host:

```bash
scripts/docker/build-runtime-image.sh --variant cuda --cpu-isa NEON --tag llaminar:spark
```

### AArch64 portability checks

The native macOS inference runtime is incomplete.
The compiler envelope selects NEON on AArch64 without x86 flags. Native vector,
SwiGLU, RoPE and anchored AQ8 key primitives have focused numerical tests;
grouped prepared projections cover the quantized source catalog. Complete
factory/arena wiring, other attention/kernel families and the Linux-specific
memory, topology and MPI lifecycle still need porting to macOS.

To build the focused device-free checks on an Apple Silicon Mac with Xcode
Command Line Tools, CMake/CTest 4 or newer, Ninja, Python 3, GoogleTest, OpenMP,
MPI headers/libraries and optional ccache installed (Homebrew packages:
`cmake ninja python googletest libomp open-mpi ccache`). Test builds require
CTest's actual timeout-owner JSON properties; runtime signal support in older
CTest versions alone does not satisfy that evidence contract. Container tool
pins are owned by `scripts/docker/install-system-deps.sh`.

```bash
OMP_PREFIX="$(brew --prefix libomp)"
cmake -S tests/v2/portability -B build_arm_portability -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_MAKE_PROGRAM:FILEPATH="$(command -v ninja)" \
  '-DOpenMP_CXX_FLAGS:STRING=-Xpreprocessor -fopenmp' \
  -DOpenMP_CXX_INCLUDE_DIR:PATH="${OMP_PREFIX}/include" \
  -DOpenMP_CXX_LIB_NAMES:STRING=omp \
  -DOpenMP_omp_LIBRARY:FILEPATH="${OMP_PREFIX}/lib/libomp.dylib"
cmake --build build_arm_portability --parallel
ctest --test-dir build_arm_portability --output-on-failure --parallel
```

This test-only project compiles production primitive/projection/attention-key
leaves and shares their registrations with the normal Unit/preflight gates.
The ownership-header regression uses the real MPI SDK without initializing MPI;
it does not qualify the production session runtime's separate ABI requirements.
It is not a server build or the complete production gate. `LLAMINAR_CPU_ISA=NEON` names a
compiler envelope, not a complete inference capability. A separate build with
`-DLLAMINAR_CPU_ISA=NEON_DOTPROD` exercises signed dot-product instructions on
hardware that advertises them, and `-DLLAMINAR_CPU_ISA=NEON_I8MM` adds the
Int8 matrix-multiply (SMMLA) extension, for example on DGX Spark (GB10). An
I8MM binary refuses to start without native I8MM; its arithmetic level and
runtime spelling remain `neon-dotprod`, because SMMLA publishes the same exact
integer sums. Incompatible architecture/ISA selections fail;
runtime diagnostic requests (`LLAMINAR_ISA_LEVEL=neon` or `neon-dotprod`) must
also fit the compiled envelope and native capabilities. They never downgrade
an unsupported request to scalar. The
[native ARM kernel plan](docs/v2/projects/2026-11/ARM_CPU_INFERENCE_KERNEL_PLAN.md)
tracks the full numerical, runtime, exact-overlay and `Perf__` qualification scope.

For isolated AQ8 codec tuning, this build also exposes the canonical `Perf__`
target. Run timing separately from CTest/profilers; it is not full inference or
the final ARM performance gate:

```bash
cmake --build build_arm_portability --parallel --target v2_perf_cpu_attention_key_q8
./build_arm_portability/v2_perf_cpu_attention_key_q8 \
  --head-dim 128 --heads 128 --iterations 1000 --workers 1 \
  --isa neon --operation encode
```

Use `decode` for reconstruction and 64/128/256 for the physical head width.
Explicit ISA requests must match the compiled/native instruction family.

### Projection arithmetic diagnostics

Qwen GDN MoE alpha/beta projections with floating-point source weights use
FP16 weights and activations with FP32 accumulation by default. Quantized
controls keep their original arithmetic policy. For a Q8_0 control, that
policy decodes the source into FP32 weights. Dense models retain native
arithmetic because matched canaries found higher decode KL with half alpha/beta operands. CUDA and ROCm
use the same model scope. The default policy is
`LLAMINAR_GDN_PROJECTION_ARITHMETIC=fp16_moe_alpha_beta`.
QKV, Z and output projections retain their native weights and arithmetic.
The explicit `fp16_alpha_beta` policy requires floating alpha/beta weights
and selects half controls for both dense and MoE experiments.
Select `native` explicitly for the original arithmetic; `fp16` applies half
operands to all GDN projections and `fp32` selects full floating operands.
Router precision and Q8 expert GEMM stay unchanged. Planning, prepared engines
and prefix-cache identity include the selected policy.

For Qwen Flash Next, keep `fp16_moe_alpha_beta` when comparing router precision
alone; selecting `fp16` additionally applies half operands to QKV, Z and output
projections. Both retain FP32 accumulation and recurrent-state arithmetic.
Full floating GDN policies cannot be combined with the QFN QKV or GDN-output
`two_term_q8` diagnostics, which require original native quantized operands.

### QFN hyperconnection activation correction

`LLAMINAR_QFN_HC_UP_ACTIVATION=single_q8|two_term_q8` selects the
activation approximation for quantized HC-up projections. The default is
`two_term_q8`; select `single_q8` explicitly to use one activation term.
TwoTerm quantizes
both the primary activation and its residual, applies each to the same original
prepared weights, and adds the two completed results. Every canonical NativeQuantised
source format retains its original weight values, codebook, scales and minima;
no weight requantization is introduced. CPU, CUDA and ROCm use the same policy.
Original FP32, FP16 and BF16 HC weights retain their native floating operation
and do not reserve Q8 correction buffers. The policy is fixed before admission,
participates in graph and prefix-cache identity, and does not change HC-down,
GDN, attention-output or expert arithmetic.

### Router arithmetic diagnostics

Qwen Flash Next (`qwen4exp`) defaults to FP16 router weights and hidden
operands with FP32 accumulation on CPU, CUDA and ROCm. Its GDN default remains
native QKV, Z and output projections with FP16 alpha/beta controls. Other model
families retain their existing native router default. Explicit
`LLAMINAR_MOE_ROUTER_ARITHMETIC=native` restores the native router diagnostic;
`fp16` and `native_hadamard32` remain explicit choices for every family. Planning,
prepared weights, startup observations and prefix identity use the resolved
policy, so omitted QFN routing and explicit `fp16` share the same identity.

`LLAMINAR_MOE_ROUTER_ARITHMETIC=fp16` selects FP16 weights and hidden operands
with FP32 accumulation and routing reductions on CPU, CUDA and ROCm. It can
be used independently or together with
`LLAMINAR_GDN_PROJECTION_ARITHMETIC=fp16`. Quantized expert GEMMs still consume
the original hidden state through their own Q8 activation preparation.

For FP32 router source weights, the native CUDA policy uses FP32 routing in
ordinary prefill and Q8 routing in decode and serial-equivalent verification.
The native ROCm policy uses Q8 in both phases. These router choices are separate
from the Q8 activation arithmetic used by quantized expert GEMM.

`LLAMINAR_MOE_ROUTER_ARITHMETIC=native_hadamard32` rotates floating source
router weights and activations together before their first Q8 conversion.
It leaves floating router paths unchanged and restores the original activation
basis for expert GEMM. Already quantized source weights are not requantized.

CUDA Q8 prefill uses INT8 tensor cores with exact INT32 block products and
the serial router's FP32 reduction tree. Tiles depend on the complete M/N/K
geometry and GPU block capacity. Sparse output grids cooperate across K with
an exact shared-memory tree; dense grids group output tiles and minimize tails.
Power-of-two K specialization is independent of model, expert count and batch
size. Larger batches retain tensor cores. Decode and MTP verification retain
their serial-equivalent Q8 kernel.

For an explicit CUDA comparison using Q8 in both phases, select
`LLAMINAR_CUDA_MOE_ROUTER_PREFILL=q8`; its default is `fp32`.
The Q8 prefill option requires enabled Q8 routing and an FP32 prepared router
gate. An incompatible floating operand override is rejected. Pair this option
with `native_hadamard32` to rotate both CUDA phases. Prefix-cache identity
includes both choices. Compare full-model accuracy and phase throughput before
choosing an arithmetic policy; lower router error alone does not guarantee
lower final-logit divergence. `src/v2/utils/DebugEnv.h` owns these diagnostic
settings.

### Diagnostic MoE ordinary-prefill route transport

`LLAMINAR_DIAGNOSTIC_MOE_PREFILL_ROUTE_TRANSPORT=mapped_sparse` or
`native_collective` explicitly selects the existing transport for ordinary
prefill in a rank-local multi-GPU ExpertOverlay continuation. The default is
unchanged. Rank startup reads the key through `DebugEnv` once and copies the
parsed enum into the existing phase-aware graph configuration; environment
changes and request reset cannot alter retained graphs. Decode, grouped MTP
verification, and MTP sidecars keep the actual topology's default transport.

This is an opt-in diagnostic for matched capture/byte/economy experiments,
not a calibrated production policy. It preserves driver P2P facts and the
existing transfer owner; it adds no kernel or automatic error path. A native
collective cannot span CUDA and ROCm. Empty/unknown values, incomplete topology,
unsupported Rank layouts, and conflicting preselected policies fail explicitly.
Unset the variable before starting a new process to return to normal selection.

### NativeQuantised exact collection

`scripts/refresh_native_quantised_dispatch_tables.sh` selects modern model
work by default: Qwen3.5, Qwen3.6, explicit Qwen3.8 identities, QFN, and
physical shapes shared with those families. It excludes Qwen2.5/Qwen3-only
new jobs without removing runtime support or installed exact keys. The source
catalog currently declares no explicit Qwen3.8 geometry; collection does not
invent it. Modern `--surface all` covers decode/MTP and routed experts;
ordinary dense-prefill collection is parked.

`--resume` preserves the saved model scope and original evidence identities.
Use `--model-scope all-retained` for an explicit full retained inventory, with
a separate output directory when changing scope. CPU
`--reuse-completed-root PATH` authenticates compatible completed owner receipts
and collects missing jobs; it preserves their original producer and raw data.
For CUDA/ROCm `--surface decode` (including MTP), the same flag retains
completed shapes from an original native collection or superset when its exact
producer, published hardware context, serial policy, phase, formats, device
ordinals and timing floors match. Original raw artifacts and context remain
receipt-bound; only missing shapes launch. `--resume` revalidates those original
references. Pre-install M1 timings cannot be relabeled as clocks of a later
rebuilt producer. Historical routed-MoE receipts omit actual hardware identity,
so their cross-root reuse is inadmissible; resume their original corpus instead.

### Optional corpora

Ordinary checkouts, builds, Docker images, and Unit/preflight tests do not
require downloading large corpora. Published data lives in
[Llaminar/corpora](https://github.com/Llaminar/corpora), pinned by the optional
`corpora/` submodule. Fetch only what your task needs:

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init -- corpora
git -C corpora lfs pull --include '<family>/<selected-generation>/**' --exclude ''
```

Use the directory names recorded by the selected corpus generation; source
renames do not rename already published data artifacts. Publish corpus payloads
in that repository, then update the source gitlink; do not add them to the
source tree or Docker build context.

## Llaminar Architecture

### Persistent Cooperative Megakernel Architecture

Rather than dispatching fragmented per-operator kernel chains for every norm,
projection, activation, router, and residual add, Llaminar's execution engine is
built around **persistent cooperative per-layer megakernels** for both
**prefill** and **decode**.

Between mandatory graph boundaries (cross-device collectives, standalone
attention/KV-cache stages, or declared heterogeneous boundaries), each layer
collapses participant-local compute into resident cooperative launches backed by
an arena-owned overlaid scratch bank — eliminating inter-op kernel launch
overhead and intermediate global-memory round-trips:

* **Decode megakernels:** Each layer splits cleanly across two resident
  cooperative launches around the attention/collective boundary:
  1. **Pre-attention megakernel** — norms, residual/hyperconnection
     projections, Q/K/V/gate projections, and self-contained linear/recurrent
     state updates (e.g. GDN).
  2. **Post-attention / FFN / MoE megakernel** — residual write, norm/HC read,
     router + top-k + active-expert dispatch, shared and routed
     Gate/Up/SwiGLU/Down projections, and deterministic fixed-order route fold
     and gated combine — including grouped MTP verification with serial-row byte
     equivalence.
* **Prefill megakernels:** Apply the same persistent cooperative structure
  across chunked live rows using tensor cores / matrix instructions where
  supported. Self-contained recurrent/linear layers fuse pre-attention through
  output projection into a single resident launch, while attention layers fuse
  cleanly around sparse/flash attention and preserve linear long-context scaling
  (64K+).
* **Complete codebook coverage & zero register spills:** Every megakernel
  supports all NativeQuantised codebooks (plus floating weight encodings) with
  compile-time specializations for hot codebook pairs backed by a complete
  general entry point — never an automatic fallback to unfused stages — and is
  enforced to compile with **zero register spills** across shipping GPU targets.
* **Capture-safe, live-work, and backend-symmetric:** Megakernels execute inside
  complete captured CUDA/HIP graphs on explicit non-null streams with pre-bound
  persistent workspaces, device-read live row counts, fixed-order deterministic
  reductions, and symmetric execution across CUDA, ROCm, and NUMA/SIMD-aware
  CPU backends.

Llaminar pairs this megakernel engine with a declarative compute graph that
assigns work across one device, multiple GPUs, CPU sockets, or clusters of
machines.

<details>
<summary>How model graphs, MPI, collectives, and GPU capture fit together</summary>

Llaminar V2 is a kernel-centric inference runtime for CPU, CUDA, ROCm, and
mixed-vendor deployments. Model-specific graph builders declare the exact compute
stages needed for a forward pass, and the runtime binds those stages to devices,
buffers, NUMA nodes, MPI ranks, and collective backends.

The high-level pipeline is:

```text
CLI/YAML
  -> OrchestrationConfig
  -> RankExecutionPlan
  -> GraphConfig
  -> DeviceGraphOrchestrator / RankOrchestrator
  -> ComputeGraph
  -> DeviceGraphExecutor
```

`OrchestrationConfig` is the user-facing plan: devices, tensor parallelism,
pipeline stages, backend preference, batch shape, sequence limits, and model
path. `ExecutionPlanBuilder` turns that into a per-rank `RankExecutionPlan`
with parsed runtime values, local device assignments, pipeline ranges, shard
ownership, and the NUMA node for that rank. From there, model-specific config
builders create a `GraphConfig`, and the runtime chooses either a
`DeviceGraphOrchestrator` for one device or a `RankOrchestrator` for local
multi-device tensor or pipeline parallelism.

Prompt tokenization uses the GGUF's declared byte-BPE pre-tokenizer (`qwen2`,
`qwen35`, `llama-bpe`, or `gpt-2`) and preserves its Unicode and whitespace
boundaries before merging. Qwen policies apply their declared NFC normalization,
including canonical composition of accented characters. Missing or unsupported
policies fail admission. CMake fetches pinned PCRE2 and utf8proc source archives
and links them statically; serving needs no additional Unicode runtime packages.

### MPI, NUMA, and CPU Scaling

OpenMPI and libnuma are hard runtime dependencies. Llaminar treats CPU sockets
as first-class execution domains, not as a flat pile of cores. Each MPI rank is
planned with an explicit host, rank id, socket/NUMA assignment, and shard
contract. The launcher bootstraps MPI, configures OpenMP placement, pins work
to sockets, and uses NUMA-aware allocation so CPU weights and activation pages
live where the kernels that consume them run.

Cross-socket work uses the same distributed execution model as cross-rank work:
local compute stages produce partial results, then collective stages reconcile
them. CPU tensor parallelism uses MPI collectives such as `MPI_Allreduce`,
`MPI_Allgather`, and variable-count gather stages to combine row-parallel
projections, logits shards, or pipeline handoffs. NUMA binding is considered a
correctness and performance contract. If model-page binding is requested and
cannot be applied or verified, Llaminar fails instead of silently accepting
remote-memory execution.

### Graphs and Compute Stages

Model execution is represented as a declarative `ComputeGraph`: a DAG of
`IComputeStage` nodes with named inputs, outputs, dependencies, and device
placement. Stages are the unit of real work. Examples include embedding, RMS
norm, fused QKV projection, RoPE, KV-cache append, attention, SwiGLU, residual
add, LM head projection, all-reduce, all-gather, and pipeline send/receive.

The graph system is model-agnostic. `GraphBuilderRegistry` maps an architecture
name such as `qwen4exp`, `deepseek4`, `deepseek41`, or `nemochonk` to an `IGraphBuilder`, while
`SchemaFactoryRegistry` provides the weight sharding and stage schema for that
architecture. Adding a model means registering a schema and graph builder; the
orchestration, MPI, memory, and collective layers remain shared.

`DeviceGraphExecutor` runs the graph through a common stage loop controlled by
`StageRunPolicy`. That loop handles buffer coherence, device uploads, output
ownership, validation, profiling, snapshots, and collective interception. This
keeps prefill, decode, parity testing, and fast cached decode on the same
execution semantics, with different policy knobs rather than separate
hand-written pipelines.

### Collectives Across CPU, CUDA, and ROCm

Graphs declare collectives abstractly. A model graph says "all-reduce this
buffer" or "all-gather these logits"; it does not hardcode MPI, NCCL, RCCL, or
host staging. At execution time, `CollectiveContext` and `BackendRouter` inspect
the participating devices and select the concrete backend.

- CPU and cross-node collectives use OpenMPI.
- Same-vendor CUDA groups use NCCL.
- Same-vendor ROCm groups use RCCL.
- Heterogeneous CPU/GPU or CUDA/ROCm paths use the available host or direct
  transfer path selected by the router.

This is what lets a single Llaminar process run CPU-only, CUDA-only,
ROCm-only, or mixed CUDA+ROCm inference. Tensor-parallel domains can be local
to a rank, spread across ranks, or composed with pipeline-parallel stages. The
graph sees the same logical collective stages in each case; only the runtime
routing changes.

### GPU Graph Capture

Prefill uses captured chunks of at most 512 tokens by default, independently
of the full KV context limit. Use `--prefill-max-bucket-size 1024` (or another
positive row count) to select a different maximum. Smaller chunks reduce
activation/workspace VRAM; larger chunks may improve prefill throughput.
The option replaces the startup `LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES` list with
the canonical buckets up to that size, including the exact requested endpoint.
Without the option, an explicit environment bucket list remains authoritative.

ExpertOverlay's separate `--moe-overlay-prefill-segment-rows` limit may further
bound its chunk size; raise both limits to request larger overlay segments.

**DeepSeek-V4 Hopper arithmetic.** No DeepSeek-specific arithmetic switches are
needed. Before pricing weights and workspace, the planner checks the entire
local tensor-parallel cohort, source encodings and shard geometry. Eligible
Hopper shards use grouped BF16 routed prefill, a three-product compensated
BF16 HC mixer and shared FP8 weights (also used in decode). Both prefill and
decode round Hadamard indexer queries and keys through BF16 to E4M3 with one
power-of-two scale per head. The 132-byte keys cost 336 MiB more per card at
1,048,576 tokens. Other placements, including hosted CPU experts and retained
verifiers, use the original 68-byte MXFP4 keys.

Graph capture and prefix identities distinguish the arithmetic families.
See [prefill measurements](docs/v2/projects/2026-12/DEEPSEEK_V4_PREFILL.md)
and [accuracy limits](docs/v2/projects/2026-12/DEEPSEEK_V4_ACCURACY.md).
On two H100 NVLs, median cold 32K engine prefill measured 2.004 s with both
row limits at 16,384 and 256-token prefix blocks. The 1,152-answer panel met
the predeclared non-inferiority margin against vLLM. Neither result transfers
to the [mixed CUDA TP and CPU expert configuration](docs/v2/projects/2026-12/DEEPSEEK_V4.md).
Both measurements use ordinary decode. [Speculative decoding](docs/v2/projects/2026-12/DEEPSEEK_V4_SPECULATIVE.md) runs on two CUDA cards and turns on
by itself for a target with an embedded BF16 drafter on two Hopper cards; `--no-mtp` turns it off.

Production GPU inference uses retained captured graphs, including compatible
NCCL/RCCL collectives. Request reset publishes new execution state without
rebuilding the topology. Token positions, KV-cache counters, routing, sampling,
and MTP verification remain device-owned during execution.

Homogeneous GPU execution uses complete captured generation transactions.
CUDA can express conditional MTP execution within its parent graph. HIP uses
retained transaction graphs selected by a small immutable scheduler ticket:
the device chooses the next transaction, and the host submits it without
becoming an authority for model or sampling state.

Segmentation is reserved for declared heterogeneous device/collective
boundaries that cannot share one native graph. An unsupported capture
configuration is an error, not a reason to silently switch to eager inference.

The result is one execution model that scales down to a single CPU socket and
up to heterogeneous multi-GPU, multi-socket, and multi-rank deployments while
keeping placement, collectives, and graph replay explicit.

</details>

## The Llaminar Philosophy

* Tensors want to be open and free: so is Llaminar.
* Tensors want to be sliced, sharded, and pipelined: Llaminar lets them be.
* Tensors want to run on a variety of hardware types without artificial handicaps: Llaminar helps them to do so.

## Activation precision

Production inference currently supports FP32 model activations only.
`--activation-precision fp32` is the default; other activation modes fail as
unimplemented. KV-cache precision and model/expert weight formats are separate
settings and retain their own supported formats.

### QFN GDN QKV arithmetic diagnostic

`LLAMINAR_QFN_GDN_QKV_ACTIVATION=single_q8|two_term_q8` selects the
activation operand precision for original main-decoder GDN mixed-QKV
projections. The default remains `single_q8`. This setup-only setting is
independent of the HC-up, GDN-output and FA-output activation selectors and
of `LLAMINAR_GDN_PROJECTION_ARITHMETIC`. The explicit `two_term_q8` arm
requires the complete unchanged original native quantized matrix, one request's
authenticated query rows and the existing prepared-weight/workspace owners;
partial dense TP and converted GDN weight representations are rejected.
It does not select FA, predictor, Z, alpha or beta arithmetic. This diagnostic
introduces no default or model-qualification promotion; focused backend and
canonical numerical qualification remain required.

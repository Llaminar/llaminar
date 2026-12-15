# Two-host GPU/MPI round-trip experiment

This opt-in, core-free **diagnostic** compares explicit physical buffer policies
under the same retained GPU program. It is not a production collective, a PMA
admission receipt, a general topology implementation, or a model benchmark.
The original production MPI session-owner sources are built and reused; there
is no private process-retirement implementation.

## What is timed

Two original MPI ranks, on two physical hosts, each own their actual local GPU.
One retained cooperative CUDA graph runs all transactions on each GPU:

1. The initiating GPU produces a changing, exactly representable FP32 payload.
2. It release-publishes readiness only after every writer's system fence.
3. The host MPI follower sends exactly the requested bytes, without computing
   values, reading GPU counts, launching per-message kernels or copying tensors.
4. The peer GPU validates the epoch/payload, adds its local FP32 contribution,
   consumes the result, and publishes its return payload.
5. The initiating GPU validates and consumes the returned reduction result.
6. Every source buffer waits for its exact MPI send retirement before reuse.

Per-transaction device-global-timer durations cover the **complete round trip**,
including protocol waits, GPU production/reduction/consumption, and identical
validation overhead. They are not one-way network latency. Samples from the
non-initiating GPU are not used to estimate cross-device clock intervals.
Allocation, poisoning, capture, setup joins, terminal D2H result collection,
guard checks and teardown are outside those durations. No allocation, explicit
CUDA copy, host numeric reduction, host callback or synchronization occurs per
transaction. The final stream synchronization is a diagnostic retirement bound.
MPI/provider internals must be audited separately for implicit staging/sync.

The cooperative program is synthetic and has bounded resident workers with
live-sized grids. It does not prove progress alongside production model graphs
or authorize a persistent waiter that starves other GPU work. The consumer is
simple arithmetic, not a full inference layer. Keep these limits in any report.

## Explicit candidates

- `mapped`: cached `cudaHostAllocMapped` pages, directly accessed by the GPU and MPI.
- `write-combined`: CUDA mapped write-combined pages; separate cache-policy candidate.
- `registered`: aligned ordinary system-memory pages registered with CUDA.
- `device`: `cudaMalloc` buffers; requires **functional CUDA-aware MPI**, otherwise
  the program fails as unqualified before allocation. There is no fallback.

The first three can still use NIC RDMA. Conversely, CUDA awareness alone does
not prove GPU-direct RDMA: retain actual UCX protocol and native transport
observations. Memory aliasing on a coherent integrated GPU does not prove every
allocation is NIC-registerable or has the same cache behavior.

Native allocations here are isolated test-fixture infrastructure. The selected
production endpoint must subsequently use TransferEngine, physical memory
admission, authenticated rank plans, retained lifecycle and live-work contracts.
Do not copy this fixture's allocation or polling code into serving unchanged.

## Build and device-free tests

```sh
cmake -S tests/v2/performance/transfer/mpi_roundtrip -B /tmp/roundtrip-host \
  -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_MAKE_PROGRAM:FILEPATH="$(command -v ninja)"
cmake --build /tmp/roundtrip-host --parallel
ctest --test-dir /tmp/roundtrip-host --output-on-failure --parallel
```

For the native build, explicitly select the real CUDA architecture, selected
MPI compiler, matching CUDA host compiler, and the source checkout containing
`src/v2/utils/MPISessionOwner.cpp`. Use `ROUNDTRIP_GPU=ON` and
`LLAMINAR_SOURCE_ROOT=/exact/source/root`. No default-stream, split-compile or
fast-math workaround is enabled; ptxas spills are fatal. Compile the canonical
shipping architecture set as well as the native target before publishing kernel
resource claims. `build-identity.json` identifies the kernel and contract sources.

The exact command-line contract is:

```text
mpi_gpu_roundtrip CANDIDATE BYTES WARMUP SAMPLES ROOT WORKERS OUTPUT_PREFIX
```

`WORKERS` is an explicit positive resident-worker cap or `all` (one worker
per SM). Actual grids remain bounded by live payload work and proven cooperative
residency. Compare one-block small-message latency against wider prefill workers
in separate matched campaigns, never different grids for competing allocations.

Both hosts must have the same executable/dependency closure and corresponding
writable output mount. Original MPI rank count must be two with one rank per
physical host; using two aliases of one Spark GPU is rejected. This fixture
restriction does not constrain Llaminar's supported topologies.

## RDMA experiment launch

Use `run_campaign.py --help` for the retained argument interface. Supply the
built `llaminar_mpi_session`, binary, MPI executable, matching `--daemon` (`orted`),
original hosts and SSH agent. The driver also wraps the remote launch agent with
`llaminar_mpi_session --mpi-daemon --session-base /tmp -- .../orted`, so each
physical daemon receives its own authenticated roots. Wrapping only the local
`mpirun` leaves the remote daemon without that ownership and is rejected.
The SSH agent must enter the corresponding container on the actual remote host. Preserve host-key verification and use narrow experiment-only credentials;
remove any temporary authorization after retiring the experiment.

The containers require the actual `/dev/infiniband` devices and adequate locked
memory limits, alongside the GPU. Keep private IPC; shared IPC requires matching
PID identity. Never change host drivers or network configuration merely to
force a benchmark through. Use the existing observed RDMA interface identities.

`UCX_TLS=rc,self` and explicit `UCX_NET_DEVICES` constrain a host-memory test to
its selected RDMA ports. A CUDA-aware test additionally needs the CUDA memory
transports (`rc,self,cuda`). A `device` campaign requires
`--gpu-direct-rdma yes`, and the binary rejects a device that reports no GPUDirect
RDMA support. Still authenticate the actual message protocol: even UCX's `yes`
setting does not prevent its higher-level protocol from choosing CUDA staging.
A `cuda_copy → network → cuda_copy` trace is an **unqualified direct-device
attempt**, regardless of correct output, and cannot enter the winner comparison.
Neither campaign may silently select TCP for its data plane.
The script binds one CPU core per rank and records every command and UCX option.
`--rndv-threshold 0` is an explicit rendezvous experiment, not a universal claim
that eager protocols are slower. Run the default/eager policy as a separately
named comparison where beneficial. Likewise compare one rail versus both rails
under explicit settings; do not equate port count with doubled bandwidth.

First use an untimed protocol-observation run with `UCX_LOG_LEVEL=info` and
`UCX_PROTO_INFO=y`. Keep the loaded-library versions, selected physical devices,
message memory types and applicable size ranges. For canonical timings, verbose
protocol logging is disabled. Raw NIC counter deltas are useful corroboration,
not a substitute for distinguishing payload from metadata or other jobs' traffic.

The campaign rotates/reverses candidate order and measures both initiating
ranks. It retains raw per-transaction CSVs on the initiating host, each exact
command, logs, validated rows and per-size/direction summaries. Collect evidence
from **both hosts**. A selected candidate failure stops the campaign rather than
quietly reporting timings from the remaining candidates. Overlapping trial ranges
are reported as unresolved, not declared a clear winner. A winner at 16 KiB need
not win at prefill sizes; retain those distinct results and compare the eventual
production workload before installing a dispatch policy.

## Isolated CUDA-aware dependency attempt

`build_experimental_mpi.sh /absolute/experiment/root` builds UCX 1.16.0 and
OpenMPI 4.1.6 in that root only, with archive SHA256 checks. Download the named
archives from their official releases into `deps-src/` first. It does not replace
system/image libraries or modify drivers. Use the resulting stack for **both**
mapped and device candidates; comparing different MPI versions alone does not
isolate allocation-policy cost.

CUDA 13 compatibility adjustments are explicit: the UCX driver function-pointer
spelling uses the versioned five-argument ABI, and its existing CUDA-hook test
uses the SDK's four-argument context-creation API. These changes and all failed
build evidence belong in the experiment receipt. This is not a qualified new
production dependency installation.

## Explicit DMA-BUF qualification

Enable `ROUNDTRIP_DMABUF=ON` in the native build (CUDA13 headers and libibverbs
are required). `cuda_dmabuf_probe HCA [HCA ...]` independently observes device
GDR, device DMA-BUF, host DMA-BUF and VMM capabilities. It actually attempts
allocation/export/import for cached, write-combined and registered host pages;
ordinary and asynchronous device allocations; CPU-/GPU-touched managed memory;
and device/host/observed-NUMA VMM, including the explicit device GDR flag.
Both default and PCIe export flags are tested. Capability zero does not skip a
different allocation's native API call. Invalid-FD negative controls exercise the
actual NIC import API. Run `test_dmabuf_probe.py --audit RECEIPT.jsonl` to reject
missing combinations, incomplete retirement or a false transfer qualification.

A successful `ibv_reg_dmabuf_mr` is **not** proof that GPU-visible payloads move
correctly. The round-trip binary additionally accepts these explicit candidates:

- `mapped-verbs` / `write-combined-verbs`: ordinary `ibv_reg_mr` controls.
- `mapped-dmabuf` / `write-combined-dmabuf`: actual exported CUDA DMA-BUF FDs
  imported separately into each selected HCA. No regular-MR substitution.

Append original `HCA:PORT:GID_INDEX` specifications to a verbs invocation, or
supply `--verbs-rails` to the campaign driver. Observe GID type/address on both
hosts first; the experiment requires explicit active RoCE v2 endpoints. Both
registration modes use identical page-rounded backing, live payload slices,
RC WRITE_WITH_IMM operations, completion handling and retained GPU kernels.
Two preposted immediate-only receive credits prevent a repost race; they are
protocol metadata, not payload bounce buffers. The next receive completion can
precede the previous send completion and must survive the epoch boundary.

MPI owns cold original-rank endpoint exchange and process lifecycle; the isolated
verbs data plane is a diagnostic comparison, **not permission to replace the
production cross-rank MPI/shmemspin authority**. Compare ordinary-MR against
DMA-BUF-MR to isolate registration effects, and separately against the MPI path
to expose protocol overhead. A faster private verbs fixture is not an installed
MPI transport. GPU payloads, guards and complete round-trip timing are checked
by the same kernel in every mode. Source FDs and MRs outlive all native work.

## Acceptance and limits

Every epoch's complete payload is checked on GPU, both receive extents are
verified, guard regions are checked, and terminal GPU consumer values are
compared exactly. Wrong epochs, incomplete messages, unsupported candidates or
transport failures invalidate the result. The transport has a 30-second progress
deadline; fatal errors abort before releasing in-flight buffer ownership.

Run partial and large-to-small payload cases as distinct admitted geometries.
This fixture does not yet certify dynamic device-counted collective geometry,
request reset or general collective membership. Do not call repeated synthetic
transactions a replay of recorded production inputs.

Profile separately. A kernel-replay profiler must **not** replay this persistent
program without also replaying its network peer and host transport; that would
strand the protocol. Use a non-replaying timeline observation or a properly owned
whole-application replay. Keep driver diagnostics around attachment and stop on
new driver failures. Report static registers/spills and unavailable hardware
counters honestly. Do not mix profiler timings with the campaign's raw samples.

## Measured results: two GB10 Sparks, 2026-11-22/23

**Decision.** Use the existing OpenMPI/UCX stack with GPU-mapped host payload
storage for the S0 cross-rank direction. CUDA-aware MPI gave no measured benefit
for those allocations. Explicit `cudaMalloc` payloads are unqualified on the
observed GB10 driver: both devices report `gpuDirectRDMASupported=0`, UCX reports
device-allocation DMA-BUF unavailable, and the earlier CUDA-aware device attempt
actually staged through `cuda_copy`. This selects an endpoint family only; it
does not qualify a production cross-rank collective, model inference, general
topology, dynamic live counts, graph reset/replay or achieved GPU economy.

**Setup.** `.80`/`zgx-5457` (original rank 0) and `.79`/`zgx-5cac` (rank 1), both
initiating directions; GB10, 48 SMs, driver 580.159.03, CUDA 13.0.48, GCC 14,
ARM64; image `sha256:9e17dbf8a7a9c6bc4f01f6ba5ba3737b5decbd6be39ca7a341ea96bb16bed9f6`;
OpenMPI 4.1.6 / UCX 1.16.0 (stock, plus the isolated CUDA-aware build); RoCE
`rocep1s0f1:1` and `roceP2p1s0f1:1`, MTU 4096, 200 Gb/s per rail; one core-bound
MPI process per host under the canonical session owners (remote daemons launched
through `llaminar_mpi_session --mpi-daemon ... -- orted`). Binaries:
stock benchmark `9f1938cb…115700`, CUDA-aware `1caa5dba…b45b`, session helper
`545f295c…a3c4`, verbs payload benchmark `ac6b5bd5…d05f4`, DMA-BUF probe
`b2d5ca16…8fcd`. Kernel: 32/32/32/24/28 registers on `sm_80;86;89;90;121`, zero
stack/local/shared memory, six resident 256-thread blocks per SM, live-sized grids.

**MPI round trip** (median of trial means, µs, rank 0 / rank 1; three
rotated/reversed trials × 500 measured epochs per cell; `UCX_RNDV_THRESH=0`
except the last row):

| Stack, rails, worker cap | Payload | Cached mapped | Write-combined | Registered pages |
|---|---:|---:|---:|---:|
| Stock, 1, 48 | 16 KiB | 29.730 / 30.026 | 29.894 / 29.974 | 30.281 / 30.352 |
| Stock, 1, 48 | 256 KiB | 90.703 / 91.285 | 89.480 / 89.926 | 90.656 / 91.249 |
| Stock, 1, 48 | 4 MiB | 902.825 / 902.634 | 896.275 / 895.914 | 903.723 / 904.752 |
| CUDA-aware, 1, 48 | 16 KiB | 29.578 / 29.904 | 29.893 / 29.960 | 30.304 / 30.104 |
| CUDA-aware, 1, 48 | 256 KiB | 90.846 / 90.776 | 89.884 / 89.850 | 90.911 / 90.344 |
| CUDA-aware, 1, 48 | 4 MiB | 902.305 / 902.498 | 896.723 / 895.659 | 903.011 / 903.773 |
| Stock, 2, 48 | 16 KiB | 28.774 / 28.740 | 28.579 / 28.562 | 29.063 / 29.187 |
| Stock, 2, 48 | 256 KiB | 65.481 / 64.858 | 63.780 / 64.011 | 65.387 / 65.188 |
| Stock, 2, 48 | 4 MiB | 560.026 / 559.148 | 550.773 / 549.484 | 561.093 / 557.831 |
| Stock, 2, 192 | 16 KiB | 28.654 / 28.666 | 28.654 / 28.719 | 29.250 / 29.056 |
| Stock, 2, 192 | 256 KiB | 60.001 / 60.289 | 59.675 / 59.143 | 60.313 / 59.572 |
| Stock, 2, 192 | 4 MiB | 473.340 / 473.157 | 464.129 / 464.522 | 470.491 / 470.502 |
| Stock, 2 available, native `auto` protocol | 16 KiB | 26.331 / 26.551 | 26.495 / 26.528 | 27.544 / 27.536 |

Write-combined allocation has the clearest repeatable advantage at 4 MiB; cached
and write-combined are nearly tied at 16 KiB. Two rails help larger transfers.
At 4 MiB the best complete-path rate is about 18.1 GB/s (`2 × payload / round
trip`), not NIC line rate. The fastest 16 KiB protocol is native eager zero-copy
copy-out on one rail (not fully copy-free); 4 MiB write-combined uses a fenced
zero-copy remote write split 50/50 over both rails. All 270 runs (135,000
measured round trips) passed an independent audit.

**Host DMA-BUF.** CUDA reports device GDR 0, device DMA-BUF 0, host-allocation
DMA-BUF 1, VMM GDR 0, VMM 1. Over 11 allocations × 2 export flags × 2 HCAs, three
times per host: cached and write-combined mapped `cudaHostAlloc` with flags 0
export and import into `ibv_reg_dmabuf_mr` on both HCAs; the PCIe export flag
returns 801; registered host pages, device, managed, device VMM and host VMM
allocations reject export (1 or 801); device VMM with the GDR flag fails in
`cuMemCreate` (101). rdma-core v50 sets a DMA-BUF MR's `addr` to its FD offset,
not the IOVA; `validateNativeMr` checks the allocation-specific contract.

Verbs payload campaign (492 runs, 246,000 measured round trips, all passed;
write-combined buffers, two rails, strict rendezvous for MPI):

| Worker cap | Payload | MPI | Ordinary-MR verbs | DMA-BUF-MR verbs |
|---|---:|---:|---:|---:|
| 48 | 16 KiB | 28.678 / 28.697 | 21.863 / 22.024 | 22.094 / 22.194 |
| 48 | 256 KiB | 63.979 / 64.732 | 55.722 / 55.733 | 55.805 / 55.683 |
| 48 | 4 MiB | 551.025 / 548.986 | 543.014 / 542.284 | 543.319 / 541.954 |
| 192 | 16 KiB | 28.625 / 28.783 | 22.045 / 22.085 | 22.126 / 22.201 |
| 192 | 256 KiB | 58.791 / 58.493 | 50.580 / 50.478 | 50.389 / 50.632 |
| 192 | 4 MiB | 465.703 / 464.645 | 456.827 / 458.141 | 458.213 / 462.869 |

DMA-BUF registration is not a demonstrated speedup over ordinary registration.
The roughly 22 versus 28.7 µs small-message gap is a protocol difference
(preposted RC writes versus MPI rendezvous), not evidence for device-memory
payloads or a production-ready verbs transport.

**Open.** Nsight Systems exits before kernel launch (`Native CPU placement cannot
enter a process with existing workers`) because profiler injection creates
threads before the guarded entrypoint, so achieved occupancy and memory
efficiency are unmeasured. Production work remains: typed TransferEngine/PMA
ownership of transport storage, retained transport lifecycle, live-extent
protocol, graph/order/reset/failure regressions and actual-model certification.

Raw evidence stays outside Git: `~/llaminar-rdma-roundtrip/results/` (including
`dmabuf/`) on both hosts; keep both hosts' halves together.

# Canonical GPU Runtime, Collectives, and Preflight Proof Reference

This reference preserves the detailed build, patching, runtime-closure, and `ProductionTestPreflight` verification contracts for RCCL, NCCL, HIP graph runtime, and ROCm host-memory admission.

## Parallel Full-LTO RCCL Linker

Parallel full-LTO RCCL builds use the builder-owned fixed linker installed by `scripts/docker/install-rocm-lto-linker.sh` (source/patch pins in `scripts/docker/rocm-release.env`). It recompiles one LLVM backend translation unit and links the SDK's matching static archives, preserving parallel native partitions.

- The installer proves original-code record loss and complete repaired records on every shipping target, including unchanged final device bytes.
- Each ISA has distinct object-partition YAML files; assembly-only diagnostic records cannot substitute for actual object-backend allocation evidence.
- RCCL is a pinned external dependency: its complete resource evidence reports physical spill usage and does not certify zero spills, protocol correctness, native execution, or performance. Absolute zero-spill enforcement remains unchanged for project kernel targets.
- Only the exact RCCL DSO output undergoes the native final-link audit; host `fmt`/utility links keep their host role.
- `V2_Integration_RCCLFinalParallelLTOResourceEvidence` verifies the source/compiler/DSO-bound compact proof without an SDK or accelerator.
- Local additional ISA selections require compiler proof for those explicit targets as well as the shipping set (`RCCL_LTO_LINKER_PREFIX` can name that separately proved compiler artifact; never an unqualified linker executable).

## Canonical NCCL and RCCL Dependencies

Server, OpenCode, numerical tests, and benchmarks all use the same canonical NCCL and RCCL dependencies:

- **CUDA NCCL**: Installed via `scripts/docker/install-nccl.sh` (outside canonical images, run `sudo bash scripts/docker/install-nccl.sh` before configuring). Loads the exact CMake-selected library with its distinct SONAME and corrected capture-reentry stream-membership lifecycle. Never substitute a system library or fall back to bare-SONAME search.
  - `V2_Integration_NCCLConfiguredLibrary_*`: replays configured, explicit, missing-path, and original bare-SONAME behavior without loading a runtime.
  - `V2_Integration_NCCLGinSelection`: verifies native GIN auto selection when a probe finds no compatible devices.
- **ROCm RCCL**: Build with `LLAMINAR_BUILD_RCCL_FROM_SOURCE=ON` using the pinned upstream commit, patches, function set, and MSCCL setting of the shipping image; or supply `LLAMINAR_PUBLISHED_COLLECTIVE_IMAGE` with an immutable GHCR manifest reference to verify extracted shipping libraries against upstream pin and patch inputs. Keep driver and SDK versions independent of this dependency selection.
- **Patch chain**: Apply via `scripts/docker/apply-rccl-capture-patch.sh`, which validates the full transition in a temporary index before modifying source, accepts fresh/prior/complete chains, and preserves unchanged file mtimes (`V2_Integration_RCCLPatchChain`).
- **Loader identity & partial admission**: Both loaders retain their exact selection until unload and withdraw resolved callbacks before closing a partially admitted library (`V2_Integration_NCCLPartialAdmission`, `V2_Integration_RCCLRetainedLibraryIdentity`).
- **Async group thread lifetime**: Partial creation failure signals abort, joins every created worker, and only then destroys jobs/storage; failed join is fatal before cleanup (`V2_Integration_NCCLThreadLifetime`, `V2_Integration_RCCLThreadLifetimeReplay`).
- **Shared-file lifecycle**: Shared-file creators acquire fresh names exclusively and retire partial creations on failure (`V2_Integration_NCCLSharedFileLifecycle`, `V2_Integration_RCCLSharedFileLifecycle`).
- **RCCL protocol defaults & selectors**:
  - Protocol defaults are communicator-local (never cache thread limits or publish partial arrays across communicator lifetimes). Guarded by `V2_Integration_RCCLProtocolDefaults`; external local RCCL builds must export their compile database via `RCCL_PROTOCOL_BUILD_DIR` alongside `RCCL_LIBRARY`.
  - Per-collective protocol/algorithm selectors derive from the canonical enum-to-name table (`V2_Integration_RCCLCollectiveSelectors`).
- **RCCL small-AllGather LL policy**: Native communicator-local policy published only after complete blocking `ncclCommInitAll` proves the four-gfx906, single-process direct-SHM configuration, for at most 16 KiB live data per rank (explicit selectors/tuners keep native semantics). Guarded by `V2_Integration_RCCLSmallAllGatherPolicy` and `V2_Integration_RCCLSmallAllGatherProofPackaging` (a failed rebuild must retire any prior proof before running).
- **RCCL host transport storage & IPC/PID identity**:
  - Container launchers pair IPC storage with PID identity: private IPC is the ordinary policy; explicit host/peer IPC must join the matching PID namespace so ROCm SMI's namespace-local recursive mutexes cannot admit two owners (`V2_Integration_DockerIPCIdentity`).
  - Same-process SHM connections use native mapped pinned backing; cross-process connections retain real IPC, never raw exported process pointers. Passive storage ABI observes endpoint mappings, never becomes a second admission ledger (`V2_Integration_RCCLHostTransportStorage_Clique2`, `V2_Integration_RCCLHostTransportStorage_Clique4`).

## Canonical HIP Graph Runtime (`install-hip-graph-runtime.sh`)

ROCm graph execution requires the canonical HIP runtime built by `scripts/docker/install-hip-graph-runtime.sh` (copied into Release images from the builder; outside canonical images, install the matching SDK closure first and build the same HIP artifact before ROCm gates).

- Never disable packet capture, shrink batching, serialize independent graph builders, or add host synchronization to hide an unfixed system HIP runtime.
- The installation receipt authenticates the public SONAME, link-time aliases, and versioned/package-stamped artifact; remove unpatched stock candidates so `ldconfig` cannot silently restore them.
- When rolling the ROCm SDK forward, audit which repairs are already upstream, retain only remaining authenticated patches, and re-verify every regression below against the actual upgraded runtime:
  - `V2_Integration_HIPConcurrentGraphIdentity`: concurrent graph construction and replay.
  - `V2_Integration_HIPGraphQueuePlacement`: independent branches retain distinct hardware queues across stream changes without raising the hardware queue limit.
  - `V2_Integration_HIPGraphBatchPublication`: AQL bodies copied with invalid headers before release-publishing valid headers across long batches and queue wrap.
  - `V2_Integration_HIPGraphLaunchOrdering`: independent graph roots consume the launch stream's incoming frontier and join the actual last submission on each reused FIFO.
  - `V2_Integration_HIPEmptySegmentPublication`: empty captured segments still publish requested native completion signals (including children and cross-stream consumers).
  - `V2_Integration_HIPHostThreadStack`: native pthread stack admission admits large initial ELF TLS without capping stacks or needing hostcall listeners for production MoE trap paths.
  - `V2_Integration_HIPEventProducerLifetime`: retained completions remain valid after producer stream retirement and native stream-address reuse.
  - `V2_Integration_HIPSDMAStreamSharing` & `V2_Integration_HIPSDMAEventPublication_*`: byte-exact mapped/NoCU copies under SDMA scarcity and ordering receipts independent of unrelated compute-queue graphs.
  - `V2_Integration_HIPGraphWaitConcurrency`: finite-work graph cost heuristics never collapse a waiter ahead of its independent producer.
- **Event Purpose Default**: `IWorkerGPUContext::createEvent` defaults to `GPUEventPurpose::Ordering` (timing disabled), matching `IBackend`; profiling callers explicitly request `GPUEventPurpose::Timing`.

## ROCm Explicit Host-Memory ABI (`ROCmRuntimeStartup`)

`ROCmRuntimeStartup` prepares process-wide explicit host-memory policy before HIP/HSA initialization: native driver-backed host allocations and pinned buffer-object registration (`HSA_USERPTR_FOR_PAGED_MEM=0`, `HSA_USE_SVM=0`).

- Do not set these as ad hoc tuning flags or substitute HMM-managed ranges for `TransferEngine` ownership.
- Conflicting or late setup fails ROCm admission; CPU-only startup must not initialize a GPU to prepare this policy.
- `HostRegistrationPageBoundary` isolates first/last base pages from neighbouring huge-page reclaim while keeping interior huge pages eligible and `TransferEngine` owning registration (geometry and captured-replay regressions registered in `ProductionTestPreflight`).

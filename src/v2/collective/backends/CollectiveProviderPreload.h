/**
 * @file CollectiveProviderPreload.h
 * @brief Deterministic pre-evidence admission of runtime-loaded GPU collective providers.
 *
 * `RCCLDynamicLoader` and `NCCLDynamicLoader` load `librccl.so` (along with
 * `DT_NEEDED` `librocm_smi64.so`) and `libllaminar_nccl.so` via `dlopen(..., RTLD_NOW | RTLD_LOCAL)`.
 * Both vendor DSOs carry `PT_TLS` segments. `RetainedHostServiceProgram::originalEvidence()`
 * seals the process's loaded `PT_TLS` byte envelope before memory admission so
 * retained CPU service threads (`ImmutableLookupIO`, `ExecutorParentTicket`) never
 * encounter unaccounted post-declaration TLS growth.
 *
 * Single-domain LocalTP initializes its collective coordinator before capacity
 * admission, whereas named-domain pipeline stages (`PP`), nested `LocalPP`, and
 * automatic planning capture `originalEvidence()` before stage-local coordinators
 * exist. Preloading the exact rank-local GPU collective DSOs before
 * `originalEvidence()` preserves strict TLS/loader integrity without weakening
 * `RetainedHostServiceProgram` or touching foreign GPU backends.
 */
#pragma once

#include "backends/DeviceId.h"
#include "utils/DebugEnv.h"
#include <span>

namespace llaminar2
{
    /** @brief Exact per-backend dynamic collective DSO preload decision for one rank. */
    struct LocalCollectiveProviderPreloadPlan
    {
        bool load_cuda_nccl = false;
        bool load_rocm_rccl = false;

        bool operator==(const LocalCollectiveProviderPreloadPlan &) const = default;
    };

    /**
     * @brief Determine which runtime-loaded GPU collective DSOs a rank may load later.
     * @param local_devices Rank-local execution devices (duplicates ignored).
     * @param multi_rank True when the rank belongs to a multi-rank MPI world where
     *        even a single local GPU can participate in cross-rank GPU collectives.
     * @param startup Canonical backend-startup gates (`force_cpu_only`, `skip_cuda`, `skip_rocm`).
     * @return Exact backends whose dynamic collective provider must be loaded before
     *         `RetainedHostServiceProgram::originalEvidence()`.
     */
    [[nodiscard]] LocalCollectiveProviderPreloadPlan classifyLocalCollectiveProviderPreload(
        std::span<const DeviceId> local_devices,
        bool multi_rank,
        const BackendStartupConfig &startup);

    /**
     * @brief Deterministically load rank-local GPU collective DSOs before TLS evidence capture.
     * @param local_devices Rank-local execution devices.
     * @param multi_rank True when the rank belongs to a multi-rank MPI world.
     * @param startup Explicit backend-startup policy (`force_cpu_only`, `skip_cuda`, `skip_rocm`).
     * @return Which collective providers were loaded (and compiled in) on this rank.
     * @throws std::runtime_error if a required configured collective DSO fails to load.
     *
     * Idempotent: repeated calls return immediately once the DSO handle is retained.
     * Performs only `dlopen`/`dlsym` (no GPU context creation, VRAM allocation, or
     * communicator setup) and never loads foreign backend DSOs on CPU-only or
     * single-backend ranks.
     */
    LocalCollectiveProviderPreloadPlan preloadLocalGPUCollectiveProviders(
        std::span<const DeviceId> local_devices,
        bool multi_rank,
        const BackendStartupConfig &startup);

    /** @brief Convenience overload applying canonical `debugEnv().backend_startup`. */
    LocalCollectiveProviderPreloadPlan preloadLocalGPUCollectiveProviders(
        std::span<const DeviceId> local_devices,
        bool multi_rank);
} // namespace llaminar2

/**
 * @file CollectiveProviderPreload.cpp
 * @brief Preload rank-local dynamic NCCL/RCCL providers before host-service TLS evidence capture.
 */
#include "collective/backends/CollectiveProviderPreload.h"

#ifdef HAVE_NCCL
#include "collective/backends/NCCLDynamicLoader.h"
#endif
#ifdef HAVE_RCCL
#include "collective/backends/RCCLDynamicLoader.h"
#endif

#include <set>
#include <stdexcept>
#include <string>
#include "utils/DebugEnv.h"

namespace llaminar2
{
    LocalCollectiveProviderPreloadPlan classifyLocalCollectiveProviderPreload(
        std::span<const DeviceId> local_devices,
        bool multi_rank,
        const BackendStartupConfig &startup)
    {
        LocalCollectiveProviderPreloadPlan plan{};
        if (startup.force_cpu_only)
            return plan;

        std::set<int> cuda_ordinals;
        std::set<int> rocm_ordinals;
        for (const DeviceId device : local_devices)
        {
            if (device.is_cuda())
                cuda_ordinals.insert(device.ordinal);
            else if (device.is_rocm())
                rocm_ordinals.insert(device.ordinal);
        }

        if (!startup.skip_cuda &&
            (cuda_ordinals.size() >= 2u || (!cuda_ordinals.empty() && multi_rank)))
        {
            plan.load_cuda_nccl = true;
        }
        if (!startup.skip_rocm &&
            (rocm_ordinals.size() >= 2u || (!rocm_ordinals.empty() && multi_rank)))
        {
            plan.load_rocm_rccl = true;
        }
        return plan;
    }

    LocalCollectiveProviderPreloadPlan preloadLocalGPUCollectiveProviders(
        std::span<const DeviceId> local_devices,
        bool multi_rank,
        const BackendStartupConfig &startup)
    {
        const auto plan = classifyLocalCollectiveProviderPreload(
            local_devices, multi_rank, startup);
        LocalCollectiveProviderPreloadPlan loaded{};

        if (plan.load_cuda_nccl)
        {
#ifdef HAVE_NCCL
            if (!nccl_dynamic::load())
            {
                const char *err = nccl_dynamic::getLastError();
                throw std::runtime_error(
                    std::string("Failed to preload configured NCCL collective provider before host service evidence: ") +
                    (err && *err ? err : "unknown error"));
            }
            loaded.load_cuda_nccl = true;
#endif
        }

        if (plan.load_rocm_rccl)
        {
#ifdef HAVE_RCCL
            if (!rccl_dynamic::load())
            {
                const char *err = rccl_dynamic::getLastError();
                throw std::runtime_error(
                    std::string("Failed to preload configured RCCL collective provider before host service evidence: ") +
                    (err && *err ? err : "unknown error"));
            }
            loaded.load_rocm_rccl = true;
#endif
        }

        return loaded;
    }

    LocalCollectiveProviderPreloadPlan preloadLocalGPUCollectiveProviders(
        std::span<const DeviceId> local_devices,
        bool multi_rank)
    {
        return preloadLocalGPUCollectiveProviders(
            local_devices, multi_rank, debugEnv().backend_startup);
    }
} // namespace llaminar2

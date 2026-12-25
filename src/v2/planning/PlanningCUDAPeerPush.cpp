/**
 * @file PlanningCUDAPeerPush.cpp
 * @brief Measure resident CTA capacity once per original CUDA device, then price
 * arbitrary candidate subgroups without issuing any driver calls on search threads.
 */
#include "planning/PlanningCUDAPeerPush.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IWorkerGPUContext.h"
#include "collective/CUDAPeerPushQuote.h"
#include "planning/AutomaticPlanningStartup.h"
#include "planning/ObservedPeerGrouping.h"
#include "planning/PlanningPublication.h"
#include <algorithm>
#include <nlohmann/json.hpp>

namespace llaminar2
{
    PlanningCUDAPeerPush PlanningCUDAPeerPush::observe(std::span<const DeviceId> devices, const RankInventory &rank)
    {
        PlanningCUDAPeerPush result{RankOrderedPeerPushRequest::Disabled, {}};
        if (std::count_if(devices.begin(), devices.end(), [](DeviceId d) { return d.is_cuda(); }) < 2)
            return result;
        result.request = cudaPeerPushRequest(RankOrderedQuotePolicy::MeasuredDomain);
        if (result.request == RankOrderedPeerPushRequest::Disabled) return result;
        const ObservedPeerGrouping observed(rank);
        for (const auto device : devices)
        {
            if (!device.is_cuda()) continue;
            const auto &gpu = observed.device(device);
            if (!rankOwnsGPUDevice(rank, gpu))
                throw std::invalid_argument("CUDA peer measurement requires an original rank-local GPU");
#ifdef HAVE_CUDA
            // Use the exact calibration context. Recreating it after retirement would
            // both change native birth accounting and bypass the startup lifecycle.
            const auto owner = GPUDeviceContextPool::instance().retainExistingContextProvenance(device);
            std::size_t capacity = 0;
            owner.worker()->submitAndWait([&] {
                if (!cudaPeerPushResidentCapacity(capacity))
                    throw std::runtime_error("CUDA peer-push residency query failed on " + device.toString());
            });
            if (!result.resident_blocks.emplace(gpu.uuid, capacity).second)
                throw std::invalid_argument("Repeated physical CUDA peer-push observer");
#else
            throw std::logic_error("CUDA peer measurement requires a CUDA-enabled observer");
#endif
        }
        return result;
    }

    std::vector<RankOrderedNativeResources> PlanningCUDAPeerPush::project(
        const RankInventory &rank, std::span<const DeviceId> devices) const
    {
        if (request == RankOrderedPeerPushRequest::Disabled || devices.size() < 2) return {};
        const ObservedPeerGrouping observed(rank);
        const auto coverage = observed.coverage(devices);
        std::size_t minimum = std::numeric_limits<std::size_t>::max();
        std::vector<int> ordinals;
        for (const auto device : devices)
        {
            const auto it = resident_blocks.find(observed.device(device).uuid);
            if (!device.is_cuda() || it == resident_blocks.end())
                throw std::invalid_argument("Missing original CUDA peer-push observation for " + device.toString());
            minimum = std::min(minimum, it->second);
            ordinals.push_back(device.ordinal);
        }
        return quoteCUDAPeerPush(ordinals, request, coverage, minimum);
    }

    PlanningCUDAPeerPushBudgets collectPlanningCUDAPeerPush(
        const AutomaticPlanningPreparation &context, const PlanningCUDAPeerPush &local)
    {
        using Request = RankOrderedPeerPushRequest;
        using Json = nlohmann::json;
        PlanningCUDAPeerPushBudgets result;
        exchangePlanningSamples(context.mpi(), [&](int count) {
            if (count != context.inventory().world_size)
                throw std::invalid_argument("CUDA peer discovery communicator changed");
            return std::vector<std::vector<std::uint8_t>>(count, {'C', 'P', 1});
        }, [&](std::span<const std::uint8_t> envelope) {
            if (envelope.size() != 3 || envelope[0] != 'C' || envelope[1] != 'P' || envelope[2] != 1)
                throw std::invalid_argument("CUDA peer discovery request mismatch");
            const auto text = Json{{"policy", static_cast<int>(local.request)}, {"blocks", local.resident_blocks}}.dump();
            return std::vector<std::uint8_t>(text.begin(), text.end());
        }, [&](std::span<const RankPlanningSample> samples) {
            if (samples.size() != context.inventory().ranks.size())
                throw std::invalid_argument("CUDA peer discovery omitted an original process");
            for (const auto &sample : samples)
            {
                const int rank = sample.discovery_rank;
                const auto &original = context.inventory().ranks.at(rank);
                const auto j = Json::parse(sample.bytes);
                if (!j.is_object() || j.size() != 2 || !j.at("policy").is_number_unsigned() || !j.at("blocks").is_object())
                    throw std::invalid_argument("Invalid CUDA peer observation");
                const auto policy = j.at("policy").get<std::uint64_t>();
                if (policy > static_cast<unsigned>(Request::Required))
                    throw std::invalid_argument("Unknown CUDA peer policy");
                PlanningCUDAPeerPush facts{static_cast<Request>(policy), {}};
                const ObservedPeerGrouping observed(original);
                if (facts.request != Request::Disabled)
                    for (const auto device : planningNativeContextDevices(context, rank))
                    {
                        if (!device.is_cuda()) continue;
                        const auto &uuid = observed.device(device).uuid;
                        const auto &blocks = j.at("blocks").at(uuid);
                        if (!blocks.is_number_unsigned() || !facts.resident_blocks.emplace(uuid, blocks.get<std::size_t>()).second)
                            throw std::invalid_argument("Invalid original CUDA peer capacity");
                    }
                if (facts.resident_blocks.size() != j.at("blocks").size() || !result.emplace(rank, std::move(facts)).second)
                    throw std::invalid_argument("CUDA peer discovery rank or endpoint mismatch");
            }
        });
        return result;
    }
}

/**
 * @file ServingPoolMemoryDemand.cpp
 * @brief Price the admitted response leases and retained decision rows.
 *
 * The estimator contributes a typed ServingResponsePool BOM charge; it does
 * not reserve storage or maintain a physical-memory ledger.
 */

#include "ServingPoolMemoryDemand.h"

#include "planning/PhysicalMemoryBOM.h"

#include <limits>
#include <stdexcept>

namespace llaminar2
{
    ServingPoolPerResponseBudget ServingPoolPerResponseBudget::defaultPolicy()
    {
        return ServingPoolPerResponseBudget{64 * 1024};
    }

    ServingSlotDecisionGeometry ServingSlotDecisionGeometry::forVocabulary(int vocab_size)
    {
        if (vocab_size < 0)
            throw std::invalid_argument("Serving slot decision geometry requires a nonnegative vocabulary");
        return ServingSlotDecisionGeometry{static_cast<std::uint64_t>(vocab_size)};
    }

    std::uint64_t ServingSlotDecisionGeometry::bytesFor(int resident_slots) const
    {
        if (resident_slots <= 0)
            return 0;
        const auto slots = static_cast<std::uint64_t>(resident_slots);
        if (vocab_size == 0)
        {
            if (resident_slots == 1)
                return 0; // serialized capacity-one executor: no retained rows
            throw std::invalid_argument("Serving slot decision geometry is unset");
        }
        if (vocab_size > std::numeric_limits<std::uint64_t>::max() / sizeof(float) / slots)
            throw std::overflow_error("Serving slot decision storage overflows uint64");
        return slots * vocab_size * sizeof(float);
    }

    std::uint64_t servingPoolMemoryDemand(
        const ResolvedServingCapacity &capacity,
        const ServingPoolPerResponseBudget &budget,
        const ServingSlotDecisionGeometry &slots)
    {
        if (budget.bytes_per_response == 0)
            throw std::invalid_argument("Serving pool per-response budget must be positive");
        const auto leases = static_cast<std::uint64_t>(capacity.responseLeases());
        if (leases == 0)
            throw std::invalid_argument("Serving pool response leases must be positive");
        if (budget.bytes_per_response >
            std::numeric_limits<std::uint64_t>::max() / leases)
            throw std::overflow_error("Serving pool memory demand overflows uint64");
        const std::uint64_t responses = budget.bytes_per_response * leases;
        const std::uint64_t decisions = slots.bytesFor(capacity.residentSlots());
        if (decisions > std::numeric_limits<std::uint64_t>::max() - responses)
            throw std::overflow_error("Serving pool memory demand overflows uint64");
        return responses + decisions;
    }

    std::optional<std::uint64_t> servingPoolDemandForRank(
        bool serve_mode,
        const std::optional<int> &sealed_authority,
        int rank,
        const ServingCapacityRequest &request,
        const ServingSlotDecisionGeometry &slots,
        const ServingPoolPerResponseBudget &budget)
    {
        if (!serve_mode)
            return std::nullopt;
        if (!sealed_authority)
            throw std::logic_error(
                "Serve mode requires a sealed request authority before BOM admission");
        if (rank != *sealed_authority)
            return std::nullopt; // follower rank: no serving pool charge
        return servingPoolMemoryDemand(resolveInstalledServingCapacity(request), budget, slots);
    }

    void addServingPoolDemand(PhysicalMemoryBOMBuilder &builder,
                              const ResolvedServingCapacity &capacity,
                              const ServingPoolPerResponseBudget &budget,
                              const ServingSlotDecisionGeometry &slots)
    {
        builder.add(PhysicalMemoryOwner::ServingResponsePool,
                    servingPoolMemoryDemand(capacity, budget, slots));
    }
} // namespace llaminar2

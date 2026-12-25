/**
 * @file PlanningCUDAPeerPush.h
 * @brief Owner-observed CUDA peer program limits for original rank-local TP pricing.
 *
 * No live worker, communicator, or grant survives calibration. Discovery rank
 * and physical UUID identify an endpoint even when several ranks use ordinal 0.
 */
#pragma once
#include "collective/RankOrderedNativeResources.h"
#include <map>
#include <string>
#include <vector>

namespace llaminar2
{
    class AutomaticPlanningPreparation;
    struct RankInventory;
    enum class RankOrderedPeerPushRequest;

    /** @brief Policy and simultaneous block limits from one original process. */
    struct PlanningCUDAPeerPush
    {
        RankOrderedPeerPushRequest request;
        std::map<std::string, std::size_t> resident_blocks;

        /** @brief Snapshot the compiled kernel limits on existing calibration workers only. */
        static PlanningCUDAPeerPush observe(std::span<const DeviceId> devices, const RankInventory &rank);

        /** @return Quote for the candidate's actual ordered endpoints, not the discovery superset. */
        [[nodiscard]] std::vector<RankOrderedNativeResources> project(
            const RankInventory &rank, std::span<const DeviceId> devices) const;
    };

    using PlanningCUDAPeerPushBudgets = std::map<int, PlanningCUDAPeerPush>;

    /** @brief Publish immutable host observations after all measuring workers have retired. */
    PlanningCUDAPeerPushBudgets collectPlanningCUDAPeerPush(
        const AutomaticPlanningPreparation &context, const PlanningCUDAPeerPush &local);
}

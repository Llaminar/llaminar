/**
 * @file MoEOverlayDevicePlacementPolicy.cpp
 * @brief Deterministic CPU oracle for device-owned ExpertOverlay policy.
 *
 * Original whole/cohort policy vertices publish the same typed movement targets as
 * the native controller. Command encoding and stable ordering do not introduce
 * a second participant namespace or change the policy's economy arithmetic.
 */

#include "MoEOverlayDeviceControllerKernels.h"
#include "MoEOverlayDevicePlacementPolicy.h"

#include "DeviceMoERebalancePolicyShared.h"
#include "MoEOverlayAsyncContentionPolicy.h"
#include "MoEOverlayCycleSearch.h"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
    namespace
    {
        /** Lexicographic tier-local service objective for one layer. */
        struct PlacementScore
        {
            std::uint64_t priority_cost = 0u;
            std::uint64_t same_priority_makespan = 0u;
        };

        /** Measured payoff and committed-hysteresis verdict for one cycle. */
        struct CycleEconomyScore
        {
            std::array<
                std::uint64_t,
                kMoEOverlayDeviceControllerDemandPhaseCount>
                service_before_by_phase_ns{};
            std::array<
                std::uint64_t,
                kMoEOverlayDeviceControllerDemandPhaseCount>
                service_after_by_phase_ns{};
            std::uint64_t service_before_ns = 0u;
            std::uint64_t service_after_ns = 0u;
            std::uint64_t projected_service_gain_ns = 0u;
            std::uint64_t transfer_and_repack_ns = 0u;
            std::uint64_t inference_interference_ns = 0u;
            std::uint64_t projected_net_benefit_ns = 0u;
            bool residency_eligible = true;
            bool phase_non_regressing = false;
            bool improvement_floor_met = false;
            bool payoff_eligible = false;

            /** @return Whether both independent measured gates accept. */
            [[nodiscard]] bool eligible() const noexcept
            {
                return residency_eligible && payoff_eligible;
            }
        };

        /** Saturating addition keeps adversarial counter tests defined. */
        std::uint64_t saturatingAdd(
            std::uint64_t lhs,
            std::uint64_t rhs) noexcept
        {
            return rhs > std::numeric_limits<std::uint64_t>::max() - lhs
                       ? std::numeric_limits<std::uint64_t>::max()
                       : lhs + rhs;
        }

        /** Saturating multiplication for priority-rank objective terms. */
        std::uint64_t saturatingMultiply(
            std::uint64_t lhs,
            std::uint64_t rhs) noexcept
        {
            if (lhs == 0u || rhs == 0u)
                return 0u;
            return lhs > std::numeric_limits<std::uint64_t>::max() / rhs
                       ? std::numeric_limits<std::uint64_t>::max()
                       : lhs * rhs;
        }

        /** Flatten one measured phase/layer/expert history coordinate. */
        std::size_t demandOffset(
            const MoEOverlayDevicePlacementPolicyInput &input,
            std::uint32_t phase,
            std::uint32_t layer,
            std::uint32_t expert) noexcept
        {
            return (static_cast<std::size_t>(phase) * input.num_layers +
                    layer) *
                       input.num_experts +
                   expert;
        }

        /** Flatten one tier/layer/production-phase service coordinate. */
        std::size_t serviceOffset(
            const MoEOverlayDevicePlacementPolicyInput &input,
            std::uint32_t tier,
            std::uint32_t layer,
            std::uint32_t phase) noexcept
        {
            return (static_cast<std::size_t>(tier) * input.num_layers +
                    layer) *
                       kMoEOverlayDeviceControllerEconomyServicePhaseCount +
                   phase;
        }

        /** Flatten one directed participant-pair/layer movement coordinate. */
        std::size_t migrationOffset(
            const MoEOverlayDevicePlacementPolicyInput &input,
            std::uint32_t source,
            std::uint32_t destination,
            std::uint32_t layer) noexcept
        {
            return (static_cast<std::size_t>(source) *
                        input.targets.size() +
                    destination) *
                       input.num_layers +
                   layer;
        }

        /** Conservative floor of gain scaled from routed activations to tokens. */
        std::uint64_t projectServiceGain(
            std::uint64_t gain,
            std::uint64_t payoff_horizon_tokens,
            std::uint32_t routed_experts_per_token,
            std::uint64_t observed_activations) noexcept
        {
            if (gain == 0u || payoff_horizon_tokens == 0u ||
                routed_experts_per_token == 0u ||
                observed_activations == 0u)
            {
                return 0u;
            }
            const std::uint64_t scale = saturatingMultiply(
                payoff_horizon_tokens, routed_experts_per_token);
            return saturatingAdd(
                saturatingMultiply(gain / observed_activations, scale),
                saturatingMultiply(gain % observed_activations, scale) /
                    observed_activations);
        }

        /** Flatten one participant/layer/expert coordinate. */
        std::size_t stateOffset(
            const MoEOverlayDevicePlacementPolicyInput &input,
            std::uint32_t participant,
            std::uint32_t layer,
            std::uint32_t expert) noexcept
        {
            return (static_cast<std::size_t>(participant) * input.num_layers +
                    layer) *
                       input.num_experts +
                   expert;
        }

        /** Flatten one layer/expert owner coordinate. */
        std::size_t ownerOffset(
            const MoEOverlayDevicePlacementPolicyInput &input,
            std::uint32_t layer,
            std::uint32_t expert) noexcept
        {
            return static_cast<std::size_t>(layer) * input.num_experts + expert;
        }

        /** Sorted unique integer priorities, independent of tier names/vendors. */
        std::vector<std::int32_t> priorityOrder(
            const MoEOverlayDevicePlacementPolicyInput &input)
        {
            std::vector<std::int32_t> priorities;
            priorities.reserve(input.targets.size());
            for (const auto &participant : input.targets)
                priorities.push_back(participant.tier_priority);
            std::sort(priorities.begin(), priorities.end());
            priorities.erase(
                std::unique(priorities.begin(), priorities.end()),
                priorities.end());
            return priorities;
        }

        /** Dense rank of one opaque integer priority. */
        std::size_t priorityRank(
            const std::vector<std::int32_t> &priorities,
            std::int32_t priority)
        {
            const auto found = std::lower_bound(
                priorities.begin(), priorities.end(), priority);
            if (found == priorities.end() || *found != priority)
                throw std::logic_error("ExpertOverlay policy lost a participant priority");
            return static_cast<std::size_t>(found - priorities.begin());
        }

        /** Score one layer owner vector against exact routed counts. */
        PlacementScore scoreLayer(
            const MoEOverlayDevicePlacementPolicyInput &input,
            const std::vector<std::int32_t> &owners,
            const std::vector<std::uint64_t> &expert_counts,
            const std::vector<std::int32_t> &priorities)
        {
            PlacementScore score;
            std::vector<std::uint64_t> participant_load(
                input.targets.size(), 0u);
            for (std::uint32_t expert = 0u;
                 expert < input.num_experts;
                 ++expert)
            {
                const std::int32_t owner = owners[expert];
                if (owner < 0 ||
                    static_cast<std::size_t>(owner) >=
                        input.targets.size())
                {
                    throw std::logic_error(
                        "ExpertOverlay policy score received an invalid owner");
                }
                const std::uint64_t count = expert_counts[expert];
                participant_load[static_cast<std::size_t>(owner)] =
                    saturatingAdd(
                        participant_load[static_cast<std::size_t>(owner)],
                        count);
                score.priority_cost = saturatingAdd(
                    score.priority_cost,
                    saturatingMultiply(
                        count,
                        priorityRank(
                            priorities,
                            input.targets[static_cast<std::size_t>(owner)]
                                .tier_priority)));
            }

            for (const std::int32_t priority : priorities)
            {
                std::uint64_t maximum = 0u;
                for (std::size_t participant = 0u;
                     participant < input.targets.size();
                     ++participant)
                {
                    if (input.targets[participant].tier_priority ==
                        priority)
                    {
                        maximum = std::max(
                            maximum, participant_load[participant]);
                    }
                }
                score.same_priority_makespan = saturatingAdd(
                    score.same_priority_makespan, maximum);
            }
            return score;
        }

        /** @return Whether one cycle stays inside one materially skewed priority. */
        bool samePriorityCycleIsEligible(
            const MoEOverlayDevicePlacementPolicyInput &input,
            const std::vector<std::int32_t> &current,
            const std::vector<std::int32_t> &desired,
            const std::vector<std::uint64_t> &expert_counts,
            const std::vector<std::uint32_t> &cycle) noexcept
        {
            if (cycle.empty())
                return false;

            std::int32_t cycle_priority = 0;
            bool selected_priority = false;
            for (const std::uint32_t expert : cycle)
            {
                const auto source = static_cast<std::size_t>(current[expert]);
                const auto destination =
                    static_cast<std::size_t>(desired[expert]);
                const std::int32_t source_priority =
                    input.targets[source].tier_priority;
                const std::int32_t destination_priority =
                    input.targets[destination].tier_priority;
                if (source_priority != destination_priority)
                    return false;
                if (!selected_priority)
                {
                    cycle_priority = source_priority;
                    selected_priority = true;
                }
                else if (cycle_priority != source_priority)
                {
                    return false;
                }
            }

            std::vector<std::uint64_t> participant_load(
                input.targets.size(), 0u);
            std::vector<std::int32_t> participant_priority;
            participant_priority.reserve(input.targets.size());
            for (const auto &participant : input.targets)
                participant_priority.push_back(participant.tier_priority);
            for (std::uint32_t expert = 0u;
                 expert < input.num_experts;
                 ++expert)
            {
                const auto owner = static_cast<std::size_t>(current[expert]);
                participant_load[owner] = saturatingAdd(
                    participant_load[owner], expert_counts[expert]);
            }
            return moe_rebalance_policy::samePriorityLoadIsImbalanced(
                participant_load.data(),
                participant_priority.data(),
                static_cast<std::uint32_t>(input.targets.size()),
                cycle_priority,
                input.dynamic_imbalance_threshold_per_mille);
        }

        /** Price one cycle identically to the CUDA/HIP policy implementation. */
        CycleEconomyScore scoreEconomyCycle(
            const MoEOverlayDevicePlacementPolicyInput &input,
            const std::vector<std::int32_t> &current,
            const std::vector<std::int32_t> &desired,
            const std::vector<std::int32_t> &candidate,
            const std::vector<std::uint64_t> &combined_counts,
            const std::vector<std::int32_t> &priorities,
            const std::vector<std::uint32_t> &cycle,
            std::uint32_t layer)
        {
            const auto &economy = input.economy.value();
            CycleEconomyScore score;
            if (cycle.empty())
                return score;

            bool same_tier_only = true;
            std::int32_t common_tier = -1;
            for (const std::uint32_t expert : cycle)
            {
                const std::int32_t st =
                    input.targets[static_cast<std::size_t>(current[expert])].tier_index;
                const std::int32_t dt =
                    input.targets[static_cast<std::size_t>(desired[expert])].tier_index;
                if (st != dt || (common_tier >= 0 && st != common_tier))
                {
                    same_tier_only = false;
                    break;
                }
                common_tier = st;
            }

            /*
             * Every routed participant executes concurrently. The placement-
             * dependent service objective is therefore the slowest complete
             * participant, not a sum over the experts that happen to form the
             * ownership cycle. For same-tier skew swaps masked by another tier
             * on the linear window average or by tied stragglers (Track 97),
             * price the tier's own critical-path reduction (or average relief
             * across tied peaks when peak multiplicity strictly drops).
             */
            for (std::uint32_t phase = 0u;
                 phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                 ++phase)
            {
                std::vector<std::uint64_t> before_load(
                    input.targets.size(), 0u);
                std::vector<std::uint64_t> after_load(
                    input.targets.size(), 0u);
                for (std::uint32_t expert = 0u;
                     expert < input.num_experts;
                     ++expert)
                {
                    const std::uint64_t demand =
                        economy.phase_expert_demand[demandOffset(
                            input, phase, layer, expert)];
                    const auto before_owner = static_cast<std::size_t>(
                        current[expert]);
                    const auto after_owner = static_cast<std::size_t>(
                        candidate[expert]);
                    before_load[before_owner] = saturatingAdd(
                        before_load[before_owner], demand);
                    after_load[after_owner] = saturatingAdd(
                        after_load[after_owner], demand);
                }
                std::uint64_t before_critical_path = 0u;
                std::uint64_t after_critical_path = 0u;
                std::uint64_t tier_before_cp = 0u;
                std::uint64_t tier_after_cp = 0u;
                for (std::size_t participant = 0u;
                     participant < input.targets.size();
                     ++participant)
                {
                    const std::uint64_t service = economy.service_costs[
                        serviceOffset(input, static_cast<std::uint32_t>(participant), layer, phase)];
                    const std::uint64_t b_svc = saturatingMultiply(before_load[participant], service);
                    const std::uint64_t a_svc = saturatingMultiply(after_load[participant], service);
                    before_critical_path = std::max(before_critical_path, b_svc);
                    after_critical_path = std::max(after_critical_path, a_svc);
                    if (same_tier_only && input.targets[participant].tier_index == common_tier)
                    {
                        tier_before_cp = std::max(tier_before_cp, b_svc);
                        tier_after_cp = std::max(tier_after_cp, a_svc);
                    }
                }
                if (same_tier_only && after_critical_path == before_critical_path && tier_before_cp > 0u)
                {
                    if (tier_after_cp < tier_before_cp)
                    {
                        before_critical_path = tier_before_cp;
                        after_critical_path = tier_after_cp;
                    }
                    else if (tier_after_cp == tier_before_cp)
                    {
                        std::uint32_t peak_before = 0u;
                        std::uint32_t peak_after = 0u;
                        std::uint64_t relief_sum = 0u;
                        for (std::size_t participant = 0u;
                             participant < input.targets.size();
                             ++participant)
                        {
                            if (input.targets[participant].tier_index != common_tier)
                                continue;
                            const std::uint64_t service = economy.service_costs[
                                serviceOffset(input, static_cast<std::uint32_t>(participant), layer, phase)];
                            const std::uint64_t b_svc = saturatingMultiply(before_load[participant], service);
                            const std::uint64_t a_svc = saturatingMultiply(after_load[participant], service);
                            if (b_svc == tier_before_cp)
                            {
                                ++peak_before;
                                if (a_svc < tier_before_cp)
                                    relief_sum = saturatingAdd(relief_sum, tier_before_cp - a_svc);
                            }
                            if (a_svc == tier_before_cp)
                                ++peak_after;
                        }
                        if (peak_before >= 2u && peak_after < peak_before)
                        {
                            const std::uint64_t eff_drop = relief_sum / peak_before;
                            if (eff_drop > 0u)
                            {
                                before_critical_path = tier_before_cp;
                                after_critical_path = tier_before_cp - eff_drop;
                            }
                        }
                    }
                }
                score.service_before_by_phase_ns[phase] =
                    before_critical_path;
                score.service_after_by_phase_ns[phase] =
                    after_critical_path;
            }

            const bool reciprocal_pair = cycle.size() == 2u &&
                current[cycle[0]] == desired[cycle[1]] &&
                current[cycle[1]] == desired[cycle[0]];
            for (const std::uint32_t expert : cycle)
            {
                const auto source = static_cast<std::uint32_t>(
                    current[expert]);
                const auto destination = static_cast<std::uint32_t>(
                    desired[expert]);
                const auto &movement = economy.migration_costs[
                    migrationOffset(
                        input, source, destination, layer)];
                if (reciprocal_pair)
                {
                    score.transfer_and_repack_ns = std::max(
                        score.transfer_and_repack_ns,
                        movement.transfer_and_repack_ns);
                    score.inference_interference_ns = std::max(
                        score.inference_interference_ns,
                        movement.inference_interference_ns);
                }
                else
                {
                    score.transfer_and_repack_ns = saturatingAdd(
                        score.transfer_and_repack_ns,
                        movement.transfer_and_repack_ns);
                    score.inference_interference_ns = saturatingAdd(
                        score.inference_interference_ns,
                        movement.inference_interference_ns);
                }
                const std::uint64_t last_moved =
                    economy.last_moved_generation[
                        ownerOffset(input, layer, expert)];
                if (last_moved !=
                        kMoEOverlayDeviceControllerNeverMovedGeneration &&
                    (economy.transaction_generation < last_moved ||
                     economy.transaction_generation - last_moved <
                         economy.minimum_residency_generations))
                {
                    score.residency_eligible = false;
                }
            }

            score.phase_non_regressing =
                moe_rebalance_policy::phaseObjectivesDoNotRegress(
                    score.service_before_by_phase_ns.data(),
                    score.service_after_by_phase_ns.data(),
                    kMoEOverlayDeviceControllerDemandPhaseCount);
            for (std::uint32_t phase = 0u;
                 phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                 ++phase)
            {
                score.service_before_ns = saturatingAdd(
                    score.service_before_ns,
                    score.service_before_by_phase_ns[phase]);
                score.service_after_ns = saturatingAdd(
                    score.service_after_ns,
                    score.service_after_by_phase_ns[phase]);
            }
            if (!moe_rebalance_policy::relativeReductionAtLeastPerMille(
                    score.service_before_ns,
                    score.service_after_ns,
                    input.dynamic_minimum_improvement_per_mille))
            {
                return score;
            }
            if (economy.score_margin_permille > 1000u)
            {
                std::uint64_t promoted_mass = 0u;
                std::uint64_t demoted_mass = 0u;
                for (const std::uint32_t expert : cycle)
                {
                    const auto src_rank = priorityRank(
                        priorities,
                        input.targets[static_cast<std::size_t>(current[expert])]
                            .tier_priority);
                    const auto dst_rank = priorityRank(
                        priorities,
                        input.targets[static_cast<std::size_t>(desired[expert])]
                            .tier_priority);
                    if (dst_rank < src_rank)
                    {
                        promoted_mass = saturatingAdd(
                            promoted_mass,
                            saturatingMultiply(
                                combined_counts[expert], src_rank - dst_rank));
                    }
                    else if (dst_rank > src_rank)
                    {
                        demoted_mass = saturatingAdd(
                            demoted_mass,
                            saturatingMultiply(
                                combined_counts[expert], dst_rank - src_rank));
                    }
                }
                if ((promoted_mass > 0u || demoted_mass > 0u) &&
                    !moe_rebalance_policy::crossTierScoreMarginMetPerMille(
                        promoted_mass,
                        demoted_mass,
                        economy.score_margin_permille))
                {
                    return score;
                }
            }
            score.improvement_floor_met = true;
            const std::uint64_t gain =
                score.service_before_ns - score.service_after_ns;
            std::uint64_t observed_activations = 0u;
            for (const std::uint64_t count : combined_counts)
            {
                observed_activations = saturatingAdd(
                    observed_activations, count);
            }
            const auto quote =
                moe_rebalance_policy::evaluateAsyncPayoffWithContentionFloor(
                gain,
                economy.payoff_horizon_tokens,
                economy.routed_experts_per_token,
                observed_activations,
                score.transfer_and_repack_ns,
                score.inference_interference_ns,
                economy.token_period_ns,
                economy.extra_async_delay_ns,
                economy.publish_fence_ns);
            if (economy.token_period_ns > 0u)
                score.inference_interference_ns = quote.exposed_cost_ns;
            score.projected_service_gain_ns = quote.projected_service_gain_ns;
            score.projected_net_benefit_ns = quote.projected_net_benefit_ns;
            score.payoff_eligible = score.projected_net_benefit_ns >
                economy.minimum_net_benefit_ns;
            return score;
        }

        /** @return Whether left outranks right under deterministic payoff. */
        bool economyScoreBetter(
            const CycleEconomyScore &left,
            const CycleEconomyScore &right) noexcept
        {
            return left.projected_net_benefit_ns !=
                           right.projected_net_benefit_ns
                       ? left.projected_net_benefit_ns >
                             right.projected_net_benefit_ns
                       : left.projected_service_gain_ns >
                             right.projected_service_gain_ns;
        }

        /**
         * Build the full hottest-first target while retaining every participant
         * quota and enforcing 2-hit promotion admission eligibility. Experts
         * with `admission_eligible[e] == 0` may remain at their current (or
         * lower) priority tier, but can never be promoted into a strictly
         * higher priority tier. Because every incumbent already resident at
         * priority `<= p` is eligible for priority `p`, every tier's quota is
         * always satisfiable without deadlock.
         */
        std::vector<std::int32_t> desiredOwners(
            const MoEOverlayDevicePlacementPolicyInput &input,
            const std::vector<std::int32_t> &current,
            const std::vector<std::uint64_t> &expert_counts,
            const std::vector<std::int32_t> &priorities,
            const std::vector<std::uint8_t> &admission_eligible)
        {
            std::vector<std::uint32_t> quotas(
                input.targets.size(), 0u);
            for (const std::int32_t owner : current)
                ++quotas.at(static_cast<std::size_t>(owner));

            std::vector<std::uint32_t> ordered_experts(input.num_experts);
            std::iota(ordered_experts.begin(), ordered_experts.end(), 0u);
            std::sort(
                ordered_experts.begin(), ordered_experts.end(),
                [&](std::uint32_t lhs, std::uint32_t rhs)
                {
                    return expert_counts[lhs] != expert_counts[rhs]
                               ? expert_counts[lhs] > expert_counts[rhs]
                               : lhs < rhs;
                });

            std::vector<std::int32_t> desired(
                input.num_experts, -1);
            std::size_t assigned_total = 0u;
            for (const std::int32_t priority : priorities)
            {
                std::vector<std::uint32_t> targets;
                std::uint32_t group_quota = 0u;
                for (std::uint32_t participant = 0u;
                     participant < input.targets.size();
                     ++participant)
                {
                    if (input.targets[participant].tier_priority ==
                        priority)
                    {
                        targets.push_back(participant);
                        group_quota += quotas[participant];
                    }
                }

                std::vector<std::uint32_t> remaining;
                std::vector<std::uint64_t> load;
                remaining.reserve(targets.size());
                load.assign(targets.size(), 0u);
                for (const std::uint32_t participant : targets)
                    remaining.push_back(quotas[participant]);

                std::uint32_t assigned_in_group = 0u;
                for (std::size_t scan = 0u;
                     scan < ordered_experts.size() &&
                     assigned_in_group < group_quota;
                     ++scan)
                {
                    const std::uint32_t expert = ordered_experts[scan];
                    if (desired[expert] != -1)
                        continue;
                    const std::int32_t current_priority =
                        input.targets[static_cast<std::size_t>(current[expert])]
                            .tier_priority;
                    if (current_priority > priority &&
                        admission_eligible[expert] == 0u)
                    {
                        continue;
                    }
                    std::size_t selected = targets.size();
                    for (std::size_t index = 0u;
                         index < targets.size();
                         ++index)
                    {
                        if (remaining[index] == 0u)
                            continue;
                        if (selected == targets.size() ||
                            load[index] < load[selected] ||
                            (load[index] == load[selected] &&
                             targets[index] < targets[selected]))
                        {
                            selected = index;
                        }
                    }
                    if (selected == targets.size())
                    {
                        throw std::logic_error(
                            "ExpertOverlay policy exhausted a priority quota early");
                    }
                    desired[expert] = static_cast<std::int32_t>(
                        targets[selected]);
                    --remaining[selected];
                    load[selected] = saturatingAdd(
                        load[selected], expert_counts[expert]);
                    ++assigned_in_group;
                    ++assigned_total;
                }
                if (assigned_in_group != group_quota)
                {
                    throw std::logic_error(
                        "ExpertOverlay policy priority quotas exceed eligible experts");
                }
            }
            if (assigned_total != ordered_experts.size() ||
                std::find(desired.begin(), desired.end(), -1) != desired.end())
            {
                throw std::logic_error(
                    "ExpertOverlay policy did not assign every expert target");
            }
            return desired;
        }

        /** Find the canonical cycle using the same bounded search as the GPU. */
        std::vector<std::uint32_t> findCycle(
            const std::vector<std::int32_t> &current,
            const std::vector<std::int32_t> &desired,
            const std::vector<bool> &excluded,
            std::size_t participant_count)
        {
            std::vector<std::uint8_t> visited(participant_count);
            std::vector<std::uint32_t> sources(participant_count);
            std::vector<std::uint32_t> next_edges(participant_count);
            std::vector<std::uint32_t> cycle(participant_count);
            const auto result = findMoEOverlayPlacementCycle(
                current.data(), desired.data(), excluded,
                static_cast<std::uint32_t>(participant_count),
                static_cast<std::uint32_t>(current.size()), visited.data(),
                sources.data(), next_edges.data(), cycle.data());
            cycle.resize(result.length);
            return cycle;
        }
    } // namespace

    bool MoEOverlayDevicePlacementEconomyInput::valid(
        std::uint32_t num_layers,
        std::uint32_t num_experts,
        std::uint32_t participant_count) const noexcept
    {
        if (tier_count == 0u || participant_count == 0u || tier_count > participant_count ||
            num_layers == 0u || num_layers > kMoEOverlayDeviceControllerFabricMaxLayers ||
            num_experts == 0u || num_experts > kMoEOverlayDeviceControllerFabricMaxExperts ||
            participant_count > std::numeric_limits<std::size_t>::max() /
                (static_cast<std::size_t>(participant_count) * num_layers) || routed_experts_per_token == 0u ||
            routed_experts_per_token > num_experts ||
            transaction_generation == 0u || payoff_horizon_tokens == 0u)
        {
            return false;
        }
        const std::size_t history_words =
            static_cast<std::size_t>(
                kMoEOverlayDeviceControllerDemandPhaseCount) *
            num_layers * num_experts;
        const std::size_t service_words =
            static_cast<std::size_t>(participant_count) * num_layers *
            kMoEOverlayDeviceControllerEconomyServicePhaseCount;
        const std::size_t migration_entries =
            static_cast<std::size_t>(participant_count) *
            participant_count * num_layers;
        const std::size_t movement_words =
            static_cast<std::size_t>(num_layers) * num_experts;
        if (phase_expert_demand.size() != history_words ||
            service_costs.size() != service_words ||
            migration_costs.size() != migration_entries ||
            last_moved_generation.size() != movement_words ||
            current_window_weight == 0u ||
            static_cast<std::uint64_t>(historical_window_weight) +
                    static_cast<std::uint64_t>(current_window_weight) >
                std::numeric_limits<std::uint32_t>::max() ||
            admission_min_seen > 3u)
        {
            return false;
        }
        const std::size_t filter_bytes =
            static_cast<std::size_t>(num_layers) *
            moe_rebalance_policy::moeOverlayAdmissionFilterLayerBytes(
                num_experts);
        if ((!admission_filter_state.empty() &&
             admission_filter_state.size() != filter_bytes) ||
            (!admission_wave_counters.empty() &&
             admission_wave_counters.size() != num_layers))
        {
            return false;
        }
        for (std::uint32_t tier = 0u; tier < participant_count; ++tier)
        {
            for (std::uint32_t layer = 0u; layer < num_layers; ++layer)
            {
                for (std::uint32_t phase = 0u;
                     phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                     ++phase)
                {
                    const std::size_t offset =
                        (static_cast<std::size_t>(tier) * num_layers + layer) *
                            kMoEOverlayDeviceControllerEconomyServicePhaseCount +
                        phase;
                    if (service_costs[offset] == 0u)
                        return false;
                }
            }
        }
        for (std::uint32_t source = 0u;
             source < participant_count;
             ++source)
        {
            for (std::uint32_t destination = 0u;
                 destination < participant_count;
                 ++destination)
            {
                for (std::uint32_t layer = 0u;
                     layer < num_layers;
                     ++layer)
                {
                    const auto &cost = migration_costs[
                        (static_cast<std::size_t>(source) *
                             participant_count +
                         destination) *
                            num_layers +
                        layer];
                    if (source != destination &&
                        cost.transfer_and_repack_ns == 0u &&
                        cost.inference_interference_ns == 0u)
                    {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    bool MoEOverlayDevicePlacementPolicyInput::valid() const noexcept
    {
        if (num_layers == 0u || num_experts == 0u ||
            targets.empty() ||
            targets.size() > static_cast<std::size_t>(INT32_MAX) ||
            num_layers > kMoEOverlayDeviceControllerFabricMaxLayers ||
            num_experts > kMoEOverlayDeviceControllerFabricMaxExperts ||
            base_epoch == 0u ||
            base_epoch == std::numeric_limits<std::uint64_t>::max() ||
            layer_start_cursor >= num_layers ||
            minimum_window_activations == 0u ||
            maximum_cycles_per_wave == 0u || command_capacity == 0u ||
            payload_bytes_per_layer.size() != num_layers || !economy ||
            !economy->valid(
                num_layers,
                num_experts,
                static_cast<std::uint32_t>(targets.size())))
        {
            return false;
        }
        for (std::size_t index = 0u; index < targets.size(); ++index)
        {
            if (!targets[index].validAt(index) ||
                targets[index].tier_index < 0 ||
                static_cast<std::uint32_t>(
                    targets[index].tier_index) >=
                    economy->tier_count)
                return false;
        }
        for (std::size_t vertex = 0u; vertex < targets.size(); ++vertex)
            for (std::size_t previous = 0u; previous < vertex; ++previous)
                if (targets[vertex].target.word() == targets[previous].target.word()) return false;
        const std::size_t expected =
            targets.size() * static_cast<std::size_t>(num_layers) *
            static_cast<std::size_t>(num_experts);
        return collected_state.size() == expected &&
               selected_demand.size() == static_cast<std::size_t>(num_layers) * num_experts &&
               std::all_of(
                   payload_bytes_per_layer.begin(),
                   payload_bytes_per_layer.end(),
                   [](std::uint64_t bytes) { return bytes != 0u; });
    }

    bool MoEOverlayDevicePlacementPolicyEvidence::improves() const noexcept
    {
        const bool async_pricing =
            (economy_flags & moe_rebalance_policy::kEconomyFlagAsyncWallPricing) != 0u;
        const std::uint64_t measured_cost = async_pricing
            ? projected_inference_interference_ns
            : saturatingAdd(
                  projected_transfer_and_repack_ns,
                  projected_inference_interference_ns);
        return accepted_cycles > 0u &&
               projected_service_gain_ns > measured_cost &&
               projected_net_benefit_ns ==
                   projected_service_gain_ns - measured_cost;
    }

    MoEOverlayDevicePlacementPolicyPlan
    MoEOverlayDevicePlacementPolicyReference::planDynamic(
        const MoEOverlayDevicePlacementPolicyInput &input)
    {
        if (!input.valid())
        {
            throw std::invalid_argument(
                "ExpertOverlay device placement policy input is incomplete");
        }

        MoEOverlayDevicePlacementPolicyPlan plan;
        plan.candidate_vertex.assign(
            static_cast<std::size_t>(input.num_layers) * input.num_experts,
            -1);
        const std::uint32_t layer_filter_bytes =
            moe_rebalance_policy::moeOverlayAdmissionFilterLayerBytes(
                input.num_experts);
        const std::size_t total_filter_bytes =
            static_cast<std::size_t>(input.num_layers) * layer_filter_bytes;
        plan.next_admission_filter_state =
            input.economy->admission_filter_state.empty()
                ? std::vector<std::uint8_t>(total_filter_bytes, 0u)
                : input.economy->admission_filter_state;
        plan.next_admission_wave_counters =
            input.economy->admission_wave_counters.empty()
                ? std::vector<std::uint32_t>(input.num_layers, 0u)
                : input.economy->admission_wave_counters;

        const auto priorities = priorityOrder(input);
        bool has_multi_participant_tier = false;
        for (std::size_t lhs = 0u;
             lhs < input.targets.size() && !has_multi_participant_tier;
             ++lhs)
        {
            for (std::size_t rhs = lhs + 1u; rhs < input.targets.size(); ++rhs)
            {
                if (input.targets[lhs].tier_priority ==
                    input.targets[rhs].tier_priority)
                {
                    has_multi_participant_tier = true;
                    break;
                }
            }
        }
        const std::uint32_t effective_maximum_cycles_per_layer =
            (input.demand_phase == MoEOverlayDeviceDemandPhase::Prefill &&
             input.dynamic_maximum_cycles_per_layer > 0u &&
             input.economy->prefill_prime_max_cycles_per_layer > 0u)
                ? std::min(
                      input.maximum_cycles_per_wave,
                      std::max(
                          input.dynamic_maximum_cycles_per_layer,
                          input.economy->prefill_prime_max_cycles_per_layer))
                : input.dynamic_maximum_cycles_per_layer;
        plan.evidence.layer_scan_start = input.layer_start_cursor;
        plan.evidence.layer_scan_next =
            (input.layer_start_cursor + 1u) % input.num_layers;
        plan.evidence.economy_flags =
            input.economy->token_period_ns > 0u
                ? moe_rebalance_policy::kEconomyFlagAsyncWallPricing
                : 0u;
        moe_rebalance_policy::DynamicPlacementAxisProgress axis_progress;
        const std::uint32_t maximum_commands =
            input.dynamic_maximum_commands_per_wave == 0u
                ? input.command_capacity
                : std::min(
                      input.command_capacity,
                      input.dynamic_maximum_commands_per_wave);
        const bool use_knapsack =
            input.economy->token_period_ns > 0u &&
            input.num_layers > 1u &&
            input.num_layers <= moe_rebalance_policy::kMaxKnapsackLayers &&
            input.maximum_cycles_per_wave >= 3u &&
            input.maximum_cycles_per_wave <= moe_rebalance_policy::kMaxKnapsackSlots &&
            effective_maximum_cycles_per_layer > 0u &&
            effective_maximum_cycles_per_layer <
                moe_rebalance_policy::kMaxKnapsackMenuOptions;

        struct PreparedLayerState
        {
            std::uint32_t layer = 0u;
            bool active = false;
            std::vector<std::uint64_t> counts;
            std::vector<std::int32_t> current;
            std::vector<std::int32_t> desired;
            PlacementScore working_score;
        };
        std::vector<PreparedLayerState> prepared(input.num_layers);
        std::vector<moe_rebalance_policy::MultiLayerKnapsackMenu> knapsack_menus(
            use_knapsack ? input.num_layers : 0u);
        std::vector<std::uint8_t> knapsack_picked(
            use_knapsack ? input.num_layers : 0u, 0u);
        std::vector<std::uint32_t> knapsack_layer_budget(input.num_layers, 0u);
        bool use_knapsack_budget = false;

        for (std::uint32_t layer_offset = 0u;
             layer_offset < input.num_layers;
             ++layer_offset)
        {
            const std::uint32_t layer =
                (input.layer_start_cursor + layer_offset) % input.num_layers;
            auto &state = prepared[layer_offset];
            state.layer = layer;
            state.counts.assign(input.num_experts, 0u);
            std::vector<std::uint64_t> window_deltas(input.num_experts, 0u);
            state.current.assign(input.num_experts, -1);
            std::uint64_t observations = 0u;
            for (std::uint32_t expert = 0u;
                 expert < input.num_experts;
                 ++expert)
            {
                window_deltas[expert] =
                    input.selected_demand[ownerOffset(input, layer, expert)];
                state.counts[expert] = window_deltas[expert];
                std::uint32_t owner_count = 0u;
                for (std::uint32_t participant = 0u;
                     participant < input.targets.size();
                     ++participant)
                {
                    const std::uint64_t word = input.collected_state[
                        stateOffset(input, participant, layer, expert)];

                    if (moe_rebalance_policy::
                            collectedStateAuthoritativeOwner(word))
                    {
                        if (!moe_rebalance_policy::
                                collectedStatePhysicallyResident(word))
                        {
                            throw std::invalid_argument(
                                "ExpertOverlay snapshot owner is not physically resident");
                        }
                        state.current[expert] = static_cast<std::int32_t>(participant);
                        ++owner_count;
                    }
                }
                if (owner_count != 1u)
                {
                    throw std::invalid_argument(
                        "ExpertOverlay snapshot must publish exactly one durable owner per expert");
                }
                observations = saturatingAdd(observations, state.counts[expert]);
                plan.candidate_vertex[ownerOffset(input, layer, expert)] =
                    state.current[expert];
            }
            plan.evidence.snapshot_observations = saturatingAdd(
                plan.evidence.snapshot_observations, observations);
            std::vector<std::uint8_t> admission_eligible(input.num_experts, 1u);
            if (observations > 0u)
            {
                const std::uint32_t next_wave =
                    ++plan.next_admission_wave_counters[layer];
                const bool do_decay =
                    input.economy->admission_decay_wave_period > 0u &&
                    (next_wave % input.economy->admission_decay_wave_period) ==
                        0u;
                const std::size_t filter_base =
                    static_cast<std::size_t>(layer) * layer_filter_bytes;
                for (std::uint32_t byte_idx = 0u;
                     byte_idx < layer_filter_bytes;
                     ++byte_idx)
                {
                    std::uint8_t packed =
                        plan.next_admission_filter_state[filter_base + byte_idx];
                    const std::uint32_t e_base = byte_idx * 4u;
                    for (std::uint32_t lane = 0u;
                         lane < 4u && e_base + lane < input.num_experts;
                         ++lane)
                    {
                        const std::uint32_t e = e_base + lane;
                        packed = moe_rebalance_policy::
                            moeOverlayAdmissionFilterUpdateLane(
                                packed, lane, window_deltas[e] > 0u);
                        const std::uint32_t seen = moe_rebalance_policy::
                            moeOverlayAdmissionFilterGetSeen(packed, lane);
                        admission_eligible[e] =
                            moe_rebalance_policy::moeOverlayAdmissionEligible(
                                window_deltas[e],
                                seen,
                                input.economy->admission_min_hits,
                                input.economy->admission_min_seen)
                                ? 1u
                                : 0u;
                    }
                    if (do_decay)
                    {
                        packed = moe_rebalance_policy::
                            moeOverlayAdmissionFilterDecayByte(packed);
                    }
                    plan.next_admission_filter_state[filter_base + byte_idx] =
                        packed;
                }
            }
            if (observations < input.minimum_window_activations)
                continue;

            /* The snapshot supplies this phase's delta and durable owner. The
             * measured-economy input represents the device's already-updated
             * phase histories (cumulative when historical_window_weight == 0,
             * Q8 fixed-point EWMA when historical_window_weight > 0). */
            for (std::uint32_t expert = 0u;
                 expert < input.num_experts;
                 ++expert)
            {
                std::uint64_t historical = 0u;
                // The oracle uses exactly the same source-complete history
                // as the device authority; MTP verifier demand is not decode.
                for (std::uint32_t phase = 0u;
                     phase < kMoEOverlayDeviceControllerDemandPhaseCount; ++phase)
                {
                    historical = saturatingAdd(historical,
                        input.economy->phase_expert_demand[demandOffset(
                            input, phase, layer, expert)]);
                }
                if (input.economy->historical_window_weight == 0u &&
                    historical < state.counts[expert])
                {
                    throw std::invalid_argument(
                        "ExpertOverlay measured demand predates the current device snapshot");
                }
                state.counts[expert] = historical;
            }

            state.desired = desiredOwners(
                input, state.current, state.counts, priorities, admission_eligible);
            state.working_score = scoreLayer(
                input, state.current, state.counts, priorities);
            state.active = true;

            if (use_knapsack)
            {
                auto &menu = knapsack_menus[layer_offset];
                menu = moe_rebalance_policy::MultiLayerKnapsackMenu{};
                const std::uint32_t max_menu_cycles = std::min<std::uint32_t>(
                    effective_maximum_cycles_per_layer,
                    moe_rebalance_policy::kMaxKnapsackMenuOptions - 1u);
                auto sim_current = state.current;
                PlacementScore sim_score = state.working_score;
                std::vector<bool> sim_excluded(input.num_experts, false);
                std::uint64_t cum_net_benefit = 0u;
                std::uint32_t cum_commands = 0u;
                for (std::uint32_t step = 0u; step < max_menu_cycles; ++step)
                {
                    std::vector<bool> enumerated = sim_excluded;
                    std::vector<std::uint32_t> best_cycle;
                    CycleEconomyScore best_economy;
                    while (true)
                    {
                        const auto cycle = findCycle(
                            sim_current,
                            state.desired,
                            enumerated,
                            input.targets.size());
                        if (cycle.empty())
                            break;
                        for (const std::uint32_t expert : cycle)
                            enumerated[expert] = true;
                        if (cum_commands + cycle.size() > maximum_commands)
                            continue;
                        auto candidate = sim_current;
                        for (const std::uint32_t expert : cycle)
                            candidate[expert] = state.desired[expert];
                        const PlacementScore candidate_score = scoreLayer(
                            input, candidate, state.counts, priorities);
                        const bool improves_priority =
                            candidate_score.priority_cost < sim_score.priority_cost;
                        const bool targets_skew = !improves_priority &&
                            samePriorityCycleIsEligible(
                                input, sim_current, state.desired, state.counts, cycle);
                        if (!improves_priority && !targets_skew)
                        {
                            for (const std::uint32_t expert : cycle)
                                sim_excluded[expert] = true;
                            continue;
                        }
                        const CycleEconomyScore economy = scoreEconomyCycle(
                            input,
                            sim_current,
                            state.desired,
                            candidate,
                            state.counts,
                            priorities,
                            cycle,
                            layer);
                        if (!economy.eligible())
                        {
                            for (const std::uint32_t expert : cycle)
                                sim_excluded[expert] = true;
                            continue;
                        }
                        if (best_cycle.empty() ||
                            economyScoreBetter(economy, best_economy))
                        {
                            best_cycle = cycle;
                            best_economy = economy;
                        }
                    }
                    if (best_cycle.empty())
                        break;
                    for (const std::uint32_t expert : best_cycle)
                        sim_current[expert] = state.desired[expert];
                    sim_score = scoreLayer(
                        input, sim_current, state.counts, priorities);
                    std::fill(sim_excluded.begin(), sim_excluded.end(), false);
                    cum_net_benefit = saturatingAdd(
                        cum_net_benefit, best_economy.projected_net_benefit_ns);
                    cum_commands += static_cast<std::uint32_t>(best_cycle.size());
                    const std::uint32_t k = step + 1u;
                    menu.cycles[k] = static_cast<std::uint8_t>(k);
                    menu.commands[k] = static_cast<std::uint8_t>(
                        std::min<std::uint32_t>(cum_commands, 255u));
                    menu.net_benefit_ns[k] = cum_net_benefit;
                    menu.option_count = static_cast<std::uint8_t>(k + 1u);
                }
            }
        }

        if (use_knapsack)
        {
            moe_rebalance_policy::MultiLayerKnapsackScratch ks_scratch{};
            moe_rebalance_policy::solveMultiLayerKnapsack1D(
                knapsack_menus.data(),
                input.num_layers,
                input.maximum_cycles_per_wave,
                knapsack_picked.data(),
                ks_scratch);
            std::uint32_t total_picked_cycles = 0u;
            for (std::uint32_t layer_offset = 0u;
                 layer_offset < input.num_layers;
                 ++layer_offset)
            {
                const std::uint32_t layer = prepared[layer_offset].layer;
                const std::uint8_t opt = knapsack_picked[layer_offset];
                const std::uint32_t cap = knapsack_menus[layer_offset].cycles[opt];
                knapsack_layer_budget[layer] = cap;
                total_picked_cycles += cap;
            }
            use_knapsack_budget = total_picked_cycles > 0u;
        }

        for (std::uint32_t layer_offset = 0u;
             layer_offset < input.num_layers;
             ++layer_offset)
        {
            auto &state = prepared[layer_offset];
            if (!state.active)
                continue;
            const std::uint32_t layer = state.layer;
            auto &current = state.current;
            const auto &counts = state.counts;
            const auto &desired = state.desired;
            PlacementScore working_score = state.working_score;

            plan.evidence.priority_cost_before = saturatingAdd(
                plan.evidence.priority_cost_before,
                working_score.priority_cost);
            plan.evidence.same_priority_makespan_before = saturatingAdd(
                plan.evidence.same_priority_makespan_before,
                working_score.same_priority_makespan);

            const std::uint32_t layer_cycle_cap = use_knapsack_budget
                ? knapsack_layer_budget[layer]
                : effective_maximum_cycles_per_layer;
            if (use_knapsack_budget && layer_cycle_cap == 0u)
            {
                plan.evidence.priority_cost_after = saturatingAdd(
                    plan.evidence.priority_cost_after,
                    working_score.priority_cost);
                plan.evidence.same_priority_makespan_after = saturatingAdd(
                    plan.evidence.same_priority_makespan_after,
                    working_score.same_priority_makespan);
                continue;
            }

            bool layer_changed = false;
            std::uint32_t layer_cycles = 0u;
            std::vector<bool> excluded(input.num_experts, false);
            while (plan.evidence.accepted_cycles <
                       input.maximum_cycles_per_wave &&
                   layer_cycles < layer_cycle_cap)
            {
                const auto preferred_objective =
                    axis_progress.nextObjective(
                        input.maximum_cycles_per_wave,
                        plan.evidence.accepted_cycles);
                std::vector<bool> enumerated = excluded;
                std::vector<std::uint32_t> best_cycle;
                CycleEconomyScore best_economy;
                std::vector<std::uint32_t> fallback_cycle;
                CycleEconomyScore fallback_economy;
                while (true)
                {
                    const auto cycle = findCycle(
                        current,
                        desired,
                        enumerated,
                        input.targets.size());
                    if (cycle.empty())
                        break;
                    for (const std::uint32_t expert : cycle)
                        enumerated[expert] = true;
                    if (plan.commands.size() + cycle.size() >
                        maximum_commands)
                    {
                        continue;
                    }

                    auto candidate = current;
                    for (const std::uint32_t expert : cycle)
                        candidate[expert] = desired[expert];
                    const PlacementScore candidate_score = scoreLayer(
                        input, candidate, counts, priorities);
                    const bool improves_priority =
                        candidate_score.priority_cost <
                        working_score.priority_cost;
                    const bool targets_skew = !improves_priority &&
                        samePriorityCycleIsEligible(
                            input,
                            current,
                            desired,
                            counts,
                            cycle);
                    if (!improves_priority && !targets_skew)
                    {
                        ++plan.evidence.rejected_cycles;
                        for (const std::uint32_t expert : cycle)
                            excluded[expert] = true;
                        continue;
                    }

                    const CycleEconomyScore economy = scoreEconomyCycle(
                        input,
                        current,
                        desired,
                        candidate,
                        counts,
                        priorities,
                        cycle,
                        layer);
                    plan.evidence.residency_rejected_cycles +=
                        economy.residency_eligible ? 0u : 1u;
                    plan.evidence.phase_tradeoff_candidates +=
                        economy.phase_non_regressing ? 0u : 1u;
                    plan.evidence.improvement_floor_rejected_cycles +=
                        economy.improvement_floor_met ? 0u : 1u;
                    plan.evidence.payoff_rejected_cycles +=
                        economy.improvement_floor_met &&
                                !economy.payoff_eligible
                            ? 1u
                            : 0u;
                    if (!economy.eligible())
                    {
                        ++plan.evidence.rejected_cycles;
                        for (const std::uint32_t expert : cycle)
                            excluded[expert] = true;
                        continue;
                    }
                    if (fallback_cycle.empty() ||
                        economyScoreBetter(economy, fallback_economy))
                    {
                        fallback_cycle = cycle;
                        fallback_economy = economy;
                    }
                    const bool advances_participant =
                        candidate_score.same_priority_makespan <
                        working_score.same_priority_makespan;
                    if (moe_rebalance_policy::
                            DynamicPlacementAxisProgress::matches(
                                preferred_objective,
                                improves_priority,
                                advances_participant) &&
                        (best_cycle.empty() ||
                         economyScoreBetter(economy, best_economy)))
                    {
                        best_cycle = cycle;
                        best_economy = economy;
                    }
                }

                /* Reservation is wave-wide on the final remaining slot: inspect
                 * later layers before spending the last cycle on fallback, but
                 * never starve TierResidency across earlier layers while extra
                 * slots remain available. Disabled when Track 103 MCKP already
                 * allocated exact per-layer cycle budgets across all layers. */
                const std::uint32_t remaining_cycles =
                    input.maximum_cycles_per_wave >
                            plan.evidence.accepted_cycles
                        ? input.maximum_cycles_per_wave -
                              plan.evidence.accepted_cycles
                        : 0u;
                if (!use_knapsack_budget &&
                    moe_rebalance_policy::DynamicPlacementAxisProgress::
                        searchesLaterLayerBeforeFallback(
                            preferred_objective,
                            !best_cycle.empty(),
                            layer_offset,
                            input.num_layers,
                            remaining_cycles,
                            has_multi_participant_tier))
                {
                    break;
                }

                /* After the complete layer scan, a missing preferred axis
                 * never suppresses an otherwise economical wave. */
                if (best_cycle.empty())
                {
                    best_cycle = std::move(fallback_cycle);
                    best_economy = fallback_economy;
                }
                if (best_cycle.empty())
                    break;
                auto candidate = current;
                for (const std::uint32_t expert : best_cycle)
                    candidate[expert] = desired[expert];
                const PlacementScore candidate_score = scoreLayer(
                    input, candidate, counts, priorities);
                const bool advances_priority =
                    candidate_score.priority_cost <
                    working_score.priority_cost;
                const bool advances_participant =
                    candidate_score.same_priority_makespan <
                    working_score.same_priority_makespan;
                axis_progress.observe(
                    advances_priority, advances_participant);
                bool crosses_tier = false, stays_in_tier = false;
                for (const auto expert : best_cycle)
                {
                    const bool same = input.targets[current[expert]].tier_index == input.targets[desired[expert]].tier_index;
                    crosses_tier = crosses_tier || !same;
                    stays_in_tier = stays_in_tier || same;
                }
                const auto movement_axis = crosses_tier
                    ? (stays_in_tier ? MoEOverlayDeviceMovementAxis::Combined : MoEOverlayDeviceMovementAxis::TierResidency)
                    : MoEOverlayDeviceMovementAxis::ParticipantPlacement;

                for (const std::uint32_t expert : best_cycle)
                {
                    const auto source = static_cast<std::uint32_t>(
                        current[expert]);
                    const auto destination = static_cast<std::uint32_t>(
                        desired[expert]);
                    plan.commands.push_back({
                        .op = static_cast<std::uint32_t>(
                            MoEOverlayDeviceMovementOp::DurableMove),
                        .layer = layer,
                        .expert = expert,
                        .source_target = input.targets[source].target,
                        .destination_target = input.targets[destination].target,
                        .flags = moeOverlayMovementFlags(
                            movement_axis, plan.evidence.accepted_cycles + 1u),
                        .payload_bytes =
                            input.payload_bytes_per_layer[layer],
                        .source_epoch = input.base_epoch,
                        .candidate_epoch = input.base_epoch + 1u,
                    });
                    const auto source_priority =
                        input.targets[source].tier_priority;
                    const auto destination_priority =
                        input.targets[destination].tier_priority;
                    if (destination_priority < source_priority)
                        ++plan.evidence.promotions;
                    else if (destination_priority > source_priority)
                        ++plan.evidence.demotions;
                    else
                        ++plan.evidence.same_priority_moves;
                    plan.candidate_vertex[ownerOffset(input, layer, expert)] =
                        static_cast<std::int32_t>(destination);
                }
                current = std::move(candidate);
                /*
                 * Economy rejection is placement-relative. A cycle that did
                 * not shorten the old critical path can become profitable
                 * after this accepted cycle removes the former straggler.
                 * Retaining its search exclusion would freeze a stale
                 * bottleneck view and stop an otherwise economical wave after
                 * one move. Re-enumerate from the new owner map; immutable
                 * hysteresis and capacity gates are evaluated again below.
                 */
                std::fill(excluded.begin(), excluded.end(), false);
                working_score = candidate_score;
                plan.evidence.projected_service_gain_ns = saturatingAdd(
                    plan.evidence.projected_service_gain_ns,
                    best_economy.projected_service_gain_ns);
                plan.evidence.projected_transfer_and_repack_ns =
                    saturatingAdd(
                        plan.evidence.projected_transfer_and_repack_ns,
                        best_economy.transfer_and_repack_ns);
                plan.evidence.projected_inference_interference_ns =
                    saturatingAdd(
                        plan.evidence.projected_inference_interference_ns,
                        best_economy.inference_interference_ns);
                plan.evidence.projected_net_benefit_ns = saturatingAdd(
                    plan.evidence.projected_net_benefit_ns,
                    best_economy.projected_net_benefit_ns);
                ++plan.evidence.accepted_cycles;
                ++layer_cycles;
                layer_changed = true;
            }
            if (layer_changed)
            {
                ++plan.evidence.changed_layers;
                plan.evidence.layer_scan_next = (layer + 1u) % input.num_layers;
            }
            plan.evidence.priority_cost_after = saturatingAdd(
                plan.evidence.priority_cost_after,
                working_score.priority_cost);
            plan.evidence.same_priority_makespan_after = saturatingAdd(
                plan.evidence.same_priority_makespan_after,
                working_score.same_priority_makespan);
        }

        std::sort(
            plan.commands.begin(), plan.commands.end(),
            [](const auto &left, const auto &right)
            {
                if (left.destination_target.word() !=
                    right.destination_target.word())
                {
                    return left.destination_target.word() <
                           right.destination_target.word();
                }
                if (left.layer != right.layer)
                    return left.layer < right.layer;
                return left.expert < right.expert;
            });
        for (std::uint32_t ordinal = 0u;
             ordinal < plan.commands.size();
             ++ordinal)
        {
            plan.commands[ordinal].ordinal = ordinal;
            plan.commands[ordinal].payload_slot = ordinal;
        }
        return plan;
    }

    std::vector<std::uint64_t>
    MoEOverlayDevicePlacementPolicyReference::advancePhaseDemandHistory(
        MoEOverlayDevicePlacementEconomyInput &economy,
        std::uint32_t num_layers,
        std::uint32_t num_experts,
        const std::vector<std::uint64_t> &phase_window_deltas,
        std::uint32_t active_source_bits)
    {
        const std::size_t plane_words =
            static_cast<std::size_t>(num_layers) * num_experts;
        const std::size_t total_words =
            static_cast<std::size_t>(
                kMoEOverlayDeviceControllerDemandPhaseCount) *
            plane_words;
        if (num_layers == 0u || num_experts == 0u ||
            economy.phase_expert_demand.size() != total_words ||
            phase_window_deltas.size() != total_words ||
            economy.current_window_weight == 0u)
        {
            throw std::invalid_argument(
                "ExpertOverlay phase demand history update geometry is invalid");
        }
        std::vector<std::uint64_t> selected_demand(plane_words, 0u);
        for (std::uint32_t layer = 0u; layer < num_layers; ++layer)
        {
            const std::size_t layer_base =
                static_cast<std::size_t>(layer) * num_experts;
            std::uint64_t layer_observations = 0u;
            for (std::uint32_t expert = 0u; expert < num_experts; ++expert)
            {
                std::uint64_t expert_delta = 0u;
                for (std::uint32_t phase = 0u;
                     phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                     ++phase)
                {
                    if ((active_source_bits & (1u << phase)) == 0u)
                        continue;
                    const std::size_t offset =
                        static_cast<std::size_t>(phase) * plane_words +
                        layer_base + expert;
                    expert_delta =
                        saturatingAdd(expert_delta, phase_window_deltas[offset]);
                }
                selected_demand[layer_base + expert] = expert_delta;
                layer_observations =
                    saturatingAdd(layer_observations, expert_delta);
            }
            if (layer_observations == 0u)
                continue;
            for (std::uint32_t expert = 0u; expert < num_experts; ++expert)
            {
                std::uint64_t combined = 0u;
                for (std::uint32_t phase = 0u;
                     phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                     ++phase)
                {
                    const std::size_t offset =
                        static_cast<std::size_t>(phase) * plane_words +
                        layer_base + expert;
                    const auto update = moeOverlayUpdateDeviceDemandHistoryEwma(
                        economy.phase_expert_demand[offset],
                        combined,
                        phase_window_deltas[offset],
                        economy.historical_window_weight,
                        economy.current_window_weight);
                    economy.phase_expert_demand[offset] =
                        update.updated_phase_count;
                    if ((active_source_bits & (1u << phase)) != 0u)
                        combined = update.combined_count;
                }
            }
        }
        return selected_demand;
    }
} // namespace llaminar2

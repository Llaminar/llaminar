/**
 * @file Test__MoEOverlayDevicePlacementPolicy.cpp
 * @brief Fast adversarial tests for two-axis device overlay placement policy.
 */

#include "execution/moe/DeviceMoERebalancePolicyShared.h"
#include "execution/moe/MoEOverlayDeviceControllerKernels.h"
#include "execution/moe/MoEOverlayDevicePlacementPolicy.h"
#include "execution/moe/MoEOverlayAsyncContentionPolicy.h"
#include "execution/moe/MoEOverlayLogicalTargetPolicy.h"
#include "execution/moe/MoEOverlayCycleSearch.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

namespace llaminar2::test
{
    TEST(MoEOverlayCycleSearch, ParallelDeadEndsHaveParticipantBoundedWork)
    {
        // A balanced 250-edge graph: 0 -> 1 -> 0 closes the requested cycle,
        // while participants 2..5 form a deep dead end with 31 parallel edges
        // per hop. Enumerating paths here costs multiplicatively more work.
        constexpr std::uint32_t participants = 6u, experts = 250u;
        std::array<std::int32_t, experts> current{}, desired{};
        std::array<std::uint8_t, experts> excluded{};
        std::uint32_t edge = 0u;
        const auto append = [&](int source, int destination)
        {
            current[edge] = source;
            desired[edge++] = destination;
        };
        append(0, 1);
        for (int source = 1; source < 5; ++source)
            for (int parallel = 0; parallel < 31; ++parallel) append(source, source + 1);
        for (int source = 5; source > 1; --source)
            for (int parallel = 0; parallel < 31; ++parallel) append(source, source - 1);
        append(1, 0);
        ASSERT_EQ(edge, experts);
        std::array<std::uint8_t, participants> visited{};
        std::array<std::uint32_t, participants> sources{}, next_edges{}, cycle{};
        const auto result = findMoEOverlayPlacementCycle(
            current.data(), desired.data(), excluded, participants, experts,
            visited.data(), sources.data(), next_edges.data(), cycle.data());
        ASSERT_EQ(result.length, 2u);
        EXPECT_EQ(cycle[0], 0u);
        EXPECT_EQ(cycle[1], experts - 1u);
        // This is a structural work-count assertion, not a timing/perf gate.
        EXPECT_LE(result.edge_visits, participants * experts);
    }

    TEST(MoEOverlayCycleSearch, ExhaustiveSmallGraphsRetainCanonicalCycleOrder)
    {
        // All directed four-edge graphs on three participants, including
        // unbalanced graphs and excluded edges, against independent exhaustive
        // simple-path enumeration. Only this tiny test oracle backtracks marks.
        for (std::uint32_t encoding = 0u; encoding < 6561u; ++encoding)
        {
            std::array<std::int32_t, 4> current{}, desired{};
            auto remaining = encoding;
            for (unsigned edge = 0u; edge < 4u; ++edge)
            {
                current[edge] = remaining % 3u; remaining /= 3u;
                desired[edge] = remaining % 3u; remaining /= 3u;
            }
            for (unsigned mask : {0u, 5u, 15u})
            {
                std::array<std::uint8_t, 4> excluded{};
                for (unsigned edge = 0u; edge < 4u; ++edge)
                    excluded[edge] = (mask >> edge) & 1u;
                std::vector<std::uint32_t> expected;
                for (unsigned first = 0u; first < 4u && expected.empty(); ++first)
                {
                    if (excluded[first] || current[first] == desired[first]) continue;
                    std::array<bool, 3> seen{};
                    seen[current[first]] = seen[desired[first]] = true;
                    std::vector<std::uint32_t> path{first};
                    std::function<bool(int)> close = [&](int source)
                    {
                        for (unsigned edge = 0u; edge < 4u; ++edge)
                        {
                            if (excluded[edge] || edge == first || current[edge] != source ||
                                current[edge] == desired[edge]) continue;
                            path.push_back(edge);
                            if (desired[edge] == current[first]) return true;
                            if (!seen[desired[edge]])
                            {
                                seen[desired[edge]] = true;
                                if (close(desired[edge])) return true;
                                seen[desired[edge]] = false;
                            }
                            path.pop_back();
                        }
                        return false;
                    };
                    if (close(desired[first])) expected = path;
                }
                std::array<std::uint8_t, 3> visited{};
                std::array<std::uint32_t, 3> sources{}, next_edges{}, cycle{};
                const auto result = findMoEOverlayPlacementCycle(
                    current.data(), desired.data(), excluded, 3u, 4u,
                    visited.data(), sources.data(), next_edges.data(), cycle.data());
                EXPECT_EQ((std::vector<std::uint32_t>(cycle.begin(), cycle.begin() + result.length)), expected)
                    << "graph=" << encoding << " exclusions=" << mask;
            }
        }
    }

    namespace
    {
        /** Attach exact synthetic measured costs matching the device ABI. */
        void attachMeasuredEconomy(
            MoEOverlayDevicePlacementPolicyInput *input)
        {
            if (!input)
                throw std::invalid_argument("test economy input is null");
            std::vector<std::int32_t> priorities;
            for (const auto &participant : input->targets)
                priorities.push_back(participant.tier_priority);
            std::sort(priorities.begin(), priorities.end());
            priorities.erase(
                std::unique(priorities.begin(), priorities.end()),
                priorities.end());
            for (auto &participant : input->targets)
            {
                participant.tier_index = static_cast<std::int32_t>(
                    std::lower_bound(
                        priorities.begin(),
                        priorities.end(),
                        participant.tier_priority) -
                    priorities.begin());
            }

            MoEOverlayDevicePlacementEconomyInput economy;
            economy.tier_count = static_cast<std::uint32_t>(priorities.size());
            economy.routed_experts_per_token = 1u;
            economy.transaction_generation = 1u;
            const std::size_t plane_words =
                static_cast<std::size_t>(input->num_layers) *
                input->num_experts;
            economy.phase_expert_demand.assign(
                kMoEOverlayDeviceControllerDemandPhaseCount * plane_words,
                0u);
            input->selected_demand.assign(plane_words, 0u);
            for (std::uint32_t layer = 0u;
                 layer < input->num_layers;
                 ++layer)
            {
                for (std::uint32_t expert = 0u;
                     expert < input->num_experts;
                     ++expert)
                {
                    std::uint64_t demand = 0u;
                    for (std::uint32_t participant = 0u;
                         participant < input->targets.size();
                         ++participant)
                    {
                        demand += moe_rebalance_policy::
                            collectedStateActivationCount(
                                input->collected_state[
                                    (static_cast<std::size_t>(participant) *
                                         input->num_layers +
                                     layer) *
                                        input->num_experts +
                                    expert]);
                    }
                    input->selected_demand[static_cast<std::size_t>(layer) * input->num_experts + expert] = demand;
                    economy.phase_expert_demand[
                        (static_cast<std::size_t>(
                             kMoEOverlayDeviceControllerEconomyPrefillPhase) *
                             input->num_layers +
                         layer) *
                            input->num_experts +
                        expert] = demand;
                }
            }
            economy.service_costs.assign(
                input->targets.size() *
                    input->num_layers *
                    kMoEOverlayDeviceControllerEconomyServicePhaseCount,
                0u);
            for (std::uint32_t target = 0u; target < input->targets.size(); ++target)
            {
                const auto tier = static_cast<std::uint32_t>(input->targets[target].tier_index);
                for (std::uint32_t layer = 0u;
                     layer < input->num_layers;
                     ++layer)
                {
                    for (std::uint32_t phase = 0u;
                         phase <
                             kMoEOverlayDeviceControllerEconomyServicePhaseCount;
                         ++phase)
                    {
                        economy.service_costs[
                            (static_cast<std::size_t>(target) *
                                 input->num_layers +
                             layer) *
                                kMoEOverlayDeviceControllerEconomyServicePhaseCount +
                            phase] = 10u + tier * 90u;
                    }
                }
            }
            economy.migration_costs.assign(
                input->targets.size() * input->targets.size() *
                    input->num_layers,
                {});
            for (std::uint32_t source = 0u;
                 source < input->targets.size();
                 ++source)
            {
                for (std::uint32_t destination = 0u;
                     destination < input->targets.size();
                     ++destination)
                {
                    if (source == destination)
                        continue;
                    for (std::uint32_t layer = 0u;
                         layer < input->num_layers;
                         ++layer)
                    {
                        economy.migration_costs[
                            (static_cast<std::size_t>(source) *
                                 input->targets.size() +
                             destination) *
                                input->num_layers +
                            layer] = {
                            .transfer_and_repack_ns = 1u,
                            .inference_interference_ns = 0u,
                        };
                    }
                }
            }
            economy.last_moved_generation.assign(
                plane_words,
                kMoEOverlayDeviceControllerNeverMovedGeneration);
            economy.payoff_horizon_tokens = 65'536u;
            input->economy = std::move(economy);
        }

        /** Build one layer whose histogram counts live on the durable owner. */
        MoEOverlayDevicePlacementPolicyInput input(
            std::vector<std::int32_t> priorities,
            const std::vector<std::int32_t> &owners,
            const std::vector<std::uint64_t> &counts,
            std::uint32_t maximum_cycles = 16u)
        {
            if (owners.size() != counts.size())
                throw std::invalid_argument("test owner/count geometry differs");
            MoEOverlayDevicePlacementPolicyInput result;
            result.num_layers = 1u;
            result.num_experts = static_cast<std::uint32_t>(owners.size());
            for (std::uint32_t participant = 0u;
                 participant < priorities.size();
                 ++participant)
            {
                result.targets.push_back({
                    .vertex_index = participant,
                    .tier_priority = priorities[participant],
                    .target = MoEOverlayRouteTarget::whole(static_cast<std::int32_t>(participant)),
                });
            }
            result.collected_state.assign(
                priorities.size() * owners.size(), 0u);
            for (std::uint32_t expert = 0u;
                 expert < owners.size();
                 ++expert)
            {
                const auto owner = static_cast<std::uint32_t>(owners[expert]);
                result.collected_state[
                    static_cast<std::size_t>(owner) * owners.size() + expert] =
                    moe_rebalance_policy::packCollectedState(
                        counts[expert],
                        /*active_transfer_slots=*/0u,
                        /*physically_resident=*/true,
                        /*transfer_backed=*/false,
                        /*authoritative_owner=*/true);
            }
            result.payload_bytes_per_layer = {4096u};
            result.base_epoch = 7u;
            result.minimum_window_activations = 1u;
            result.maximum_cycles_per_wave = maximum_cycles;
            result.command_capacity =
                static_cast<std::uint32_t>(owners.size());
            attachMeasuredEconomy(&result);
            return result;
        }

        /** Count candidate owners for one participant after the wave. */
        std::size_t ownerCount(
            const MoEOverlayDevicePlacementPolicyPlan &plan,
            std::int32_t participant)
        {
            return static_cast<std::size_t>(std::count(
                plan.candidate_vertex.begin(),
                plan.candidate_vertex.end(),
                participant));
        }

        /** Assert the fixed logical movement ABI for every emitted command. */
        void expectCanonicalCommands(
            const MoEOverlayDevicePlacementPolicyPlan &plan)
        {
            for (std::uint32_t index = 0u;
                 index < plan.commands.size();
                 ++index)
            {
                const auto &command = plan.commands[index];
                EXPECT_EQ(command.magic,
                          kMoEOverlayDeviceMovementCommandMagic);
                EXPECT_EQ(command.version,
                          kMoEOverlayDeviceMovementCommandVersion);
                EXPECT_EQ(command.ordinal, index);
                EXPECT_EQ(command.payload_slot, index);
                EXPECT_EQ(command.payload_bytes, 4096u);
                EXPECT_EQ(command.source_epoch, 7u);
                EXPECT_EQ(command.candidate_epoch, 8u);
                ASSERT_TRUE(command.source_target.isWhole());
                ASSERT_TRUE(command.destination_target.isWhole());
                EXPECT_NE(command.source_target.word(),
                          command.destination_target.word());
                EXPECT_GE(moeOverlayMovementCycle(command.flags), 1u);
                EXPECT_LE(moeOverlayMovementCycle(command.flags),
                          plan.evidence.accepted_cycles);
                const auto axis = moeOverlayMovementAxis(command.flags);
                EXPECT_TRUE(
                    axis == MoEOverlayDeviceMovementAxis::TierResidency ||
                    axis ==
                        MoEOverlayDeviceMovementAxis::ParticipantPlacement ||
                    axis == MoEOverlayDeviceMovementAxis::Combined)
                    << "device policy must author every movement objective";
                if (index == 0u)
                    continue;
                const auto &previous = plan.commands[index - 1u];
                EXPECT_TRUE(
                    previous.destination_target.word() <
                        command.destination_target.word() ||
                    (previous.destination_target.word() ==
                         command.destination_target.word() &&
                     (previous.layer < command.layer ||
                      (previous.layer == command.layer &&
                       previous.expert < command.expert))));
            }
        }
    } // namespace

    /** @test Actual measured policy author retains every admitted original group. */
    TEST(Test__MoEOverlayDevicePlacementPolicy, AuthoredCycleIdsSurviveTwoAndFiveCycleBudgets)
    {
        for (const std::uint32_t budget : {2u, 5u})
        {
            auto policy_input = input(
                {0, 0, 17, 17},
                {2, 2, 3, 3, 0, 0, 1, 1},
                {800, 700, 600, 500, 40, 30, 20, 10}, budget);
            const auto first = policy_input.collected_state;
            policy_input.num_layers = 2u;
            policy_input.collected_state.assign(4u * 2u * 8u, 0u);
            for (std::uint32_t participant = 0u; participant < 4u; ++participant)
                for (std::uint32_t layer = 0u; layer < 2u; ++layer)
                    std::copy_n(first.begin() + participant * 8u, 8u,
                        policy_input.collected_state.begin() + (participant * 2u + layer) * 8u);
            policy_input.payload_bytes_per_layer = {4096u, 4096u};
            policy_input.command_capacity = 16u;
            attachMeasuredEconomy(&policy_input);
            const auto plan = MoEOverlayDevicePlacementPolicyReference::planDynamic(policy_input);
            ASSERT_EQ(plan.evidence.accepted_cycles, budget);
            expectCanonicalCommands(plan);
            for (std::uint32_t id = 1u; id <= budget; ++id)
            {
                const auto count = std::count_if(plan.commands.begin(), plan.commands.end(),
                    [id](const auto &entry) { return moeOverlayMovementCycle(entry.flags) == id; });
                EXPECT_GE(count, 2);
            }
        }
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         AdversarialTwoPriorityLayoutPromotesHotExpertsAndDemotesColdExperts)
    {
        const auto policy_input = input(
            /*priorities=*/{0, 0, 17, 17},
            /*owners=*/{2, 2, 3, 3, 0, 0, 1, 1},
            /*counts=*/{800, 700, 600, 500, 40, 30, 20, 10});

        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        ASSERT_TRUE(plan.hasMovement());
        EXPECT_TRUE(plan.evidence.improves());
        EXPECT_EQ(plan.evidence.promotions, 4u);
        EXPECT_EQ(plan.evidence.demotions, 4u);
        EXPECT_EQ(plan.evidence.same_priority_moves, 0u);
        EXPECT_LT(plan.evidence.priority_cost_after,
                  plan.evidence.priority_cost_before);
        for (std::int32_t participant = 0; participant < 4; ++participant)
            EXPECT_EQ(ownerCount(plan, participant), 2u);
        expectCanonicalCommands(plan);
    }

    /**
     * @brief Cross-tier economy is the complete concurrent layer makespan.
     *
     * Every tier has the same synthetic per-activation service cost, so summing
     * only the experts named by a capacity-preserving cycle reports no change.
     * The adversarial owner map nevertheless leaves one participant with 1500
     * activations while the desired map has a 1300-activation critical path.
     * Production executes those participants concurrently and must admit that
     * real makespan reduction.
     */
    TEST(Test__MoEOverlayDevicePlacementPolicy,
         CrossTierEconomyUsesWholeLayerConcurrentCriticalPath)
    {
        auto policy_input = input(
            /*priorities=*/{0, 0, 17, 17},
            /*owners=*/{2, 2, 3, 3, 0, 0, 1, 1},
            /*counts=*/{800, 700, 600, 500, 40, 30, 20, 10},
            /*maximum_cycles=*/1u);
        ASSERT_TRUE(policy_input.economy.has_value());
        std::fill(
            policy_input.economy->service_costs.begin(),
            policy_input.economy->service_costs.end(),
            10u);
        policy_input.dynamic_minimum_improvement_per_mille = 0u;

        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        ASSERT_TRUE(plan.hasMovement());
        EXPECT_EQ(plan.evidence.accepted_cycles, 1u);
        EXPECT_GT(plan.evidence.projected_service_gain_ns, 0u);
        EXPECT_GT(plan.evidence.projected_net_benefit_ns, 0u);
        EXPECT_LT(plan.evidence.priority_cost_after,
                  plan.evidence.priority_cost_before);
    }

    /**
     * @brief A bounded device wave must not starve one independent Dynamic axis.
     *
     * This reproduces the CUDA2/ROCm4 depth-one production failure.  The
     * topology exposes profitable tier exchanges and a profitable same-tier
     * correction, but pure net-benefit ordering spends both available cycle
     * slots on tier residency.  The device authority must reserve the second
     * slot for participant placement while retaining every ordinary economy,
     * capacity, and hysteresis gate.
     */
    TEST(Test__MoEOverlayDevicePlacementPolicy,
         TwoCycleWaveAdvancesTierAndParticipantObjectives)
    {
        auto policy_input = input(
            /*priorities=*/{0, 0, 17, 17, 17, 17},
            /*owners=*/{
                3, 4, 5, 3, 5, 0,
                1, 2, 4, 1, 0, 2,
            },
            /*counts=*/{
                1487, 1135, 990, 832,
                821, 631, 493, 327,
                221, 194, 146, 50,
            },
            /*maximum_cycles=*/2u);
        policy_input.dynamic_maximum_cycles_per_layer = 2u;
        policy_input.dynamic_imbalance_threshold_per_mille = 1000u;
        policy_input.dynamic_minimum_improvement_per_mille = 0u;

        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        ASSERT_TRUE(plan.hasMovement());
        ASSERT_EQ(plan.evidence.accepted_cycles, 2u);

        bool advances_tier = false;
        bool advances_participant = false;
        for (const auto &command : plan.commands)
        {
            const auto axis = moeOverlayMovementAxis(command.flags);
            advances_tier = advances_tier ||
                axis == MoEOverlayDeviceMovementAxis::TierResidency ||
                axis == MoEOverlayDeviceMovementAxis::Combined;
            advances_participant = advances_participant ||
                axis == MoEOverlayDeviceMovementAxis::ParticipantPlacement ||
                axis == MoEOverlayDeviceMovementAxis::Combined;
        }
        EXPECT_TRUE(advances_tier);
        EXPECT_TRUE(advances_participant)
            << "bounded net-benefit ordering starved within-tier skew correction";
    }

    /**
     * @brief Axis reservation searches later layers before spending its slot.
     *
     * Layer zero exposes one profitable tier exchange but no participant
     * correction. Layer one is already tier-optimal and exposes one profitable
     * same-tier correction. A two-cycle wave must not consume both slots in
     * layer zero merely because the participant objective lives later in the
     * device-owned layer cursor.
     */
    TEST(Test__MoEOverlayDevicePlacementPolicy,
         TwoCycleWaveSearchesLaterLayersBeforeEconomyFallback)
    {
        constexpr std::array<std::int32_t, 12> layer_zero_owners = {
            0, 1, 5, 0, 2, 3,
            4, 1, 5, 4, 3, 2,
        };
        constexpr std::array<std::int32_t, 12> layer_one_owners = {
            0, 1, 1, 0, 4, 5,
            5, 3, 4, 3, 2, 2,
        };
        constexpr std::array<std::uint64_t, 12> counts = {
            1449, 1391, 1371, 1216,
            1133, 993, 858, 837,
            761, 507, 364, 80,
        };
        auto policy_input = input(
            /*priorities=*/{0, 0, 17, 17, 17, 17},
            std::vector<std::int32_t>(
                layer_zero_owners.begin(), layer_zero_owners.end()),
            std::vector<std::uint64_t>(counts.begin(), counts.end()),
            /*maximum_cycles=*/2u);
        policy_input.num_layers = 2u;
        policy_input.collected_state.assign(
            policy_input.targets.size() * policy_input.num_layers *
                policy_input.num_experts,
            0u);
        for (std::uint32_t layer = 0u;
             layer < policy_input.num_layers;
             ++layer)
        {
            const auto &owners = layer == 0u
                                     ? layer_zero_owners
                                     : layer_one_owners;
            for (std::uint32_t expert = 0u;
                 expert < policy_input.num_experts;
                 ++expert)
            {
                const auto owner = static_cast<std::uint32_t>(owners[expert]);
                policy_input.collected_state[
                    (static_cast<std::size_t>(owner) *
                         policy_input.num_layers +
                     layer) *
                        policy_input.num_experts +
                    expert] = moe_rebalance_policy::packCollectedState(
                    counts[expert],
                    /*active_transfer_slots=*/0u,
                    /*physically_resident=*/true,
                    /*transfer_backed=*/false,
                    /*authoritative_owner=*/true);
            }
        }
        policy_input.payload_bytes_per_layer = {4096u, 4096u};
        policy_input.dynamic_maximum_cycles_per_layer = 2u;
        policy_input.dynamic_imbalance_threshold_per_mille = 1000u;
        policy_input.dynamic_minimum_improvement_per_mille = 0u;
        attachMeasuredEconomy(&policy_input);

        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        ASSERT_EQ(plan.evidence.accepted_cycles, 2u);
        EXPECT_EQ(plan.evidence.changed_layers, 2u);

        bool advances_tier = false;
        bool advances_participant = false;
        for (const auto &command : plan.commands)
        {
            const auto axis = moeOverlayMovementAxis(command.flags);
            advances_tier = advances_tier ||
                axis == MoEOverlayDeviceMovementAxis::TierResidency ||
                axis == MoEOverlayDeviceMovementAxis::Combined;
            advances_participant = advances_participant ||
                axis == MoEOverlayDeviceMovementAxis::ParticipantPlacement ||
                axis == MoEOverlayDeviceMovementAxis::Combined;
        }
        EXPECT_TRUE(advances_tier);
        EXPECT_TRUE(advances_participant);
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         OnePriorityLayoutRebalancesSkewWithoutTierMovement)
    {
        const auto policy_input = input(
            /*priorities=*/{4, 4, 4, 4},
            /*owners=*/{0, 0, 1, 1, 2, 2, 3, 3},
            /*counts=*/{1000, 900, 800, 700, 10, 9, 8, 7});

        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        ASSERT_TRUE(plan.hasMovement());
        EXPECT_TRUE(plan.evidence.improves());
        EXPECT_EQ(plan.evidence.promotions, 0u);
        EXPECT_EQ(plan.evidence.demotions, 0u);
        EXPECT_GT(plan.evidence.same_priority_moves, 0u);
        EXPECT_EQ(plan.evidence.priority_cost_after,
                  plan.evidence.priority_cost_before);
        EXPECT_LT(plan.evidence.same_priority_makespan_after,
                  plan.evidence.same_priority_makespan_before);
        EXPECT_TRUE(std::all_of(
            plan.commands.begin(),
            plan.commands.end(),
            [](const auto &command)
            {
                return moeOverlayMovementAxis(command.flags) ==
                       MoEOverlayDeviceMovementAxis::ParticipantPlacement;
            }));
        for (std::int32_t participant = 0; participant < 4; ++participant)
            EXPECT_EQ(ownerCount(plan, participant), 2u);
        expectCanonicalCommands(plan);
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         ArbitraryThreePriorityTopologyPublishesOneClosedParallelCycle)
    {
        const auto policy_input = input(
            /*priorities=*/{-9, 2, 41},
            /*owners=*/{1, 2, 0},
            /*counts=*/{300, 200, 100},
            /*maximum_cycles=*/1u);

        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        ASSERT_TRUE(plan.hasMovement());
        ASSERT_EQ(plan.commands.size(), 3u);
        EXPECT_EQ(plan.evidence.accepted_cycles, 1u);
        EXPECT_EQ(plan.evidence.promotions, 2u);
        EXPECT_EQ(plan.evidence.demotions, 1u);
        EXPECT_EQ(plan.evidence.same_priority_moves, 0u);
        for (std::int32_t participant = 0; participant < 3; ++participant)
            EXPECT_EQ(ownerCount(plan, participant), 1u);
        expectCanonicalCommands(plan);
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         TunableCycleBoundPublishesOnlyCompleteCapacityPreservingCycles)
    {
        const auto policy_input = input(
            /*priorities=*/{0, 0, 17, 17},
            /*owners=*/{2, 2, 3, 3, 0, 0, 1, 1},
            /*counts=*/{800, 700, 600, 500, 40, 30, 20, 10},
            /*maximum_cycles=*/1u);

        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        ASSERT_TRUE(plan.hasMovement());
        EXPECT_EQ(plan.evidence.accepted_cycles, 1u);
        ASSERT_EQ(plan.commands.size(), 2u);
        for (std::int32_t participant = 0; participant < 4; ++participant)
            EXPECT_EQ(ownerCount(plan, participant), 2u);
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         AlreadyOptimalLayoutProducesStaticEquivalentZeroMovement)
    {
        const auto policy_input = input(
            /*priorities=*/{0, 0, 17, 17},
            /*owners=*/{0, 1, 1, 0, 2, 3, 3, 2},
            /*counts=*/{800, 700, 600, 500, 40, 30, 20, 10});

        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        EXPECT_FALSE(plan.hasMovement());
        EXPECT_TRUE(plan.commands.empty());
        EXPECT_EQ(plan.evidence.promotions, 0u);
        EXPECT_EQ(plan.evidence.demotions, 0u);
        EXPECT_EQ(plan.evidence.same_priority_moves, 0u);
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         SamePriorityMovementRequiresConfiguredSkewAndImprovement)
    {
        auto policy_input = input(
            /*priorities=*/{5, 5},
            /*owners=*/{0, 0, 1, 1},
            /*counts=*/{110, 100, 90, 80});
        policy_input.dynamic_minimum_improvement_per_mille = 0u;
        policy_input.dynamic_imbalance_threshold_per_mille = 1300u;

        const auto below_skew_floor =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        EXPECT_FALSE(below_skew_floor.hasMovement());
        EXPECT_GT(below_skew_floor.evidence.rejected_cycles, 0u);

        policy_input.dynamic_imbalance_threshold_per_mille = 1200u;
        policy_input.dynamic_minimum_improvement_per_mille = 100u;
        const auto below_improvement_floor =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        EXPECT_FALSE(below_improvement_floor.hasMovement());
        EXPECT_GT(
            below_improvement_floor.evidence
                .improvement_floor_rejected_cycles,
            0u);
        EXPECT_EQ(
            below_improvement_floor.evidence
                .phase_tradeoff_candidates,
            0u);
        EXPECT_EQ(
            below_improvement_floor.evidence.payoff_rejected_cycles,
            0u);

        policy_input.dynamic_minimum_improvement_per_mille = 90u;
        const auto economical =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        EXPECT_TRUE(economical.hasMovement());
        EXPECT_GT(economical.evidence.same_priority_moves, 0u);
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         CommandBudgetNeverPublishesAPartialCapacityCycle)
    {
        auto policy_input = input(
            /*priorities=*/{0, 0, 17, 17},
            /*owners=*/{2, 2, 3, 3, 0, 0, 1, 1},
            /*counts=*/{800, 700, 600, 500, 40, 30, 20, 10});
        policy_input.dynamic_maximum_commands_per_wave = 1u;

        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        EXPECT_FALSE(plan.hasMovement());
        EXPECT_TRUE(plan.commands.empty());
        EXPECT_EQ(plan.evidence.accepted_cycles, 0u);
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         MeasuredTransferAndInterferenceCostCanRejectAProxyImprovement)
    {
        auto policy_input = input(
            /*priorities=*/{0, 17},
            /*owners=*/{1, 0},
            /*counts=*/{1000, 10});
        ASSERT_TRUE(policy_input.economy.has_value());
        for (auto &cost : policy_input.economy->migration_costs)
        {
            cost.transfer_and_repack_ns = 1'000'000'000'000u;
            cost.inference_interference_ns = 1'000'000'000'000u;
        }

        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        EXPECT_FALSE(plan.hasMovement());
        EXPECT_EQ(plan.evidence.accepted_cycles, 0u);
        EXPECT_GT(plan.evidence.payoff_rejected_cycles, 0u);
        EXPECT_EQ(plan.evidence.residency_rejected_cycles, 0u);
        EXPECT_EQ(plan.evidence.projected_net_benefit_ns, 0u);
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         ObservedAggregateWorkloadMayTradePhaseCostWhenNetPayoffIsPositive)
    {
        for (const auto gain_phase : {
                 kMoEOverlayDeviceControllerEconomyDecodePhase,
                 kMoEOverlayDeviceControllerEconomyGroupedVerifierPhase})
        {
        SCOPED_TRACE(gain_phase);
        auto policy_input = input(
            /*priorities=*/{0, 17},
            /*owners=*/{1, 0},
            /*counts=*/{1000, 10});
        ASSERT_TRUE(policy_input.economy.has_value());
        auto &demand = policy_input.economy->phase_expert_demand;
        const auto phase_offset = [&](std::uint32_t phase)
        {
            return static_cast<std::size_t>(phase) *
                   policy_input.num_layers * policy_input.num_experts;
        };

        /*
         * The desired swap produces a large decode win: expert zero leaves the
         * slow tier. Prefill deliberately routes more work to expert one, so
         * the same swap makes prefill slower. A finite shared layout cannot
         * optimize mutually conflicting phase distributions independently;
         * the exact observed phase mix and measured service prices therefore
         * admit the aggregate win after all migration costs.
         */
        demand[phase_offset(
                   gain_phase) +
               0u] = 1000u;
        demand[phase_offset(
                   gain_phase) +
               1u] = 10u;
        demand[phase_offset(
                   kMoEOverlayDeviceControllerEconomyPrefillPhase) +
               0u] = 10u;
        demand[phase_offset(
                   kMoEOverlayDeviceControllerEconomyPrefillPhase) +
               1u] = 20u;

        const auto phase_tradeoff =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        EXPECT_TRUE(phase_tradeoff.hasMovement());
        EXPECT_GT(phase_tradeoff.evidence.accepted_cycles, 0u);
        EXPECT_GT(
            phase_tradeoff.evidence.phase_tradeoff_candidates, 0u);
        EXPECT_EQ(phase_tradeoff.evidence.payoff_rejected_cycles, 0u);

        /* Both phases favor the same move, which must remain economical. */
        demand[phase_offset(
                   kMoEOverlayDeviceControllerEconomyPrefillPhase) +
               0u] = 100u;
        demand[phase_offset(
                   kMoEOverlayDeviceControllerEconomyPrefillPhase) +
               1u] = 1u;
        const auto accepted =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        EXPECT_TRUE(accepted.hasMovement());
        EXPECT_GT(accepted.evidence.accepted_cycles, 0u);
        EXPECT_EQ(accepted.evidence.phase_tradeoff_candidates, 0u);
        EXPECT_EQ(accepted.evidence.payoff_rejected_cycles, 0u);
        }
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         CommittedMovementHysteresisRejectsThenAgesIntoEligibility)
    {
        auto policy_input = input(
            /*priorities=*/{0, 17},
            /*owners=*/{1, 0},
            /*counts=*/{1000, 10});
        ASSERT_TRUE(policy_input.economy.has_value());
        policy_input.economy->minimum_residency_generations = 2u;
        std::fill(
            policy_input.economy->last_moved_generation.begin(),
            policy_input.economy->last_moved_generation.end(),
            1u);
        policy_input.economy->transaction_generation = 1u;

        const auto immediate =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        EXPECT_FALSE(immediate.hasMovement());
        EXPECT_GT(immediate.evidence.residency_rejected_cycles, 0u);

        policy_input.economy->transaction_generation = 3u;
        const auto aged =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input);
        ASSERT_TRUE(aged.hasMovement());
        EXPECT_TRUE(aged.evidence.improves());
        EXPECT_EQ(aged.evidence.residency_rejected_cycles, 0u);
        EXPECT_GT(aged.evidence.projected_service_gain_ns, 0u);
        EXPECT_GT(aged.evidence.projected_net_benefit_ns, 0u);
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         BoundedWavesAdvanceADeviceOwnedCursorAcrossEveryLayer)
    {
        auto policy_input = input(
            /*priorities=*/{0, 0, 17, 17},
            /*owners=*/{2, 2, 3, 3, 0, 0, 1, 1},
            /*counts=*/{800, 700, 600, 500, 40, 30, 20, 10},
            /*maximum_cycles=*/1u);
        constexpr std::uint32_t kLayers = 4u;
        const auto one_layer_state = policy_input.collected_state;
        const std::size_t experts = policy_input.num_experts;
        policy_input.num_layers = kLayers;
        policy_input.payload_bytes_per_layer.assign(kLayers, 4096u);
        policy_input.collected_state.assign(
            policy_input.targets.size() * kLayers * experts, 0u);
        for (std::size_t participant = 0u;
             participant < policy_input.targets.size();
             ++participant)
        {
            for (std::uint32_t layer = 0u; layer < kLayers; ++layer)
            {
                for (std::size_t expert = 0u; expert < experts; ++expert)
                {
                    policy_input.collected_state[
                        (participant * kLayers + layer) * experts + expert] =
                        one_layer_state[participant * experts + expert];
                }
            }
        }
        attachMeasuredEconomy(&policy_input);

        for (std::uint32_t expected_layer : {2u, 3u, 0u, 1u})
        {
            policy_input.layer_start_cursor = expected_layer;
            const auto plan =
                MoEOverlayDevicePlacementPolicyReference::planDynamic(
                    policy_input);
            ASSERT_TRUE(plan.hasMovement());
            ASSERT_FALSE(plan.commands.empty());
            EXPECT_TRUE(std::all_of(
                plan.commands.begin(),
                plan.commands.end(),
                [expected_layer](const auto &command)
                {
                    return command.layer == expected_layer;
                }));
            EXPECT_EQ(plan.evidence.layer_scan_start, expected_layer);
            EXPECT_EQ(
                plan.evidence.layer_scan_next,
                (expected_layer + 1u) % kLayers);
        }
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         DuplicateOrMissingDurableOwnerIsRejected)
    {
        auto policy_input = input(
            /*priorities=*/{0, 1},
            /*owners=*/{0, 1},
            /*counts=*/{100, 10});
        policy_input.collected_state[2u] =
            moe_rebalance_policy::packCollectedState(
                0u, 0u, true, false, true);

        EXPECT_THROW(
            (void)MoEOverlayDevicePlacementPolicyReference::planDynamic(
                policy_input),
            std::invalid_argument);
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         PhaseHistoryCombinesAllProductionSourcesWithoutOverwriteOrWrap)
    {
        constexpr std::uint32_t kLayers = 2u;
        constexpr std::uint32_t kExperts = 3u;
        constexpr std::uint64_t kPlaneWords = kLayers * kExperts;
        std::vector<std::uint64_t> history(
            kMoEOverlayDeviceControllerDemandPhaseCount * kPlaneWords, 0u);

        const auto update = [&](std::uint32_t selected,
                                std::uint32_t layer,
                                std::uint32_t expert,
                                std::uint64_t delta)
        {
            EXPECT_LT(
                selected, kMoEOverlayDeviceControllerDemandPhaseCount);
            const auto selected_offset =
                moeOverlayDeviceDemandHistoryOffset(
                    selected, layer, expert, kLayers, kExperts);
            std::uint64_t other_count = 0u;
            for (std::uint32_t other = 0u;
                 other < kMoEOverlayDeviceControllerDemandPhaseCount; ++other)
            {
                if (other != selected)
                    other_count += history[moeOverlayDeviceDemandHistoryOffset(
                        other, layer, expert, kLayers, kExperts)];
            }
            const auto result = moeOverlayAccumulateDeviceDemandHistory(
                history[selected_offset], other_count, delta);
            history[selected_offset] = result.updated_phase_count;
            return result;
        };

        const auto prefill = update(
            kMoEOverlayDeviceControllerEconomyPrefillPhase, 1u, 2u, 700u);
        EXPECT_EQ(prefill.updated_phase_count, 700u);
        EXPECT_EQ(prefill.combined_count, 700u);
        EXPECT_EQ(history[kPlaneWords + 5u], 700u);
        EXPECT_EQ(history[5u], 0u);

        const auto decode = update(
            kMoEOverlayDeviceControllerEconomyDecodePhase, 1u, 2u, 11u);
        EXPECT_EQ(decode.updated_phase_count, 11u);
        EXPECT_EQ(decode.combined_count, 711u);
        EXPECT_EQ(history[kPlaneWords + 5u], 700u)
            << "decode must retain the accumulated prefill plane";
        EXPECT_EQ(history[5u], 11u);

        const auto next_prefill = update(
            kMoEOverlayDeviceControllerEconomyPrefillPhase, 1u, 2u, 13u);
        EXPECT_EQ(next_prefill.updated_phase_count, 713u);
        EXPECT_EQ(next_prefill.combined_count, 724u);
        EXPECT_EQ(history[5u], 11u)
            << "prefill must retain the accumulated decode plane";

        const auto verifier = update(
            kMoEOverlayDeviceControllerEconomyGroupedVerifierPhase, 1u, 2u, 17u);
        EXPECT_EQ(verifier.updated_phase_count, 17u);
        EXPECT_EQ(verifier.combined_count, 741u);
        EXPECT_EQ(history[2u * kPlaneWords + 5u], 17u);
        EXPECT_EQ(history[kPlaneWords + 5u], 713u);
        EXPECT_EQ(history[5u], 11u);

        constexpr std::uint64_t kMaximum = ~std::uint64_t{0};
        const auto saturated = moeOverlayAccumulateDeviceDemandHistory(
            kMaximum - 2u, 9u, 3u);
        EXPECT_EQ(saturated.updated_phase_count, kMaximum);
        EXPECT_EQ(saturated.combined_count, kMaximum);
    }
    TEST(Test__MoEOverlayDevicePlacementPolicy,
         Track100AsyncWallPricingUnlocksProfitableHiddenTransferSwaps)
    {
        // Two same-tier participants with severe skew: swap reduces makespan by
        // 50 activations/window -> 50 * 10 ns = 500 ns/window.
        // With 256-token horizon, 1 routed expert/token, 100 observed activations:
        // legacy blocking gain = floor(500 * 256 / 100) = 1280 ns,
        // transfer_and_repack_ns = 10'000 ns (background DMA), interference = 100 ns.
        // Legacy blocking rejects (1280 <= 10'100); Track 100 async pricing with
        // token_period_ns = 1'000'000 ns has lag = ceil(10'000 / 1'000'000) = 1 token,
        // effective_horizon = 255, gain = floor(500 * 255 / 100) = 1275 ns,
        // exposed cost = 100 ns -> net = 1175 ns > 0 -> ACCEPTED!
        auto legacy_input = input(
            /*priorities=*/{0, 0},
            /*owners=*/{0, 0, 1, 1},
            /*counts=*/{50, 50, 0, 0},
            /*maximum_cycles=*/2u);
        legacy_input.economy->payoff_horizon_tokens = 256u;
        legacy_input.economy->routed_experts_per_token = 1u;
        for (auto &cost : legacy_input.economy->migration_costs)
        {
            if (cost.transfer_and_repack_ns != 0u)
            {
                cost.transfer_and_repack_ns = 10'000u;
                cost.inference_interference_ns = 100u;
            }
        }
        const auto legacy_plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(legacy_input);
        EXPECT_EQ(legacy_plan.evidence.accepted_cycles, 0u);
        EXPECT_EQ(legacy_plan.evidence.economy_flags, 0u);

        auto async_input = legacy_input;
        async_input.economy->token_period_ns = 1'000'000u;
        const auto async_plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(async_input);
        EXPECT_EQ(async_plan.evidence.accepted_cycles, 1u);
        EXPECT_EQ(
            async_plan.evidence.economy_flags,
            moe_rebalance_policy::kEconomyFlagAsyncWallPricing);
        EXPECT_EQ(async_plan.evidence.projected_service_gain_ns, 1'275u);
        EXPECT_EQ(async_plan.evidence.projected_inference_interference_ns, 100u);
        EXPECT_EQ(async_plan.evidence.projected_net_benefit_ns, 1'175u);
        EXPECT_TRUE(async_plan.evidence.improves());
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         Track97SameTierSkewMaskedByOtherTierAndTiedStragglersIsPriced)
    {
        // Participant 0 is tier 0 (fast GPU, high load masking tier 1 on global max).
        // Participants 1, 2, 3, 4 are tier 1 (4xMI50): p1 and p2 are tied stragglers
        // at 40 activations each; p3 and p4 sit at 0. Even though tier 0 has
        // service 1000 * 100 = 100'000 > tier 1 max (40 * 100 = 4000), Track 97
        // prices the tier-1 same-tier swap via tied-peak multiplicity drop and
        // accepts same-tier skew relief.
        auto policy_input = input(
            /*priorities=*/{0, 1, 1, 1, 1},
            /*owners=*/{0, 0, 1, 1, 2, 2, 3, 3, 4, 4},
            /*counts=*/{500, 500, 20, 20, 20, 20, 0, 0, 0, 0},
            /*maximum_cycles=*/2u);
        // Make tier 0 service dominate global max while tier 1 is 100 ns/act.
        for (std::uint32_t p = 0u; p < 5u; ++p)
        {
            for (std::uint32_t ph = 0u;
                 ph < kMoEOverlayDeviceControllerEconomyServicePhaseCount;
                 ++ph)
            {
                policy_input.economy->service_costs[
                    p * kMoEOverlayDeviceControllerEconomyServicePhaseCount + ph] =
                    (p == 0u) ? 1000u : 100u;
            }
        }
        policy_input.economy->payoff_horizon_tokens = 256u;
        policy_input.economy->token_period_ns = 1'000'000u;
        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(policy_input);
        EXPECT_GE(plan.evidence.accepted_cycles, 1u);
        EXPECT_GT(plan.evidence.same_priority_moves, 0u);
        EXPECT_TRUE(plan.evidence.improves());
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         Track103MultiLayerKnapsackPrioritizesHighValueLaterLayers)
    {
        // 6 layers, wave cap = 3 cycles, per-layer cap = 2 cycles.
        // Layers 0..3 have tiny skew (counts 10 vs 0); Layer 4 has huge skew
        // (counts 1000 vs 0, 2 cycles available); Layer 5 has medium skew (500 vs 0).
        // Sequential scan would exhaust all 3 slots in Layers 0..1; Track 103 MCKP
        // must allocate 2 cycles to Layer 4 and 1 cycle to Layer 5!
        constexpr std::uint32_t kLayers = 6u;
        constexpr std::uint32_t kExperts = 4u;
        MoEOverlayDevicePlacementPolicyInput policy_input;
        policy_input.num_layers = kLayers;
        policy_input.num_experts = kExperts;
        policy_input.base_epoch = 1u;
        policy_input.layer_start_cursor = 0u;
        policy_input.minimum_window_activations = 1u;
        policy_input.maximum_cycles_per_wave = 3u;
        policy_input.dynamic_maximum_cycles_per_layer = 2u;
        policy_input.command_capacity = 64u;
        policy_input.payload_bytes_per_layer.assign(kLayers, 4096u);
        policy_input.targets = {
            {.vertex_index = 0u, .tier_priority = 0, .tier_index = 0, .target = MoEOverlayRouteTarget::whole(0)},
            {.vertex_index = 1u, .tier_priority = 0, .tier_index = 0, .target = MoEOverlayRouteTarget::whole(1)},
        };
        policy_input.collected_state.assign(2u * kLayers * kExperts, 0u);
        policy_input.selected_demand.assign(kLayers * kExperts, 0u);
        const std::array<std::uint64_t, kLayers> hot_by_layer = {
            60u, 60u, 60u, 60u, 100u, 80u};
        const std::array<std::uint64_t, kLayers> cold_by_layer = {
            40u, 40u, 40u, 40u, 0u, 20u};
        for (std::uint32_t l = 0u; l < kLayers; ++l)
        {
            const std::array<std::uint64_t, kExperts> cnts = {
                hot_by_layer[l], hot_by_layer[l], cold_by_layer[l], cold_by_layer[l]};
            const std::array<std::uint32_t, kExperts> own = {0u, 0u, 1u, 1u};
            for (std::uint32_t e = 0u; e < kExperts; ++e)
            {
                policy_input.selected_demand[l * kExperts + e] = cnts[e];
                policy_input.collected_state[(own[e] * kLayers + l) * kExperts + e] =
                    moe_rebalance_policy::packCollectedState(
                        cnts[e], 0u, true, false, true);
            }
        }
        attachMeasuredEconomy(&policy_input);
        policy_input.economy->token_period_ns = 1'000'000u;
        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(policy_input);
        EXPECT_GT(plan.evidence.accepted_cycles, 0u);
        bool touched_layer4 = false;
        bool touched_layer5 = false;
        for (const auto &cmd : plan.commands)
        {
            if (cmd.layer == 4u)
                touched_layer4 = true;
            if (cmd.layer == 5u)
                touched_layer5 = true;
        }
        EXPECT_TRUE(touched_layer4) << "MCKP must pick highest-value Layer 4";
        EXPECT_TRUE(touched_layer5) << "MCKP must pick second-highest Layer 5";
    }

    TEST(Test__MoEOverlayDevicePlacementPolicy,
         Track100UnmeasuredAsyncContentionFloorRejectsLowRoiNoiseAndAcceptsHotCycles)
    {
        // When calibration runs without synthetic inference (interference == 0),
        // unmeasured PCIe/HBM2 contention is priced at transfer/12 (~8.3%) + publish_fence_ns.
        // Transfer = 48'000'000 ns -> floor = 4'000'000 ns; fence = 3'500'000 ns -> exposed = 7'500'000 ns.
        const auto low_roi =
            moe_rebalance_policy::evaluateAsyncPayoffWithContentionFloor(
            /*window_service_gain_ns=*/1'000'000u,
            /*payoff_horizon_tokens=*/256u,
            /*routed_experts_per_token=*/1u,
            /*observed_activations=*/64u,
            /*transfer_and_repack_ns=*/48'000'000u,
            /*inference_interference_ns=*/0u,
            /*token_period_ns=*/10'000'000u,
            /*extra_async_delay_ns=*/0u,
            /*publish_fence_ns=*/moe_rebalance_policy::kDefaultCertifiedPublishFenceNs);
        EXPECT_EQ(low_roi.exposed_cost_ns, 7'500'000u);
        EXPECT_EQ(low_roi.projected_net_benefit_ns, 0u);

        const auto hot_roi =
            moe_rebalance_policy::evaluateAsyncPayoffWithContentionFloor(
            /*window_service_gain_ns=*/3'000'000u,
            /*payoff_horizon_tokens=*/256u,
            /*routed_experts_per_token=*/1u,
            /*observed_activations=*/64u,
            /*transfer_and_repack_ns=*/48'000'000u,
            /*inference_interference_ns=*/0u,
            /*token_period_ns=*/10'000'000u,
            /*extra_async_delay_ns=*/0u,
            /*publish_fence_ns=*/moe_rebalance_policy::kDefaultCertifiedPublishFenceNs);
        EXPECT_EQ(hot_roi.exposed_cost_ns, 7'500'000u);
        EXPECT_GT(hot_roi.projected_service_gain_ns, hot_roi.exposed_cost_ns);
        EXPECT_EQ(
            hot_roi.projected_net_benefit_ns,
            hot_roi.projected_service_gain_ns - hot_roi.exposed_cost_ns);
    }
    /** @brief Recorded global demand remains once-only when every selected expert is external to the root. */
    /** @brief A source-proven singleton cohort obeys complete-fragment receipts rather than whole-cache rules. */
    /** @brief The original heuristic emits original cohort tags and consumes distinct complete-target prices. */
} // namespace llaminar2::test

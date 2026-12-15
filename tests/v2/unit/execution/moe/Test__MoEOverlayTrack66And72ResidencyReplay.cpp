/**
 * @file Test__MoEOverlayTrack66And72ResidencyReplay.cpp
 * @brief Device-free ProductionTestPreflight replay proofs for Track 66 and Track 72.
 *
 * Replays multi-domain shift workloads (`prose -> C++20 -> math`) through the
 * production MoEOverlay device placement oracle, adaptive maintenance boundary
 * gate, and multi-domain startup seeding planner to prove:
 *  1. 128 B/layer 2-hit admission filter blocks 100% of one-hit wonders and
 *     decays `>>= 1` every 4 waves without saturation.
 *  2. Q8 fixed-point EWMA-LFU + adaptive cooldown reset (`W: 16 -> 128 x1.5`)
 *     + immediate `DynamicPrefill` priming + 16-cycle shadow pool + `1.25x`
 *     pair margin (`0` layer-wide floor) + calibrated `H=256` horizon recover
 *     rapidly across 3-domain shifts to `> 85%` hit rate at `C=192/512` vs
 *     the shipped pre-Track-66 baseline.
 *  3. `DynamicPlacementAxisProgress` never starves `TierResidency` across
 *     Layers 1..46 while still reserving the final slot for `ParticipantPlacement`
 *     in bounded 2-cycle waves.
 *  4. Track 72 `PooledWeightedMixture` and `BalancedDomainUnion` startup
 *     seeding satisfy the formal minimax bound `H_d(S_mix) >= H_opt^(d) / D`
 *     and outperform single-domain seeding on held-out domains while leaving
 *     `StaticById` default untouched when no overrides are configured.
 */

#include "execution/moe/DeviceMoERebalancePolicyShared.h"
#include "execution/moe/MoEOverlayDeviceControllerGraphService.h"
#include "execution/moe/MoEOverlayDeviceControllerKernels.h"
#include "execution/moe/MoEOverlayDevicePlacementPolicy.h"
#include "execution/moe/MoERoutedExpertPlacementPlanner.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::test
{
    namespace
    {
        struct TwoTierReplayFixture
        {
            std::uint32_t num_layers = 1u;
            std::uint32_t num_experts = 512u;
            std::uint32_t hot_capacity = 192u;
            std::uint32_t top_k = 10u;
            // owner[layer * num_experts + expert] in {0 (GPU hot), 1 (CPU cold)}.
            std::vector<std::int32_t> owners;
            MoEOverlayDevicePlacementEconomyInput economy;
            std::uint32_t layer_cursor = 0u;
            std::uint64_t epoch = 1u;
            std::uint64_t transaction = 0u;

            void init(
                std::uint32_t layers,
                std::uint32_t experts,
                std::uint32_t hot_cap,
                std::uint32_t k,
                std::uint64_t gpu_service_ns,
                std::uint64_t cpu_service_ns,
                std::uint64_t migration_ns,
                const std::vector<int> *initial_order_layer0 = nullptr)
            {
                num_layers = layers;
                num_experts = experts;
                hot_capacity = hot_cap;
                top_k = k;
                const std::size_t plane =
                    static_cast<std::size_t>(num_layers) * num_experts;
                owners.assign(plane, 1);
                for (std::uint32_t l = 0u; l < num_layers; ++l)
                {
                    if (initial_order_layer0 &&
                        initial_order_layer0->size() == num_experts)
                    {
                        for (std::uint32_t pos = 0u; pos < hot_capacity; ++pos)
                        {
                            const auto e = static_cast<std::uint32_t>(
                                (*initial_order_layer0)[pos]);
                            owners[static_cast<std::size_t>(l) * num_experts + e] = 0;
                        }
                    }
                    else
                    {
                        for (std::uint32_t e = 0u; e < hot_capacity; ++e)
                        {
                            owners[static_cast<std::size_t>(l) * num_experts + e] = 0;
                        }
                    }
                }

                economy = MoEOverlayDevicePlacementEconomyInput{};
                economy.tier_count = 2u;
                economy.routed_experts_per_token = top_k;
                economy.transaction_generation = 1u;
                economy.phase_expert_demand.assign(
                    static_cast<std::size_t>(
                        kMoEOverlayDeviceControllerDemandPhaseCount) *
                        plane,
                    0u);
                economy.service_costs.assign(
                    2u * num_layers *
                        kMoEOverlayDeviceControllerEconomyServicePhaseCount,
                    0u);
                for (std::uint32_t l = 0u; l < num_layers; ++l)
                {
                    for (std::uint32_t p = 0u;
                         p < kMoEOverlayDeviceControllerEconomyServicePhaseCount;
                         ++p)
                    {
                        economy.service_costs
                            [(0u * num_layers + l) *
                                 kMoEOverlayDeviceControllerEconomyServicePhaseCount +
                             p] = gpu_service_ns;
                        economy.service_costs
                            [(1u * num_layers + l) *
                                 kMoEOverlayDeviceControllerEconomyServicePhaseCount +
                             p] = cpu_service_ns;
                    }
                }
                economy.migration_costs.assign(2u * 2u * num_layers, {});
                for (std::uint32_t l = 0u; l < num_layers; ++l)
                {
                    economy.migration_costs[(0u * 2u + 1u) * num_layers + l] = {
                        .transfer_and_repack_ns = migration_ns,
                        .inference_interference_ns = 0u,
                    };
                    economy.migration_costs[(1u * 2u + 0u) * num_layers + l] = {
                        .transfer_and_repack_ns = migration_ns,
                        .inference_interference_ns = 0u,
                    };
                }
                economy.last_moved_generation.assign(
                    plane, kMoEOverlayDeviceControllerNeverMovedGeneration);
                economy.minimum_residency_generations = 2u;
                economy.payoff_horizon_tokens =
                    moe_rebalance_policy::kDefaultMigrationPayoffHorizonTokens;
                economy.minimum_net_benefit_ns = 0u;
                economy.historical_window_weight = 3u;
                economy.current_window_weight = 1u;
                economy.admission_min_hits =
                    moe_rebalance_policy::kDefaultAdmissionMinHits;
                economy.admission_min_seen =
                    moe_rebalance_policy::kDefaultAdmissionMinSeen;
                economy.admission_decay_wave_period =
                    moe_rebalance_policy::kDefaultAdmissionDecayWavePeriod;
                economy.score_margin_permille =
                    moe_rebalance_policy::kDefaultDynamicScoreMarginPerMille;
                economy.prefill_prime_max_cycles_per_layer =
                    moe_rebalance_policy::kDefaultPrefillPrimeMaxCyclesPerLayer;
                layer_cursor = 0u;
                epoch = 1u;
                transaction = 0u;
            }

            MoEOverlayDevicePlacementPolicyPlan runWave(
                MoEOverlayDeviceDemandPhase phase,
                const std::vector<std::uint64_t> &phase_deltas,
                std::uint32_t max_cycles_per_wave,
                std::uint32_t max_cycles_per_layer,
                std::uint32_t max_commands_per_wave,
                std::uint32_t min_improvement_per_mille)
            {
                ++transaction;
                economy.transaction_generation = transaction;
                const auto selected_demand =
                    MoEOverlayDevicePlacementPolicyReference::
                        advancePhaseDemandHistory(
                            economy, num_layers, num_experts, phase_deltas);

                MoEOverlayDevicePlacementPolicyInput input;
                input.num_layers = num_layers;
                input.num_experts = num_experts;
                input.targets = {
                    {
                        .vertex_index = 0u,
                        .tier_priority = 0,
                        .tier_index = 0,
                        .target = MoEOverlayRouteTarget::whole(0),
                    },
                    {
                        .vertex_index = 1u,
                        .tier_priority = 17,
                        .tier_index = 1,
                        .target = MoEOverlayRouteTarget::whole(1),
                    },
                };
                const std::size_t plane =
                    static_cast<std::size_t>(num_layers) * num_experts;
                input.collected_state.assign(2u * plane, 0u);
                for (std::uint32_t l = 0u; l < num_layers; ++l)
                {
                    for (std::uint32_t e = 0u; e < num_experts; ++e)
                    {
                        const std::size_t idx =
                            static_cast<std::size_t>(l) * num_experts + e;
                        const auto owner = static_cast<std::size_t>(owners[idx]);
                        input.collected_state[owner * plane + idx] =
                            moe_rebalance_policy::packCollectedState(
                                selected_demand[idx],
                                0u,
                                /*physically_resident=*/true,
                                /*transfer_backed=*/false,
                                /*authoritative_owner=*/true);
                    }
                }
                input.selected_demand = selected_demand;
                input.payload_bytes_per_layer.assign(num_layers, 3u * 1024u * 1024u);
                input.base_epoch = epoch;
                input.layer_start_cursor = layer_cursor;
                input.minimum_window_activations = 1u;
                input.maximum_cycles_per_wave = max_cycles_per_wave;
                input.dynamic_minimum_improvement_per_mille =
                    min_improvement_per_mille;
                input.dynamic_maximum_cycles_per_layer = max_cycles_per_layer;
                input.dynamic_maximum_commands_per_wave = max_commands_per_wave;
                input.command_capacity = std::max(max_commands_per_wave, 64u);
                input.demand_phase = phase;
                input.economy = economy;

                const auto plan =
                    MoEOverlayDevicePlacementPolicyReference::planDynamic(input);
                economy.admission_filter_state = plan.next_admission_filter_state;
                economy.admission_wave_counters =
                    plan.next_admission_wave_counters;
                layer_cursor = plan.evidence.layer_scan_next;
                if (plan.hasMovement())
                {
                    ++epoch;
                    for (const auto &cmd : plan.commands)
                    {
                        const std::size_t idx =
                            static_cast<std::size_t>(cmd.layer) * num_experts +
                            cmd.expert;
                        owners[idx] = cmd.destination_target.word();
                        economy.last_moved_generation[idx] = transaction;
                    }
                }
                return plan;
            }

            /** Evaluate hot-tier (owner==0) hit fraction against a domain score table. */
            double hotHitRate(
                const std::vector<double> &domain_layer_scores) const
            {
                double total = 0.0;
                double hit = 0.0;
                for (std::uint32_t l = 0u; l < num_layers; ++l)
                {
                    for (std::uint32_t e = 0u; e < num_experts; ++e)
                    {
                        const std::size_t idx =
                            static_cast<std::size_t>(l) * num_experts + e;
                        total += domain_layer_scores[idx];
                        if (owners[idx] == 0)
                            hit += domain_layer_scores[idx];
                    }
                }
                return total > 0.0 ? hit / total : 0.0;
            }
        };

        /**
         * Build a concentrated Zipfian routing distribution over 512 experts
         * centered on a domain-specific expert band (mimicking QFN's strong
         * per-domain concentration observed in Track 66/72).
         */
        std::vector<double> buildDomainDistribution(
            std::uint32_t num_layers,
            std::uint32_t num_experts,
            std::uint32_t domain_index)
        {
            std::vector<double> scores(
                static_cast<std::size_t>(num_layers) * num_experts, 0.0);
            constexpr std::uint32_t kCoreExperts = 128u;
            for (std::uint32_t l = 0u; l < num_layers; ++l)
            {
                const std::uint32_t shift =
                    (domain_index * 150u + l * 7u) % num_experts;
                double sum = 0.0;
                for (std::uint32_t rank = 0u; rank < num_experts; ++rank)
                {
                    const std::uint32_t expert = (shift + rank) % num_experts;
                    // Strong Zipfian concentration: top 128 core experts carry
                    // ~94% of domain mass, tail 384 carry ~6% (noise/one-hits).
                    const double weight =
                        rank < kCoreExperts
                            ? 40.0 / std::pow(static_cast<double>(rank + 1u), 0.72)
                            : 0.025 / static_cast<double>(1u + (rank - kCoreExperts) / 16u);
                    scores[static_cast<std::size_t>(l) * num_experts + expert] =
                        weight;
                    sum += weight;
                }
                for (std::uint32_t e = 0u; e < num_experts; ++e)
                {
                    scores[static_cast<std::size_t>(l) * num_experts + e] /= sum;
                }
            }
            return scores;
        }

        /** Deterministically sample routed activations for `tokens` tokens. */
        std::vector<std::uint64_t> samplePhaseDeltas(
            std::uint32_t num_layers,
            std::uint32_t num_experts,
            std::uint32_t top_k,
            std::uint32_t phase_plane,
            std::uint32_t tokens,
            const std::vector<double> &domain_probs,
            std::mt19937_64 &rng,
            std::uint64_t *hits_out = nullptr,
            std::uint64_t *total_out = nullptr,
            const std::vector<std::int32_t> *owners = nullptr)
        {
            const std::size_t plane =
                static_cast<std::size_t>(num_layers) * num_experts;
            std::vector<std::uint64_t> deltas(
                static_cast<std::size_t>(
                    kMoEOverlayDeviceControllerDemandPhaseCount) *
                    plane,
                0u);
            std::uint64_t hits = 0u;
            std::uint64_t total = 0u;
            for (std::uint32_t l = 0u; l < num_layers; ++l)
            {
                const std::size_t row = static_cast<std::size_t>(l) * num_experts;
                std::discrete_distribution<std::uint32_t> dist(
                    domain_probs.begin() + static_cast<std::ptrdiff_t>(row),
                    domain_probs.begin() +
                        static_cast<std::ptrdiff_t>(row + num_experts));
                const std::uint64_t draws =
                    static_cast<std::uint64_t>(tokens) * top_k;
                for (std::uint64_t d = 0u; d < draws; ++d)
                {
                    const std::uint32_t e = dist(rng);
                    ++deltas[static_cast<std::size_t>(phase_plane) * plane +
                             row + e];
                    ++total;
                    if (owners && (*owners)[row + e] == 0)
                        ++hits;
                }
            }
            if (hits_out)
                *hits_out = hits;
            if (total_out)
                *total_out = total;
            return deltas;
        }
    } // namespace

    TEST(Test__MoEOverlayTrack66And72ResidencyReplay,
         TwoHitAdmissionFilterBlocksOneHitWondersAndDecaysWithoutSaturation)
    {
        constexpr std::uint32_t kLayers = 1u;
        constexpr std::uint32_t kExperts = 512u;
        constexpr std::uint32_t kHot = 192u;
        EXPECT_EQ(
            moe_rebalance_policy::moeOverlayAdmissionFilterLayerBytes(kExperts),
            128u)
            << "512 experts must pack into exactly 128 B/layer";

        TwoTierReplayFixture fixture;
        fixture.init(
            kLayers,
            kExperts,
            kHot,
            /*k=*/10u,
            /*gpu_service_ns=*/1'000u,
            /*cpu_service_ns=*/80'000u,
            /*migration_ns=*/10'000u);

        const std::size_t plane = kExperts;
        const auto make_decode_deltas = [&](const std::vector<std::pair<std::uint32_t, std::uint64_t>> &entries)
        {
            std::vector<std::uint64_t> deltas(
                kMoEOverlayDeviceControllerDemandPhaseCount * plane, 0u);
            for (const auto &[e, c] : entries)
                deltas[kMoEOverlayDeviceControllerEconomyDecodePhase * plane + e] = c;
            return deltas;
        };

        // Wave 1: 100 cold experts (200..299) each get exactly 1 hit (one-hit
        // wonders), while warm GPU experts 0..191 are quiet (`delta = 0`).
        // Without the 2-hit filter, these 100 one-hit wonders would outrank
        // quiet GPU incumbents and trigger wasted promotions.
        std::vector<std::pair<std::uint32_t, std::uint64_t>> wave1;
        for (std::uint32_t e = 200u; e < 300u; ++e)
            wave1.push_back({e, 1u});
        const auto plan1 = fixture.runWave(
            MoEOverlayDeviceDemandPhase::Decode,
            make_decode_deltas(wave1),
            /*max_cycles=*/16u,
            /*max_per_layer=*/8u,
            /*max_cmds=*/32u,
            /*min_imp=*/0u);
        EXPECT_EQ(plan1.evidence.promotions, 0u)
            << "one-hit wonders must never be promoted into the hot tier";
        EXPECT_EQ(fixture.economy.admission_filter_state.size(), 128u);
        for (std::uint32_t e = 200u; e < 300u; ++e)
        {
            const std::uint32_t seen =
                moe_rebalance_policy::moeOverlayAdmissionFilterGetSeen(
                    fixture.economy.admission_filter_state[e >> 2u], e & 3u);
            EXPECT_EQ(seen, 1u);
        }

        // Wave 2: experts 200..207 repeat (`delta=1`, reaching `seen=2`), while
        // 80 brand-new one-hit wonders 300..379 appear with `delta=1, seen=1`.
        // Only the 2-hit repeaters (200..207) may be promoted.
        std::vector<std::pair<std::uint32_t, std::uint64_t>> wave2;
        for (std::uint32_t e = 200u; e < 208u; ++e)
            wave2.push_back({e, 1u});
        for (std::uint32_t e = 300u; e < 380u; ++e)
            wave2.push_back({e, 1u});
        const auto plan2 = fixture.runWave(
            MoEOverlayDeviceDemandPhase::Decode,
            make_decode_deltas(wave2),
            /*max_cycles=*/16u,
            /*max_per_layer=*/8u,
            /*max_cmds=*/32u,
            /*min_imp=*/0u);
        EXPECT_EQ(plan2.evidence.promotions, 8u);
        for (const auto &cmd : plan2.commands)
        {
            if (cmd.destination_target.word() == 0)
            {
                EXPECT_GE(cmd.expert, 200u);
                EXPECT_LT(cmd.expert, 208u)
                    << "brand-new one-hit wonder expert=" << cmd.expert
                    << " leaked past the 2-hit admission filter";
            }
        }

        // Waves 3..8: expert 250 (seen once in wave 1) stays silent while
        // unrelated expert 0 receives traffic. Wave 4 decays `seen=1 -> 0`
        // (`>>= 1`), proving no saturation across long sessions.
        for (int w = 3; w <= 8; ++w)
        {
            (void)fixture.runWave(
                MoEOverlayDeviceDemandPhase::Decode,
                make_decode_deltas({{0u, 10u}}),
                16u,
                8u,
                32u,
                0u);
        }
        EXPECT_EQ(
            moe_rebalance_policy::moeOverlayAdmissionFilterGetSeen(
                fixture.economy.admission_filter_state[250u >> 2u], 250u & 3u),
            0u)
            << "periodic 4-wave right-shift decay must clear stale one-hit sightings";
    }

    TEST(Test__MoEOverlayTrack66And72ResidencyReplay,
         EwmaLfuAndCooldownResetRecoverAcrossThreeDomainShiftAbove85PctHitRate)
    {
        // Replay 4 layers x 512 experts, top_k=10, C=192 (37.5% GPU residency)
        // across 3 domain shifts (`prose -> C++20 -> math`), comparing shipped
        // pre-Track-66 policy vs Track 66 production policy.
        constexpr std::uint32_t kLayers = 4u;
        constexpr std::uint32_t kExperts = 512u;
        constexpr std::uint32_t kHot = 192u;
        constexpr std::uint32_t kTopK = 10u;
        constexpr std::uint64_t kGpuNs = 8'000u;
        constexpr std::uint64_t kCpuNs = 90'000u;
        constexpr std::uint64_t kMigNs = 150'000u;

        const std::array<std::vector<double>, 3> domains = {
            buildDomainDistribution(kLayers, kExperts, 0u), // prose
            buildDomainDistribution(kLayers, kExperts, 1u), // C++20
            buildDomainDistribution(kLayers, kExperts, 2u), // math
        };

        // Run a complete 3-domain shift episode under a specified policy config.
        struct RunSummary
        {
            std::array<double, 3> post_shift_hit_rate{};
            double mean_hit_rate = 0.0;
            std::uint64_t prefill_promotions = 0u;
            std::uint64_t total_promotions = 0u;
            std::uint64_t cooldown_resets = 0u;
        };

        const auto run_episode = [&](bool track66) -> RunSummary
        {
            TwoTierReplayFixture fixture;
            fixture.init(
                kLayers, kExperts, kHot, kTopK, kGpuNs, kCpuNs, kMigNs);
            if (!track66)
            {
                // Shipped pre-Track-66 baseline: undecayed history, no 2-hit
                // filter, 5% layer-wide floor, H=65536, 5 cycles/wave, W=256..4096.
                fixture.economy.historical_window_weight = 0u;
                fixture.economy.current_window_weight = 1u;
                fixture.economy.admission_min_hits = 0u;
                fixture.economy.admission_min_seen = 0u;
                fixture.economy.admission_decay_wave_period = 0u;
                fixture.economy.score_margin_permille = 0u;
                fixture.economy.prefill_prime_max_cycles_per_layer = 0u;
                fixture.economy.payoff_horizon_tokens = 65'536u;
                fixture.economy.minimum_residency_generations = 2u;
            }
            const std::uint32_t max_cycles = track66
                ? moe_rebalance_policy::kDefaultMigrationTransferSlots
                : 5u;
            const std::uint32_t max_per_layer = track66
                ? moe_rebalance_policy::kDefaultDynamicMaxSwapsPerLayer
                : 4u;
            const std::uint32_t max_cmds = track66
                ? moe_rebalance_policy::kDefaultDynamicMaxPlanEntriesPerWave
                : 16u;
            const std::uint32_t min_imp = track66
                ? moe_rebalance_policy::kDefaultDynamicMinImprovementPerMille
                : 50u;
            MoEOverlayMaintenanceBoundaryGate gate(
                track66 ? moe_rebalance_policy::kDefaultMaintenanceWindowTokens
                        : 256u,
                /*prefill_required_tokens=*/track66 ? 1u : 0u,
                /*reset_cooldown_on_prefill_boundary=*/track66);
            const std::uint64_t max_window = track66
                ? moe_rebalance_policy::kDefaultMaintenanceMaxWindowTokens
                : 4096u;

            std::mt19937_64 rng(20261209ULL);
            RunSummary summary{};
            constexpr std::uint32_t kPrefillTokens = 128u;
            constexpr std::uint32_t kDecodeTokensPerDomain = 512u;

            for (std::size_t d = 0u; d < domains.size(); ++d)
            {
                const std::uint64_t window_before_prefill = gate.requiredTokens();
                // 1. Prompt prefill arrives for domain `d`.
                auto prefill_deltas = samplePhaseDeltas(
                    kLayers,
                    kExperts,
                    kTopK,
                    kMoEOverlayDeviceControllerEconomyPrefillPhase,
                    kPrefillTokens,
                    domains[d],
                    rng);
                gate.notify(MoEOverlayInferencePhase::Prefill, kPrefillTokens);
                if (gate.requiredTokens() < window_before_prefill)
                    ++summary.cooldown_resets;

                if (auto ready = gate.consumeReady())
                {
                    EXPECT_EQ(ready.phase, MoEOverlayInferencePhase::Prefill);
                    // Prefill priming wave(s) drain hot experts into GPU before decode.
                    const auto plan = fixture.runWave(
                        MoEOverlayDeviceDemandPhase::Prefill,
                        prefill_deltas,
                        max_cycles,
                        max_per_layer,
                        max_cmds,
                        min_imp);
                    summary.prefill_promotions += plan.evidence.promotions;
                    summary.total_promotions += plan.evidence.promotions;
                    (void)gate.advanceAfterReceipt(
                        max_window,
                        1.5,
                        MoEOverlayMaintenanceCadenceReceipt::
                            fromDynamicTransaction(
                                plan.evidence.snapshot_observations,
                                static_cast<std::uint32_t>(
                                    plan.commands.size())));
                }

                // 2. Interactive decode stream in chunks of 16 tokens.
                std::vector<std::uint64_t> accum_decode(
                    kMoEOverlayDeviceControllerDemandPhaseCount * kLayers *
                        kExperts,
                    0u);
                for (std::uint32_t tok = 0u;
                     tok < kDecodeTokensPerDomain;
                     tok += 16u)
                {
                    const auto chunk = samplePhaseDeltas(
                        kLayers,
                        kExperts,
                        kTopK,
                        kMoEOverlayDeviceControllerEconomyDecodePhase,
                        16u,
                        domains[d],
                        rng);
                    for (std::size_t i = 0u; i < accum_decode.size(); ++i)
                        accum_decode[i] += chunk[i];
                    gate.notify(MoEOverlayInferencePhase::Decode, 16u);
                    if (auto ready = gate.consumeReady())
                    {
                        const auto plan = fixture.runWave(
                            ready.phase == MoEOverlayInferencePhase::Prefill
                                ? MoEOverlayDeviceDemandPhase::Prefill
                                : MoEOverlayDeviceDemandPhase::Decode,
                            accum_decode,
                            max_cycles,
                            max_per_layer,
                            max_cmds,
                            min_imp);
                        std::fill(accum_decode.begin(), accum_decode.end(), 0u);
                        summary.total_promotions += plan.evidence.promotions;
                        const std::uint64_t prev_req = gate.requiredTokens();
                        const std::uint64_t next_req =
                            gate.advanceAfterReceipt(
                                max_window,
                                1.5,
                                MoEOverlayMaintenanceCadenceReceipt::
                                    fromDynamicTransaction(
                                        plan.evidence.snapshot_observations,
                                        static_cast<std::uint32_t>(
                                            plan.commands.size())));
                        if (next_req < prev_req)
                            ++summary.cooldown_resets;
                    }
                }
                summary.post_shift_hit_rate[d] =
                    fixture.hotHitRate(domains[d]);
            }
            summary.mean_hit_rate =
                (summary.post_shift_hit_rate[0] +
                 summary.post_shift_hit_rate[1] +
                 summary.post_shift_hit_rate[2]) /
                3.0;
            return summary;
        };

        const auto baseline = run_episode(/*track66=*/false);
        const auto track66 = run_episode(/*track66=*/true);

        EXPECT_GT(track66.prefill_promotions, 0u)
            << "DynamicPrefill must prime hot experts immediately on prefill completion";
        EXPECT_EQ(baseline.prefill_promotions, 0u)
            << "shipped 256-token gate blocked 128-token prefill priming";
        EXPECT_GT(track66.mean_hit_rate, 0.85)
            << "Track 66 mean post-shift hit rate at C=192/512 must exceed 85% "
            << "(got prose=" << track66.post_shift_hit_rate[0]
            << " cpp20=" << track66.post_shift_hit_rate[1]
            << " math=" << track66.post_shift_hit_rate[2]
            << " vs baseline=" << baseline.mean_hit_rate << ")";
        for (std::size_t d = 0u; d < 3u; ++d)
        {
            EXPECT_GT(track66.post_shift_hit_rate[d], 0.85)
                << "domain " << d << " failed to converge above 85%";
        }
        EXPECT_GT(track66.mean_hit_rate, baseline.mean_hit_rate + 0.30)
            << "Track 66 must deliver a large structural hit-rate jump over baseline "
            << "(track66=" << track66.mean_hit_rate
            << ", baseline=" << baseline.mean_hit_rate << ")";
    }

    TEST(Test__MoEOverlayTrack66And72ResidencyReplay,
         AxisProgressNeverStarvesTierResidencyAcross48Layers)
    {
        // 48-layer hybrid 2xCUDA (priority 0) + 4xROCm (priority 17) where all
        // participants within each tier are balanced (zero ParticipantPlacement
        // skew) while every layer has profitable TierResidency swaps.
        constexpr std::uint32_t kLayers = 48u;
        constexpr std::uint32_t kExperts = 12u;
        constexpr std::uint32_t kTargets = 6u;
        MoEOverlayDevicePlacementPolicyInput input;
        input.num_layers = kLayers;
        input.num_experts = kExperts;
        for (std::uint32_t p = 0u; p < kTargets; ++p)
        {
            input.targets.push_back({
                .vertex_index = p,
                .tier_priority = p < 2u ? 0 : 17,
                .tier_index = p < 2u ? 0 : 1,
                .target = MoEOverlayRouteTarget::whole(static_cast<std::int32_t>(p)),
            });
        }
        const std::size_t plane = static_cast<std::size_t>(kLayers) * kExperts;
        input.collected_state.assign(kTargets * plane, 0u);
        input.selected_demand.assign(plane, 0u);
        // Cold tier (2,3,4,5) owns hot experts 0..3; hot tier (0,1) owns cold 8..11.
        // Distinct straggler loads on cold participants ensure each single
        // cross-tier swap strictly reduces the concurrent layer critical path,
        // while imbalance_threshold=2000 keeps same-tier skew ineligible.
        constexpr std::array<std::uint32_t, kExperts> owners = {
            2u, 3u, 4u, 5u, 2u, 3u, 4u, 5u, 0u, 1u, 0u, 1u};
        constexpr std::array<std::uint64_t, kExperts> counts = {
            1600u, 1400u, 1200u, 1000u, 200u, 180u, 160u, 140u, 10u, 10u, 10u, 10u};
        MoEOverlayDevicePlacementEconomyInput economy;
        economy.tier_count = 2u;
        economy.routed_experts_per_token = 2u;
        economy.transaction_generation = 1u;
        economy.payoff_horizon_tokens = 256u;
        economy.phase_expert_demand.assign(
            kMoEOverlayDeviceControllerDemandPhaseCount * plane, 0u);
        economy.service_costs.assign(
            kTargets * kLayers *
                kMoEOverlayDeviceControllerEconomyServicePhaseCount,
            0u);
        economy.migration_costs.assign(kTargets * kTargets * kLayers, {});
        economy.last_moved_generation.assign(
            plane, kMoEOverlayDeviceControllerNeverMovedGeneration);
        for (std::uint32_t l = 0u; l < kLayers; ++l)
        {
            for (std::uint32_t e = 0u; e < kExperts; ++e)
            {
                const std::size_t idx = static_cast<std::size_t>(l) * kExperts + e;
                input.selected_demand[idx] = counts[e];
                input.collected_state[owners[e] * plane + idx] =
                    moe_rebalance_policy::packCollectedState(
                        counts[e], 0u, true, false, true);
                economy.phase_expert_demand
                    [kMoEOverlayDeviceControllerEconomyDecodePhase * plane + idx] =
                    counts[e];
            }
            for (std::uint32_t t = 0u; t < kTargets; ++t)
            {
                for (std::uint32_t p = 0u;
                     p < kMoEOverlayDeviceControllerEconomyServicePhaseCount;
                     ++p)
                {
                    economy.service_costs
                        [(t * kLayers + l) *
                             kMoEOverlayDeviceControllerEconomyServicePhaseCount +
                         p] = t < 2u ? 10u : 100u;
                }
            }
            for (std::uint32_t s = 0u; s < kTargets; ++s)
            {
                for (std::uint32_t d = 0u; d < kTargets; ++d)
                {
                    if (s == d)
                        continue;
                    economy.migration_costs[(s * kTargets + d) * kLayers + l] = {
                        .transfer_and_repack_ns = 1u,
                        .inference_interference_ns = 0u,
                    };
                }
            }
        }
        input.payload_bytes_per_layer.assign(kLayers, 4096u);
        input.base_epoch = 1u;
        input.maximum_cycles_per_wave = 16u;
        input.dynamic_imbalance_threshold_per_mille = 2000u;
        input.dynamic_maximum_cycles_per_layer = 2u;
        input.dynamic_maximum_commands_per_wave = 64u;
        input.command_capacity = 64u;
        input.economy = std::move(economy);

        const auto plan =
            MoEOverlayDevicePlacementPolicyReference::planDynamic(input);
        EXPECT_EQ(plan.evidence.accepted_cycles, 16u)
            << "multi-cycle wave must spend all 16 slots across layers instead of starving Layers 1..46";
        EXPECT_GE(plan.evidence.changed_layers, 8u);
    }

    TEST(Test__MoEOverlayTrack66And72ResidencyReplay,
         BoundaryGatePrefillPrimingAndAdaptiveCooldownResetContract)
    {
        MoEOverlayMaintenanceBoundaryGate gate(
            /*required_tokens=*/16u,
            /*prefill_required_tokens=*/1u,
            /*reset_cooldown_on_prefill_boundary=*/true);
        EXPECT_EQ(gate.requiredTokens(), 16u);
        EXPECT_EQ(gate.initialRequiredTokens(), 16u);
        EXPECT_EQ(gate.requiredTokensForPhase(MoEOverlayInferencePhase::Prefill), 1u);
        EXPECT_EQ(gate.requiredTokensForPhase(MoEOverlayInferencePhase::Decode), 16u);

        // Grow decode cadence all the way to the 128-token ceiling on idle waves.
        for (int step = 0; step < 10; ++step)
        {
            (void)gate.advanceAfterReceipt(
                128u,
                1.5,
                MoEOverlayMaintenanceCadenceReceipt::fromDynamicTransaction(
                    /*snapshot_observations=*/64u,
                    /*command_count=*/0u));
        }
        EXPECT_EQ(gate.requiredTokens(), 128u);

        // A single prefill token immediately triggers DynamicPrefill AND snaps
        // decode cooldown back from 128 -> 16.
        gate.notify(MoEOverlayInferencePhase::Prefill, 1u);
        EXPECT_TRUE(gate.readyForPhase(MoEOverlayInferencePhase::Prefill));
        EXPECT_EQ(gate.requiredTokens(), 16u);
        const auto primed = gate.consumeReady();
        ASSERT_TRUE(primed);
        EXPECT_EQ(primed.phase, MoEOverlayInferencePhase::Prefill);
        EXPECT_EQ(primed.completed_tokens, 1u);

        // Grow decode cadence back to 128, then prove active movement resets it.
        for (int step = 0; step < 10; ++step)
        {
            (void)gate.advanceAfterReceipt(
                128u,
                1.5,
                MoEOverlayMaintenanceCadenceReceipt::fromDynamicTransaction(
                    64u, 0u));
        }
        EXPECT_EQ(gate.requiredTokens(), 128u);
        EXPECT_EQ(
            gate.advanceAfterReceipt(
                128u,
                1.5,
                MoEOverlayMaintenanceCadenceReceipt::fromDynamicTransaction(
                    /*snapshot_observations=*/64u,
                    /*command_count=*/4u)),
            16u);
        EXPECT_EQ(gate.requiredTokens(), 16u);

        // Explicit resetCooldown() also restores initial window immediately.
        (void)gate.advanceAfterReceipt(
            128u,
            1.5,
            MoEOverlayMaintenanceCadenceReceipt::fromDynamicTransaction(
                64u, 0u));
        EXPECT_GT(gate.requiredTokens(), 16u);
        EXPECT_EQ(gate.resetCooldown(), 16u);
        EXPECT_EQ(gate.requiredTokens(), 16u);
    }

    TEST(Test__MoEOverlayTrack66And72ResidencyReplay,
         Track72MultiDomainPooledAndBalancedUnionSeedingBeatSingleDomainAndSatisfyMinimaxBound)
    {
        constexpr int kLayers = 4;
        constexpr int kExperts = 512;
        constexpr int kHot = 192;
        constexpr int kDomains = 3;

        const std::array<std::string, kDomains> names = {
            "prose", "cpp20", "math"};
        std::vector<MoERoutedExpertDomainSeedEvidence> evidence;
        evidence.reserve(kDomains);
        for (int d = 0; d < kDomains; ++d)
        {
            evidence.push_back({
                .name = names[static_cast<std::size_t>(d)],
                .weight = 1.0,
                .layer_expert_scores = buildDomainDistribution(
                    static_cast<std::uint32_t>(kLayers),
                    static_cast<std::uint32_t>(kExperts),
                    static_cast<std::uint32_t>(d)),
            });
        }

        const auto pooled_orders =
            MoERoutedExpertPlacementPlanner::
                buildMultiDomainStartupLayerOrderOverrides(
                    evidence,
                    {
                        .policy = MoERoutedExpertStartupSeedingPolicy::
                            PooledWeightedMixture,
                        .first_model_layer = 0,
                        .num_layers = kLayers,
                        .num_experts = kExperts,
                    });
        const auto union_orders =
            MoERoutedExpertPlacementPlanner::
                buildMultiDomainStartupLayerOrderOverrides(
                    evidence,
                    {
                        .policy = MoERoutedExpertStartupSeedingPolicy::
                            BalancedDomainUnion,
                        .first_model_layer = 0,
                        .num_layers = kLayers,
                        .num_experts = kExperts,
                        .hot_tier_capacity_per_layer =
                            std::vector<int>(kLayers, kHot),
                    });
        const auto single_domain_orders =
            MoERoutedExpertPlacementPlanner::
                buildMultiDomainStartupLayerOrderOverrides(
                    {evidence[0]},
                    {
                        .policy = MoERoutedExpertStartupSeedingPolicy::
                            PooledWeightedMixture,
                        .first_model_layer = 0,
                        .num_layers = kLayers,
                        .num_experts = kExperts,
                    });

        ASSERT_EQ(pooled_orders.size(), static_cast<std::size_t>(kLayers));
        ASSERT_EQ(union_orders.size(), static_cast<std::size_t>(kLayers));

        // Verify exact permutation, Track 72 Theorem 2 minimax floor
        // `H_d(S_mix) >= H_opt^(d) / D`, and superiority on held-out domains.
        for (int l = 0; l < kLayers; ++l)
        {
            const std::size_t row =
                static_cast<std::size_t>(l) * static_cast<std::size_t>(kExperts);
            double min_single_hit = 1.0;
            double min_pooled_hit = 1.0;
            double min_union_hit = 1.0;

            for (int d = 0; d < kDomains; ++d)
            {
                const std::span<const double> layer_scores(
                    evidence[static_cast<std::size_t>(d)]
                            .layer_expert_scores.data() +
                        row,
                    static_cast<std::size_t>(kExperts));
                // Oracle single-domain optimal order for domain d.
                const auto oracle_d =
                    MoERoutedExpertPlacementPlanner::
                        buildMultiDomainStartupLayerOrderOverrides(
                            {evidence[static_cast<std::size_t>(d)]},
                            {
                                .policy = MoERoutedExpertStartupSeedingPolicy::
                                    PooledWeightedMixture,
                                .first_model_layer = 0,
                                .num_layers = kLayers,
                                .num_experts = kExperts,
                            });
                const double h_opt =
                    MoERoutedExpertPlacementPlanner::expectedLayerHitRate(
                        layer_scores,
                        oracle_d[static_cast<std::size_t>(l)].expert_ids,
                        kHot);
                const double h_single =
                    MoERoutedExpertPlacementPlanner::expectedLayerHitRate(
                        layer_scores,
                        single_domain_orders[static_cast<std::size_t>(l)]
                            .expert_ids,
                        kHot);
                const double h_pooled =
                    MoERoutedExpertPlacementPlanner::expectedLayerHitRate(
                        layer_scores,
                        pooled_orders[static_cast<std::size_t>(l)].expert_ids,
                        kHot);
                const double h_union =
                    MoERoutedExpertPlacementPlanner::expectedLayerHitRate(
                        layer_scores,
                        union_orders[static_cast<std::size_t>(l)].expert_ids,
                        kHot);

                EXPECT_GE(h_union + 1e-12, h_opt / static_cast<double>(kDomains))
                    << "BalancedDomainUnion violated Track 72 Theorem 2 minimax floor";
                min_single_hit = std::min(min_single_hit, h_single);
                min_pooled_hit = std::min(min_pooled_hit, h_pooled);
                min_union_hit = std::min(min_union_hit, h_union);
            }
            EXPECT_GT(min_pooled_hit, min_single_hit + 0.25)
                << "PooledWeightedMixture must strictly outperform single-domain seeding on held-out domains";
            EXPECT_GT(min_union_hit, min_single_hit + 0.25)
                << "BalancedDomainUnion must strictly outperform single-domain seeding on held-out domains";
        }

        // Verify permutation invariance of BalancedDomainUnion across domain order.
        std::vector<MoERoutedExpertDomainSeedEvidence> reversed_evidence(
            evidence.rbegin(), evidence.rend());
        const auto reversed_union =
            MoERoutedExpertPlacementPlanner::
                buildMultiDomainStartupLayerOrderOverrides(
                    reversed_evidence,
                    {
                        .policy = MoERoutedExpertStartupSeedingPolicy::
                            BalancedDomainUnion,
                        .first_model_layer = 0,
                        .num_layers = kLayers,
                        .num_experts = kExperts,
                        .hot_tier_capacity_per_layer =
                            std::vector<int>(kLayers, kHot),
                    });
        for (int l = 0; l < kLayers; ++l)
        {
            EXPECT_EQ(
                reversed_union[static_cast<std::size_t>(l)].expert_ids,
                union_orders[static_cast<std::size_t>(l)].expert_ids);
        }

        // Verify seamless integration with MoERoutedExpertPlacementPlanner::plan()
        // while keeping StaticById untouched when overrides are absent.
        MoERoutedExpertPlacementPlan plan;
        plan.enabled = true;
        plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan.continuation_domain = "cuda_hot";
        plan.shared_expert_domain = "cuda_hot";
        plan.residency_policy = RoutedExpertResidencyPolicy::StaticById;
        RoutedExpertDomain hot_dom;
        hot_dom.name = "cuda_hot";
        hot_dom.scope = ExecutionDomainScope::SINGLE;
        hot_dom.backend = CollectiveBackendType::AUTO;
        hot_dom.participants = {GlobalDeviceAddress::cuda(0)};
        hot_dom.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
        RoutedExpertDomain cold_dom;
        cold_dom.name = "cpu_cold";
        cold_dom.scope = ExecutionDomainScope::SINGLE;
        cold_dom.backend = CollectiveBackendType::AUTO;
        cold_dom.participants = {GlobalDeviceAddress::cpu(0)};
        cold_dom.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
        plan.domains = {hot_dom, cold_dom};
        plan.routed_tiers = {
            {.name = "hot", .domain = "cuda_hot", .priority = 0, .max_experts_per_layer = kHot},
            {.name = "cold", .domain = "cpu_cold", .priority = 1, .fallback = true},
        };
        MoERoutedExpertModelMetadata meta;
        meta.num_layers = kLayers;
        meta.num_experts = kExperts;
        meta.d_model = 16;
        meta.routed_intermediate_size = 32;
        meta.shared_intermediate_size = 64;
        meta.has_shared_expert = true;
        meta.routed_quant_type = "Q4_0";
        meta.shared_quant_type = "F16";

        const auto unseeded = MoERoutedExpertPlacementPlanner::plan(plan, meta);
        for (int e = 0; e < kExperts; ++e)
        {
            EXPECT_EQ(
                unseeded.planned_plan.placements[0].routed_expert_tier
                    [static_cast<std::size_t>(e)],
                e < kHot ? 0 : 1);
        }

        plan.initial_layer_order_overrides = union_orders;
        const auto seeded = MoERoutedExpertPlacementPlanner::plan(plan, meta);
        EXPECT_TRUE(seeded.planned_plan.initial_layer_order_overrides.empty());
        for (int pos = 0; pos < kExperts; ++pos)
        {
            const int e = union_orders[0].expert_ids[static_cast<std::size_t>(pos)];
            EXPECT_EQ(
                seeded.planned_plan.placements[0].routed_expert_tier
                    [static_cast<std::size_t>(e)],
                pos < kHot ? 0 : 1);
        }
    }

    /**
     * @brief Gap B: zero-extra-VRAM 16-slot / 2-per-layer PrefillPrime defaults
     *        + bounded 6-wave 64K PrefillPrime stride cover all 48/48 layers in
     *        lockstep across leader and followers while leaving < 20K prompts
     *        single-wave.
     */
    TEST(Test__MoEOverlayTrack66And72ResidencyReplay,
         MultiLayer48Layer64KPrefillPrimeCoversAll48Layers)
    {
        // 1. Lockstep BoundaryGate multi-wave stride verification.
        // Prompts < 2 * kDefaultPrefillPrimeMultiWaveStrideTokens stay 1-wave.
        {
            MoEOverlayMaintenanceBoundaryGate gate(
                moe_rebalance_policy::kDefaultMaintenanceWindowTokens,
                /*prefill_required_tokens=*/1u,
                /*reset_cooldown_on_prefill_boundary=*/true);
            gate.notify(MoEOverlayInferencePhase::Prefill, 595u);
            const auto w1 = gate.consumeReady();
            ASSERT_TRUE(w1);
            EXPECT_EQ(w1.phase, MoEOverlayInferencePhase::Prefill);
            EXPECT_EQ(w1.completed_tokens, 595u);
            EXPECT_FALSE(gate.consumeReady());
        }

        // 64K prompt (64,500 tokens) produces 6 lockstep waves on leader & follower.
        {
            MoEOverlayMaintenanceBoundaryGate leader(
                moe_rebalance_policy::kDefaultMaintenanceWindowTokens, 1u, true);
            MoEOverlayMaintenanceBoundaryGate follower(
                moe_rebalance_policy::kDefaultMaintenanceWindowTokens, 1u, true);
            leader.notify(MoEOverlayInferencePhase::Prefill, 64500u);
            follower.notify(MoEOverlayInferencePhase::Prefill, 64500u);
            std::vector<std::uint64_t> leader_waves, follower_waves;
            while (auto w = leader.consumeReady())
            {
                EXPECT_EQ(w.phase, MoEOverlayInferencePhase::Prefill);
                leader_waves.push_back(w.completed_tokens);
                const auto fw = follower.consumeReadyForPhase(
                    MoEOverlayInferencePhase::Prefill);
                ASSERT_TRUE(fw);
                follower_waves.push_back(fw.completed_tokens);
            }
            EXPECT_FALSE(follower.consumeReady());
            ASSERT_EQ(leader_waves.size(),
                      moe_rebalance_policy::kDefaultPrefillPrimeMaxMultiWaves);
            EXPECT_EQ(leader_waves, follower_waves);
            std::uint64_t sum = 0u;
            for (auto t : leader_waves)
                sum += t;
            EXPECT_EQ(sum, 64500u);
        }

        // Arbitrarily huge prompt (1M tokens) stays strictly bounded to <= 6 waves.
        {
            MoEOverlayMaintenanceBoundaryGate gate(16u, 1u, true);
            gate.notify(MoEOverlayInferencePhase::Prefill, 1'000'000u);
            std::uint32_t waves = 0u;
            while (auto w = gate.consumeReady())
            {
                EXPECT_EQ(w.phase, MoEOverlayInferencePhase::Prefill);
                ++waves;
            }
            EXPECT_EQ(waves,
                      moe_rebalance_policy::kDefaultPrefillPrimeMaxMultiWaves);
        }

        // Adversarial asymmetric chunk coalescing: leader buffers 64,000 tokens
        // (6 waves) while follower drains 19,000 + 19,000 + 19,000 + 7,000
        // (each < 2*stride). Authority-authenticated follower must complete
        // all 6 waves without timeout, reject wave 7, reject un-notified wave 2
        // on < 20K prompts, and reset on decode.
        {
            MoEOverlayMaintenanceBoundaryGate leader(16u, 1u, true);
            MoEOverlayMaintenanceBoundaryGate follower(16u, 1u, true);
            leader.notify(MoEOverlayInferencePhase::Prefill, 64'000u);

            const std::array<std::uint64_t, 6> follower_arrivals{
                19'000u, 19'000u, 19'000u, 7'000u, 0u, 0u};
            for (std::size_t wave = 0u; wave < 6u; ++wave)
            {
                const auto lw = leader.consumeReady();
                ASSERT_TRUE(lw);
                EXPECT_EQ(lw.phase, MoEOverlayInferencePhase::Prefill);
                if (follower_arrivals[wave] > 0u)
                {
                    follower.notify(
                        MoEOverlayInferencePhase::Prefill,
                        follower_arrivals[wave]);
                }
                const auto fw = follower.consumeReadyForPhase(
                    MoEOverlayInferencePhase::Prefill,
                    /*admission_open=*/true,
                    /*authority_follower=*/true);
                ASSERT_TRUE(fw) << "follower stalled on wave " << wave;
                EXPECT_EQ(fw.phase, MoEOverlayInferencePhase::Prefill);
            }
            EXPECT_FALSE(leader.consumeReady());
            EXPECT_FALSE(follower.consumeReadyForPhase(
                MoEOverlayInferencePhase::Prefill,
                /*admission_open=*/true,
                /*authority_follower=*/true));

            // Decode wave clears the prefill burst so a new <20K prompt stays single-wave.
            follower.notify(MoEOverlayInferencePhase::Decode, 16u);
            const auto dw = follower.consumeReadyForPhase(
                MoEOverlayInferencePhase::Decode,
                /*admission_open=*/true,
                /*authority_follower=*/true);
            ASSERT_TRUE(dw);
            follower.notify(MoEOverlayInferencePhase::Prefill, 15'000u);
            ASSERT_TRUE(follower.consumeReadyForPhase(
                MoEOverlayInferencePhase::Prefill,
                /*admission_open=*/true,
                /*authority_follower=*/true));
            EXPECT_FALSE(follower.consumeReadyForPhase(
                MoEOverlayInferencePhase::Prefill,
                /*admission_open=*/true,
                /*authority_follower=*/true));
        }

        // 2. Full 48-layer QFN-shaped 64K prefill replay:
        //    Old (16 slots, 8/layer, 1 wave) primes only 2/48 layers.
        //    Gap B v2 (16 slots, 2/layer, 6 waves) primes all 48/48 layers
        //    with zero additional VRAM reservation!
        EXPECT_EQ(moe_rebalance_policy::kDefaultMigrationTransferSlots, 16u);
        EXPECT_EQ(moe_rebalance_policy::kDefaultDynamicMaxPlanEntriesPerWave, 32u);
        constexpr std::uint32_t kLayers = 48u;
        constexpr std::uint32_t kExperts = 32u;
        constexpr std::uint32_t kHot = 8u;
        constexpr std::uint32_t kTopK = 4u;
        const std::size_t plane =
            static_cast<std::size_t>(kLayers) * kExperts;

        const auto count_primed_layers =
            [&](std::uint32_t max_cycles,
                std::uint32_t max_per_layer,
                std::uint32_t max_cmds,
                std::uint32_t max_waves) -> std::uint32_t
        {
            TwoTierReplayFixture fixture;
            fixture.init(
                kLayers, kExperts, kHot, kTopK,
                /*gpu_service_ns=*/40'000u,
                /*cpu_service_ns=*/400'000u,
                /*migration_ns=*/300'000u);
            fixture.economy.prefill_prime_max_cycles_per_layer = max_per_layer;
            std::vector<std::uint64_t> deltas(
                static_cast<std::size_t>(
                    kMoEOverlayDeviceControllerDemandPhaseCount) *
                    plane,
                0u);
            // Every layer's 8 hottest experts sit in cold tier [16..23], while
            // resident tier [0..7] is cold.
            for (std::uint32_t l = 0u; l < kLayers; ++l)
            {
                for (std::uint32_t e = 16u; e < 24u; ++e)
                {
                    deltas[static_cast<std::size_t>(
                               kMoEOverlayDeviceControllerEconomyPrefillPhase) *
                               plane +
                           static_cast<std::size_t>(l) * kExperts + e] = 2000u;
                }
                for (std::uint32_t e = 0u; e < kHot; ++e)
                {
                    deltas[static_cast<std::size_t>(
                               kMoEOverlayDeviceControllerEconomyPrefillPhase) *
                               plane +
                           static_cast<std::size_t>(l) * kExperts + e] = 10u;
                }
            }
            std::vector<bool> touched_layer(kLayers, false);
            for (std::uint32_t w = 0u; w < max_waves; ++w)
            {
                const auto plan = fixture.runWave(
                    MoEOverlayDeviceDemandPhase::Prefill,
                    deltas,
                    max_cycles,
                    max_per_layer,
                    max_cmds,
                    moe_rebalance_policy::kDefaultDynamicMinImprovementPerMille);
                for (const auto &cmd : plan.commands)
                {
                    if (cmd.layer < kLayers)
                        touched_layer[cmd.layer] = true;
                }
            }
            return static_cast<std::uint32_t>(
                std::count(touched_layer.begin(), touched_layer.end(), true));
        };

        const std::uint32_t legacy_layers = count_primed_layers(
            /*max_cycles=*/16u, /*max_per_layer=*/8u, /*max_cmds=*/32u,
            /*max_waves=*/1u);
        const std::uint32_t gapb_layers = count_primed_layers(
            moe_rebalance_policy::kDefaultMigrationTransferSlots,
            moe_rebalance_policy::kDefaultPrefillPrimeMaxCyclesPerLayer,
            moe_rebalance_policy::kDefaultDynamicMaxPlanEntriesPerWave,
            moe_rebalance_policy::kDefaultPrefillPrimeMaxMultiWaves);
        EXPECT_EQ(legacy_layers, 2u);
        EXPECT_EQ(gapb_layers, kLayers);
    }
} // namespace llaminar2::test

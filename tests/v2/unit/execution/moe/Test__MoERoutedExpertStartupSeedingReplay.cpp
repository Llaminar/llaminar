/**
 * @file Test__MoERoutedExpertStartupSeedingReplay.cpp
 * @brief Device-free unit and out-of-sample multi-domain replay tests for Track 72B live startup seeding.
 */

#include "config/OrchestrationConfig.h"
#include "config/OrchestrationConfigParser.h"
#include "execution/moe/DecodeExpertHistogram.h"
#include "execution/moe/MoEExpertOwnerMap.h"
#include "execution/moe/MoEOverlayResidencyAuthority.h"
#include "execution/moe/MoERoutedExpertPlacementPlanner.h"
#include "execution/moe/MoERoutedExpertStartupSeeding.h"
#include "execution/runner/PreparedWeightAuthorityIdentity.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace llaminar2::test
{
    namespace
    {
        struct TempDirGuard
        {
            std::filesystem::path dir;

            explicit TempDirGuard(const std::string &tag)
            {
                const auto base = std::filesystem::temp_directory_path();
                dir = base / ("llaminar_track72b_test_" + tag + "_" +
                              std::to_string(std::random_device{}()));
                std::filesystem::create_directories(dir);
            }

            ~TempDirGuard()
            {
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        };

        void writeTextFile(const std::filesystem::path &path, const std::string &text)
        {
            std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(out.good()) << "Failed to open " << path;
            out.write(text.data(), static_cast<std::streamsize>(text.size()));
            ASSERT_TRUE(out.good());
        }

        /**
         * @brief Build a realistic Zipf + universal-core + domain-specialty probability table.
         *
         * Mirrors observed MoE routing structure: a shared high-frequency universal core
         * across domains plus domain-shifted specialty experts and heavy-tail Zipf decay,
         * deliberately displaced away from expert ID 0 so ordinal StaticById starts cold.
         */
        std::vector<double> buildRealisticDomainProbs(
            int num_layers,
            int num_experts,
            int domain_idx)
        {
            std::vector<double> probs(
                static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts),
                0.0);
            for (int l = 0; l < num_layers; ++l)
            {
                const size_t row = static_cast<size_t>(l) * static_cast<size_t>(num_experts);
                const int core_offset = (211 + 37 * l) % num_experts;
                const int spec_offset = (317 + 73 * domain_idx + 29 * l) % num_experts;
                double sum = 0.0;
                for (int e = 0; e < num_experts; ++e)
                {
                    const int d_core = (e - core_offset + num_experts) % num_experts;
                    const int d_spec = (e - spec_offset + num_experts) % num_experts;
                    // Heavy-tail shared universal core + domain-specific cluster.
                    const double shared_core =
                        (d_core < 40) ? (3.2 / std::pow(static_cast<double>(d_core + 1), 0.85))
                                      : (0.04 / std::pow(static_cast<double>(d_core + 1), 0.45));
                    const double domain_spec =
                        (d_spec < 32) ? (4.5 / std::pow(static_cast<double>(d_spec + 1), 0.90))
                                      : 0.0;
                    const double val = shared_core + domain_spec + 0.002;
                    probs[row + static_cast<size_t>(e)] = val;
                    sum += val;
                }
                for (int e = 0; e < num_experts; ++e)
                    probs[row + static_cast<size_t>(e)] /= sum;
            }
            return probs;
        }

        /** @brief Draw independent multinomial route counts from a domain distribution. */
        std::vector<double> sampleRoutingCounts(
            const std::vector<double> &probs,
            int num_layers,
            int num_experts,
            int samples_per_layer,
            uint64_t seed)
        {
            std::mt19937_64 rng(seed);
            std::vector<double> counts(probs.size(), 0.0);
            for (int l = 0; l < num_layers; ++l)
            {
                const size_t row = static_cast<size_t>(l) * static_cast<size_t>(num_experts);
                std::discrete_distribution<int> dist(
                    probs.begin() + static_cast<std::ptrdiff_t>(row),
                    probs.begin() + static_cast<std::ptrdiff_t>(row + static_cast<size_t>(num_experts)));
                for (int s = 0; s < samples_per_layer; ++s)
                {
                    const int e = dist(rng);
                    counts[row + static_cast<size_t>(e)] += 1.0;
                }
            }
            return counts;
        }

        MoERoutedExpertPlacementPlan makeTwoTierOverlayPlan(
            bool gpu_plus_cpu,
            RoutedExpertResidencyPolicy residency_policy,
            int first_model_layer,
            const std::vector<int> &hot_tier_resolved_quotas,
            int num_experts)
        {
            MoERoutedExpertPlacementPlan plan;
            plan.enabled = true;
            plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
            plan.continuation_domain = "tier0_dom";
            plan.base_model_domain = "tier0_dom";
            plan.shared_expert_domain = "tier0_dom";
            plan.continuation_domain_spec.domain = "tier0_dom";
            plan.residency_policy = residency_policy;
            plan.first_model_layer = first_model_layer;

            RoutedExpertDomain d0;
            d0.name = "tier0_dom";
            d0.scope = ExecutionDomainScope::RANK_LOCAL;
            d0.backend = CollectiveBackendType::NCCL;
            d0.owner_rank = 0;
            d0.participants = {
                GlobalDeviceAddress::cuda(0),
                GlobalDeviceAddress::cuda(1),
            };
            d0.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;

            RoutedExpertDomain d1;
            d1.name = "tier1_dom";
            d1.scope = gpu_plus_cpu ? ExecutionDomainScope::SINGLE
                                    : ExecutionDomainScope::RANK_LOCAL;
            d1.backend = gpu_plus_cpu ? CollectiveBackendType::HOST
                                      : CollectiveBackendType::RCCL;
            d1.owner_rank = gpu_plus_cpu ? 0 : 1;
            d1.participants = gpu_plus_cpu
                ? std::vector<GlobalDeviceAddress>{GlobalDeviceAddress::cpu(0)}
                : std::vector<GlobalDeviceAddress>{
                      GlobalDeviceAddress::rocm(0),
                      GlobalDeviceAddress::rocm(1),
                  };
            d1.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;

            std::vector<int> cold_quotas;
            cold_quotas.reserve(hot_tier_resolved_quotas.size());
            for (const int hot : hot_tier_resolved_quotas)
                cold_quotas.push_back(num_experts - hot);

            plan.domains = {d0, d1};
            plan.routed_tiers = {
                RoutedExpertTier{
                    .name = "tier_0",
                    .domain = "tier0_dom",
                    .priority = 0,
                    .max_experts_per_layer = 0,
                    .fallback = false,
                    .resolved_live_experts_per_layer = hot_tier_resolved_quotas,
                },
                RoutedExpertTier{
                    .name = "tier_1",
                    .domain = "tier1_dom",
                    .priority = 1,
                    .max_experts_per_layer = 0,
                    .fallback = true,
                    .resolved_live_experts_per_layer = cold_quotas,
                },
            };
            return plan;
        }

        MoERoutedExpertModelMetadata makeMetadata(
            int first_model_layer,
            int num_layers,
            int main_layers,
            int num_experts)
        {
            MoERoutedExpertModelMetadata meta;
            meta.first_model_layer = first_model_layer;
            meta.num_layers = num_layers;
            meta.main_inference_layer_count = first_model_layer + main_layers;
            meta.num_experts = num_experts;
            meta.d_model = 16;
            meta.routed_intermediate_size = 32;
            meta.shared_intermediate_size = 64;
            meta.has_shared_expert = true;
            meta.routed_quant_type = "Q4_0";
            meta.shared_quant_type = "F16";
            return meta;
        }
    } // namespace

    TEST(Test__MoERoutedExpertStartupSeedingReplay,
         PriorJsonRoundTripFingerprintAndStrictRejection)
    {
        TempDirGuard tmp("json_roundtrip");

        MoERoutedExpertRoutingPrior prior;
        prior.first_model_layer = 0;
        prior.num_layers = 2;
        prior.num_experts = 4;
        prior.domains = {
            {.name = "prose", .weight = 1.0, .layer_expert_scores = {10, 2, 1, 0, 0, 5, 12, 1}},
            {.name = "cpp", .weight = 2.0, .layer_expert_scores = {1, 8, 3, 20, 9, 1, 2, 0}},
        };

        const std::string encoded = serializeMoERoutedExpertRoutingPrior(prior);
        const auto decoded = deserializeMoERoutedExpertRoutingPrior(encoded);
        EXPECT_EQ(decoded.first_model_layer, 0);
        EXPECT_EQ(decoded.num_layers, 2);
        EXPECT_EQ(decoded.num_experts, 4);
        ASSERT_EQ(decoded.domains.size(), 2u);
        EXPECT_EQ(decoded.domains[0].name, "prose");
        EXPECT_DOUBLE_EQ(decoded.domains[1].weight, 2.0);
        EXPECT_EQ(decoded.domains[1].layer_expert_scores, prior.domains[1].layer_expert_scores);
        EXPECT_NE(decoded.content_fingerprint, 0u);
        EXPECT_EQ(decoded.content_fingerprint, computeMoERoutedExpertRoutingPriorFingerprint(prior));

        // Atomic upsert: create -> append -> overwrite -> reject geometry mismatch.
        const auto prior_file = tmp.dir / "prior.json";
        upsertMoERoutedExpertRoutingPriorDomain(prior_file.string(), 0, 2, 4, prior.domains[0]);
        auto loaded_one = loadMoERoutedExpertRoutingPrior(prior_file.string());
        ASSERT_EQ(loaded_one.domains.size(), 1u);

        upsertMoERoutedExpertRoutingPriorDomain(prior_file.string(), 0, 2, 4, prior.domains[1]);
        auto loaded_two = loadMoERoutedExpertRoutingPrior(prior_file.string());
        ASSERT_EQ(loaded_two.domains.size(), 2u);
        EXPECT_EQ(loaded_two.content_fingerprint, decoded.content_fingerprint);

        auto updated_prose = prior.domains[0];
        updated_prose.weight = 3.5;
        upsertMoERoutedExpertRoutingPriorDomain(prior_file.string(), 0, 2, 4, updated_prose);
        auto loaded_updated = loadMoERoutedExpertRoutingPrior(prior_file.string());
        ASSERT_EQ(loaded_updated.domains.size(), 2u);
        EXPECT_DOUBLE_EQ(loaded_updated.domains[0].weight, 3.5);
        EXPECT_NE(loaded_updated.content_fingerprint, decoded.content_fingerprint);

        EXPECT_THROW(
            upsertMoERoutedExpertRoutingPriorDomain(prior_file.string(), 0, 3, 4, updated_prose),
            std::invalid_argument);

        // Strict schema rejection cases.
        const auto base_json = nlohmann::json::parse(encoded);
        {
            auto bad = base_json;
            bad["schema_version"] = 2;
            EXPECT_THROW((void)deserializeMoERoutedExpertRoutingPrior(bad.dump()), std::invalid_argument);
        }
        {
            auto bad = base_json;
            bad["unknown_key"] = 1;
            EXPECT_THROW((void)deserializeMoERoutedExpertRoutingPrior(bad.dump()), std::invalid_argument);
        }
        {
            auto bad = base_json;
            bad["domains"][0]["weight"] = 0.0;
            EXPECT_THROW((void)deserializeMoERoutedExpertRoutingPrior(bad.dump()), std::invalid_argument);
        }
        {
            auto bad = base_json;
            bad["domains"][0]["layer_expert_scores"][0][0] = -1.0;
            EXPECT_THROW((void)deserializeMoERoutedExpertRoutingPrior(bad.dump()), std::invalid_argument);
        }
        {
            auto bad = base_json;
            bad["domains"][1]["name"] = "prose"; // duplicate
            EXPECT_THROW((void)deserializeMoERoutedExpertRoutingPrior(bad.dump()), std::invalid_argument);
        }
        {
            auto bad = base_json;
            bad["domains"][0]["layer_expert_scores"].push_back({1, 1, 1, 1});
            EXPECT_THROW((void)deserializeMoERoutedExpertRoutingPrior(bad.dump()), std::invalid_argument);
        }
        EXPECT_THROW(
            (void)loadMoERoutedExpertRoutingPrior((tmp.dir / "missing.json").string()),
            std::runtime_error);
    }

    TEST(Test__MoERoutedExpertStartupSeedingReplay,
         SidecarAutoDiscoveryPrecedenceAndDisable)
    {
        TempDirGuard tmp("sidecar");
        const auto model_path = tmp.dir / "ModelX-UD-Q4_K_XL-00001-of-00004.gguf";
        const auto dir_sidecar = tmp.dir / "moe-routing-prior.json";
        const auto base_sidecar = tmp.dir / "ModelX-UD-Q4_K_XL.moe-routing-prior.json";
        const auto exact_sidecar = tmp.dir / "ModelX-UD-Q4_K_XL-00001-of-00004.moe-routing-prior.json";
        const auto explicit_file = tmp.dir / "explicit.json";

        // No sidecar -> nullopt.
        EXPECT_FALSE(resolveMoERoutedExpertRoutingPriorPath(model_path.string(), std::nullopt).has_value());

        // Directory-level sidecar discovered first when only it exists.
        writeTextFile(dir_sidecar, "{}");
        auto res = resolveMoERoutedExpertRoutingPriorPath(model_path.string(), std::nullopt);
        ASSERT_TRUE(res.has_value());
        EXPECT_EQ(res->source, MoERoutedExpertStartupSeedingSource::ModelSidecar);
        EXPECT_EQ(res->path, dir_sidecar.string());

        // Sharded base stem sidecar beats directory-level sidecar.
        writeTextFile(base_sidecar, "{}");
        res = resolveMoERoutedExpertRoutingPriorPath(model_path.string(), std::nullopt);
        ASSERT_TRUE(res.has_value());
        EXPECT_EQ(res->path, base_sidecar.string());

        // Exact file stem sidecar beats sharded base stem sidecar.
        writeTextFile(exact_sidecar, "{}");
        res = resolveMoERoutedExpertRoutingPriorPath(model_path.string(), std::nullopt);
        ASSERT_TRUE(res.has_value());
        EXPECT_EQ(res->path, exact_sidecar.string());

        // Explicit prior path beats all sidecars.
        MoERoutedExpertStartupSeedingConfig explicit_cfg;
        explicit_cfg.prior_path = explicit_file.string();
        res = resolveMoERoutedExpertRoutingPriorPath(model_path.string(), explicit_cfg);
        ASSERT_TRUE(res.has_value());
        EXPECT_EQ(res->source, MoERoutedExpertStartupSeedingSource::ExplicitPath);
        EXPECT_EQ(res->path, explicit_file.string());

        // Disabled suppresses sidecar auto-discovery completely.
        MoERoutedExpertStartupSeedingConfig off_cfg;
        off_cfg.mode = MoERoutedExpertStartupSeedingMode::Disabled;
        EXPECT_FALSE(resolveMoERoutedExpertRoutingPriorPath(model_path.string(), off_cfg).has_value());

        // Corrupt sidecar fails fast when applied (no silent fallback to unseeded!).
        auto plan = makeTwoTierOverlayPlan(
            /*gpu_plus_cpu=*/false, RoutedExpertResidencyPolicy::StaticById, 0, {2, 2}, 4);
        const auto meta = makeMetadata(0, 2, 2, 4);
        EXPECT_THROW(
            (void)applyMoERoutedExpertStartupSeeding(plan, meta, model_path.string(), std::nullopt),
            std::invalid_argument);
    }

    TEST(Test__MoERoutedExpertStartupSeedingReplay,
         CLIAndYAMLConfigParsingValidationAndIdentity)
    {
        OrchestrationConfigParser parser;
        std::vector<std::string> args = {
            "llaminar2", "-m", "/tmp/fake.gguf",
            "--moe-residency-maintenance", "observe",
            "--moe-startup-seeding", "pooled-weighted-mixture",
            "--moe-routing-prior", "/tmp/prior.json",
            "--moe-routing-prior-export", "/tmp/out.json",
            "--moe-routing-prior-domain", "math",
            "--moe-routing-prior-domain-weight", "2.5",
        };
        std::vector<char *> argv;
        for (auto &a : args) argv.push_back(a.data());
        const auto cli = parser.parseArgs(static_cast<int>(argv.size()), argv.data());
        ASSERT_TRUE(cli.moe_startup_seeding.has_value());
        EXPECT_EQ(cli.moe_startup_seeding->mode,
                  MoERoutedExpertStartupSeedingMode::PooledWeightedMixture);
        EXPECT_EQ(cli.moe_startup_seeding->prior_path, "/tmp/prior.json");
        EXPECT_EQ(cli.moe_startup_seeding->export_prior_path, "/tmp/out.json");
        EXPECT_EQ(cli.moe_startup_seeding->export_domain_name, "math");
        EXPECT_DOUBLE_EQ(cli.moe_startup_seeding->export_domain_weight, 2.5);
        EXPECT_TRUE(validateMoERoutedExpertStartupSeedingConfig(
            *cli.moe_startup_seeding, cli.moe_rebalance.mode).empty());

        const std::string yaml =
            "model: /tmp/fake.gguf\n"
            "moe:\n"
            "  residency_maintenance: observe\n"
            "  startup_seeding_mode: pooled-weighted-mixture\n"
            "  routing_prior_path: /tmp/prior.json\n"
            "  routing_prior_export_path: /tmp/out.json\n"
            "  routing_prior_domain_name: math\n"
            "  routing_prior_domain_weight: 2.5\n";
        const auto parsed_yaml = parser.parseYamlString(yaml);
        ASSERT_TRUE(parsed_yaml.moe_startup_seeding.has_value());
        EXPECT_EQ(*parsed_yaml.moe_startup_seeding, *cli.moe_startup_seeding);

        // Invalid combinations must be rejected cleanly.
        {
            MoERoutedExpertStartupSeedingConfig bad;
            bad.mode = MoERoutedExpertStartupSeedingMode::Disabled;
            bad.prior_path = "/tmp/prior.json";
            EXPECT_FALSE(validateMoERoutedExpertStartupSeedingConfig(
                bad, MoERebalanceRuntimeMode::Off).empty());
        }
        {
            MoERoutedExpertStartupSeedingConfig bad;
            bad.export_prior_path = "/tmp/out.json";
            EXPECT_FALSE(validateMoERoutedExpertStartupSeedingConfig(
                bad, MoERebalanceRuntimeMode::Observe).empty());
        }
        {
            MoERoutedExpertStartupSeedingConfig bad;
            bad.export_prior_path = "/tmp/out.json";
            bad.export_domain_name = "prose";
            EXPECT_FALSE(validateMoERoutedExpertStartupSeedingConfig(
                bad, MoERebalanceRuntimeMode::Off).empty());
        }

        // PreparedWeightAuthorityIdentity must distinguish unseeded vs seeded and policy changes.
        auto overlay = std::make_shared<MoERoutedExpertPlacementPlan>(
            makeTwoTierOverlayPlan(false, RoutedExpertResidencyPolicy::StaticById, 0, {4, 4}, 8));
        OrchestrationConfig cfg_unseeded;
        cfg_unseeded.model_path = "/tmp/no_sidecar_here/model.gguf";
        cfg_unseeded.moe_routed_expert_plan = overlay;

        OrchestrationConfig cfg_seeded_union = cfg_unseeded;
        cfg_seeded_union.moe_startup_seeding = MoERoutedExpertStartupSeedingConfig{
            .mode = MoERoutedExpertStartupSeedingMode::BalancedDomainUnion,
            .prior_path = "/tmp/prior.json",
        };
        OrchestrationConfig cfg_seeded_pooled = cfg_unseeded;
        cfg_seeded_pooled.moe_startup_seeding = MoERoutedExpertStartupSeedingConfig{
            .mode = MoERoutedExpertStartupSeedingMode::PooledWeightedMixture,
            .prior_path = "/tmp/prior.json",
        };

        const auto id_unseeded = routedWeightAuthorityRequestIdentity(overlay, cfg_unseeded);
        const auto id_union = routedWeightAuthorityRequestIdentity(overlay, cfg_seeded_union);
        const auto id_pooled = routedWeightAuthorityRequestIdentity(overlay, cfg_seeded_pooled);
        EXPECT_NE(id_unseeded, id_union);
        EXPECT_NE(id_union, id_pooled);
    }

    TEST(Test__MoERoutedExpertStartupSeedingReplay,
         EndToEndTieredOverlayStaticDynamicGPUCPUAndTrailingMTPB48)
    {
        TempDirGuard tmp("e2e_topos");
        constexpr int kMainLayers = 4;
        constexpr int kTotalLayers = 5; // Layer 4 mimics trailing MTP blk.48 (100% tier_0 = 512)
        constexpr int kExperts = 64;

        MoERoutedExpertRoutingPrior prior;
        prior.first_model_layer = 0;
        prior.num_layers = kMainLayers; // Main layers only; trailing layer 4 stays untouched!
        prior.num_experts = kExperts;
        for (int d = 0; d < 3; ++d)
        {
            prior.domains.push_back({
                .name = "dom_" + std::to_string(d),
                .weight = 1.0,
                .layer_expert_scores = buildRealisticDomainProbs(kMainLayers, kExperts, d),
            });
        }
        const auto prior_path = tmp.dir / "qfn_main4.moe-routing-prior.json";
        writeTextFile(prior_path, serializeMoERoutedExpertRoutingPrior(prior));

        // Varying per-layer resolved tier_0 capacities + trailing MTP layer at 100% tier_0.
        const std::vector<int> resolved_hot_caps = {12, 18, 24, 16, kExperts};
        const auto full_meta = makeMetadata(0, kTotalLayers, kMainLayers, kExperts);

        MoERoutedExpertStartupSeedingConfig seed_cfg;
        seed_cfg.mode = MoERoutedExpertStartupSeedingMode::BalancedDomainUnion;
        seed_cfg.prior_path = prior_path.string();

        // Exercise ALL 4 production matrix combinations:
        // (GPU+GPU TieredOverlay, GPU+CPU Hybrid) x (StaticById, RoutedTierRebalanced Dynamic).
        for (const bool gpu_plus_cpu : {false, true})
        {
            for (const auto policy : {RoutedExpertResidencyPolicy::StaticById,
                                      RoutedExpertResidencyPolicy::RoutedTierRebalanced})
            {
                auto plan = makeTwoTierOverlayPlan(
                    gpu_plus_cpu, policy, 0, resolved_hot_caps, kExperts);
                const auto summary = applyMoERoutedExpertStartupSeeding(
                    plan, full_meta, "", seed_cfg);
                ASSERT_TRUE(summary.applied);
                EXPECT_EQ(summary.seeded_layers, static_cast<size_t>(kMainLayers));
                EXPECT_EQ(plan.initial_layer_order_overrides.size(), static_cast<size_t>(kMainLayers));
                EXPECT_GT(summary.avg_expected_pooled_hit_rate,
                          summary.avg_expected_baseline_hit_rate + 0.15);
                EXPECT_GE(summary.min_domain_oracle_ratio + 1e-9, 1.0 / 3.0);

                // Plan through MoERoutedExpertPlacementPlanner -> concrete placements!
                const auto planned = MoERoutedExpertPlacementPlanner::plan(plan, full_meta);
                EXPECT_TRUE(planned.planned_plan.initial_layer_order_overrides.empty());
                ASSERT_EQ(planned.planned_plan.placements.size(), static_cast<size_t>(kTotalLayers));

                // Verify exact resolved tier_0 capacity on every layer and seeded membership!
                for (int l = 0; l < kTotalLayers; ++l)
                {
                    const auto &lp = planned.planned_plan.placements[static_cast<size_t>(l)];
                    const int hot_count = static_cast<int>(std::count(
                        lp.routed_expert_tier.begin(), lp.routed_expert_tier.end(), 0));
                    EXPECT_EQ(hot_count, resolved_hot_caps[static_cast<size_t>(l)])
                        << "layer=" << l << " gpu_plus_cpu=" << gpu_plus_cpu;
                }
                // Trailing MTP layer 4 (100% tier_0) must assign all experts to tier_0.
                for (int e = 0; e < kExperts; ++e)
                {
                    EXPECT_EQ(planned.planned_plan.placements[4].routed_expert_tier[static_cast<size_t>(e)], 0);
                }

                // Verify MoEExpertOwnerMap + MoEOverlayResidencyAuthority accept epoch-1 seeded layout!
                const auto owner_map = MoEExpertOwnerMap::build(planned.planned_plan);
                for (int l = 0; l < kMainLayers; ++l)
                {
                    const auto &order = plan.initial_layer_order_overrides[static_cast<size_t>(l)].expert_ids;
                    const int cap = resolved_hot_caps[static_cast<size_t>(l)];
                    for (int pos = 0; pos < kExperts; ++pos)
                    {
                        const int e = order[static_cast<size_t>(pos)];
                        const auto *owner = owner_map.ownerFor(l, e);
                        ASSERT_NE(owner, nullptr);
                        EXPECT_EQ(owner->tier_idx, pos < cap ? 0 : 1);
                    }
                }

                MoEOverlayResidencyAuthority authority(MoEOverlayResidencyAuthority::Config{
                    .initial_plan = planned.planned_plan,
                    .model_metadata = full_meta,
                    .maintenance_mode = MoERebalanceRuntimeMode::Off,
                });
                const auto snap = authority.snapshot();
                ASSERT_TRUE(snap && snap->valid());
                EXPECT_EQ(snap->epoch, 1u);
                EXPECT_EQ(snap->placement_plan->placements[0].routed_expert_tier,
                          planned.planned_plan.placements[0].routed_expert_tier);
            }
        }

        // Multi-stage MoEPipeline slice: stage owns [2, 4) from full [0, 4) prior.
        {
            const std::vector<int> stage_caps = {24, 16};
            const auto stage_meta = makeMetadata(2, 2, 2, kExperts);
            auto stage_plan = makeTwoTierOverlayPlan(
                false, RoutedExpertResidencyPolicy::StaticById, 2, stage_caps, kExperts);
            const auto stage_summary = applyMoERoutedExpertStartupSeeding(
                stage_plan, stage_meta, "", seed_cfg);
            ASSERT_TRUE(stage_summary.applied);
            EXPECT_EQ(stage_summary.seeded_layers, 2u);
            ASSERT_EQ(stage_plan.initial_layer_order_overrides.size(), 2u);
            EXPECT_EQ(stage_plan.initial_layer_order_overrides[0].layer, 2);
            EXPECT_EQ(stage_plan.initial_layer_order_overrides[1].layer, 3);
            const auto stage_planned = MoERoutedExpertPlacementPlanner::plan(stage_plan, stage_meta);
            EXPECT_EQ(stage_planned.planned_plan.placements.size(), 2u);
        }

        // Existing caller initial_layer_order_overrides (e.g. adversarial parity test) MUST NOT be overwritten!
        {
            auto adv_plan = makeTwoTierOverlayPlan(
                true, RoutedExpertResidencyPolicy::StaticById, 0, resolved_hot_caps, kExperts);
            std::vector<int> reverse_order(kExperts);
            std::iota(reverse_order.rbegin(), reverse_order.rend(), 0);
            adv_plan.initial_layer_order_overrides.push_back({.layer = 0, .expert_ids = reverse_order});
            const auto noop = applyMoERoutedExpertStartupSeeding(adv_plan, full_meta, "", seed_cfg);
            EXPECT_FALSE(noop.applied);
            EXPECT_EQ(adv_plan.initial_layer_order_overrides.size(), 1u);
            EXPECT_EQ(adv_plan.initial_layer_order_overrides[0].expert_ids, reverse_order);
        }
    }

    TEST(Test__MoERoutedExpertStartupSeedingReplay,
         HeldOutOutOfSampleMultiDomainHitRateAndMinimaxReplay)
    {
        TempDirGuard tmp("oos_replay");
        constexpr int kLayers = 4;
        constexpr int kExperts = 512;
        constexpr int kDomains = 4;
        const std::array<std::string, kDomains> domain_names = {
            "prose", "cpp", "math", "json"};

        // Build ground-truth domain routing distributions (strictly separated into train & held-out OOS draws).
        std::vector<std::vector<double>> true_probs;
        true_probs.reserve(kDomains);
        for (int d = 0; d < kDomains; ++d)
            true_probs.push_back(buildRealisticDomainProbs(kLayers, kExperts, d));

        // Step 1: Calibrate strictly on TRAINING draws via real DecodeExpertHistogram + production export!
        const auto prior_path = tmp.dir / "calibrated_4dom.moe-routing-prior.json";
        auto calib_base_plan = MoERoutedExpertPlacementPlanner::plan(
            makeTwoTierOverlayPlan(true, RoutedExpertResidencyPolicy::StaticById,
                                   0, std::vector<int>(kLayers, 128), kExperts),
            makeMetadata(0, kLayers, kLayers, kExperts)).planned_plan;

        const auto calib_owner_map =
            std::make_shared<MoEExpertOwnerMap>(MoEExpertOwnerMap::build(calib_base_plan));
        for (int d = 0; d < kDomains; ++d)
        {
            const auto train_counts = sampleRoutingCounts(
                true_probs[static_cast<size_t>(d)], kLayers, kExperts,
                /*samples_per_layer=*/4000, /*seed=*/1000u + static_cast<uint64_t>(d));
            DecodeExpertHistogram hist(DecodeExpertHistogramConfig{
                .num_layers = kLayers,
                .num_experts = kExperts,
                .top_k = 8,
                .window_size = 1024,
                .token_boundary_layer_idx = kLayers - 1,
                .placement_ownership = calib_owner_map,
            });
            for (int l = 0; l < kLayers; ++l)
            {
                std::vector<uint64_t> row_counts(kExperts, 0u);
                const size_t base = static_cast<size_t>(l) * static_cast<size_t>(kExperts);
                for (int e = 0; e < kExperts; ++e)
                    row_counts[static_cast<size_t>(e)] = static_cast<uint64_t>(train_counts[base + static_cast<size_t>(e)]);
                hist.mergeLayerCounts(l, row_counts.data(), kExperts, /*count_window_tokens=*/false);
            }
            MoERoutedExpertStartupSeedingConfig export_cfg;
            export_cfg.export_prior_path = prior_path.string();
            export_cfg.export_domain_name = domain_names[static_cast<size_t>(d)];
            export_cfg.export_domain_weight = 1.0;
            const auto obs = exportMoERoutedExpertRoutingPriorFromHistogram(
                hist, calib_base_plan, export_cfg, kLayers);
            EXPECT_EQ(obs.total_activations, static_cast<uint64_t>(kLayers * 4000));
            EXPECT_EQ(obs.layers_with_counts, static_cast<size_t>(kLayers));
        }

        // Also build a single-domain prior (prose only) to prove multi-domain beats single-domain OOS!
        const auto single_prior_path = tmp.dir / "single_prose.moe-routing-prior.json";
        {
            const auto full_prior = loadMoERoutedExpertRoutingPrior(prior_path.string());
            ASSERT_EQ(full_prior.domains.size(), static_cast<size_t>(kDomains));
            upsertMoERoutedExpertRoutingPriorDomain(
                single_prior_path.string(), 0, kLayers, kExperts, full_prior.domains[0]);
        }

        // Step 2: Generate strictly HELD-OUT out-of-sample evaluation draws (independent seeds!).
        std::vector<std::vector<double>> oos_counts;
        oos_counts.reserve(kDomains);
        for (int d = 0; d < kDomains; ++d)
        {
            oos_counts.push_back(sampleRoutingCounts(
                true_probs[static_cast<size_t>(d)], kLayers, kExperts,
                /*samples_per_layer=*/2500, /*seed=*/90000u + static_cast<uint64_t>(d)));
        }

        // Step 3: Sweep C = 50, 128, 192 (matching Track 72B capacity ladder!) on GPU+CPU and GPU+GPU.
        for (const int cap : {50, 128, 192})
        {
            const auto meta = makeMetadata(0, kLayers, kLayers, kExperts);
            const std::vector<int> caps(kLayers, cap);

            auto unseeded_plan = makeTwoTierOverlayPlan(
                false, RoutedExpertResidencyPolicy::StaticById, 0, caps, kExperts);
            const auto unseeded = MoERoutedExpertPlacementPlanner::plan(unseeded_plan, meta).planned_plan;

            auto union_plan = makeTwoTierOverlayPlan(
                false, RoutedExpertResidencyPolicy::StaticById, 0, caps, kExperts);
            MoERoutedExpertStartupSeedingConfig union_cfg{
                .mode = MoERoutedExpertStartupSeedingMode::BalancedDomainUnion,
                .prior_path = prior_path.string(),
            };
            ASSERT_TRUE(applyMoERoutedExpertStartupSeeding(union_plan, meta, "", union_cfg).applied);
            const auto union_frozen = MoERoutedExpertPlacementPlanner::plan(union_plan, meta).planned_plan;

            auto single_plan = makeTwoTierOverlayPlan(
                false, RoutedExpertResidencyPolicy::StaticById, 0, caps, kExperts);
            MoERoutedExpertStartupSeedingConfig single_cfg{
                .mode = MoERoutedExpertStartupSeedingMode::PooledWeightedMixture,
                .prior_path = single_prior_path.string(),
            };
            ASSERT_TRUE(applyMoERoutedExpertStartupSeeding(single_plan, meta, "", single_cfg).applied);
            const auto single_frozen = MoERoutedExpertPlacementPlanner::plan(single_plan, meta).planned_plan;

            double mean_unseeded = 0.0;
            double mean_union = 0.0;
            double worst_single = 1.0;
            double worst_union = 1.0;

            for (int d = 0; d < kDomains; ++d)
            {
                DecodeExpertHistogram oos_hist(DecodeExpertHistogramConfig{
                    .num_layers = kLayers,
                    .num_experts = kExperts,
                    .top_k = 8,
                    .window_size = 1024,
                    .token_boundary_layer_idx = kLayers - 1,
                    .placement_ownership = calib_owner_map,
                });
                for (int l = 0; l < kLayers; ++l)
                {
                    std::vector<uint64_t> row_counts(kExperts, 0u);
                    const size_t base = static_cast<size_t>(l) * static_cast<size_t>(kExperts);
                    for (int e = 0; e < kExperts; ++e)
                        row_counts[static_cast<size_t>(e)] = static_cast<uint64_t>(oos_counts[static_cast<size_t>(d)][base + static_cast<size_t>(e)]);
                    oos_hist.mergeLayerCounts(l, row_counts.data(), kExperts, /*count_window_tokens=*/false);
                }

                const auto h_base = computeObservedTierZeroHitRate(oos_hist, unseeded, kLayers);
                const auto h_union = computeObservedTierZeroHitRate(oos_hist, union_frozen, kLayers);
                const auto h_single = computeObservedTierZeroHitRate(oos_hist, single_frozen, kLayers);

                mean_unseeded += h_base.hit_rate / static_cast<double>(kDomains);
                mean_union += h_union.hit_rate / static_cast<double>(kDomains);
                worst_single = std::min(worst_single, h_single.hit_rate);
                worst_union = std::min(worst_union, h_union.hit_rate);
            }

            EXPECT_GT(mean_union, mean_unseeded + 0.15)
                << "BalancedDomainUnion must deliver large OOS hit-rate gain at C=" << cap;
            EXPECT_GT(worst_union, worst_single + 0.05)
                << "BalancedDomainUnion must strictly beat single-domain seeding on worst held-out domain at C=" << cap;
        }
    }

    TEST(Test__MoERoutedExpertStartupSeedingReplay, PeriodicExportIntervalValidationAndScheduleContract)
    {
        // Default interval (0.0) is valid without export_prior_path.
        {
            MoERoutedExpertStartupSeedingConfig cfg;
            EXPECT_TRUE(validateMoERoutedExpertStartupSeedingConfig(
                            cfg, MoERebalanceRuntimeMode::Off)
                            .empty());
        }
        // Positive interval without export_prior_path is rejected.
        {
            MoERoutedExpertStartupSeedingConfig cfg;
            cfg.export_interval_seconds = 60.0;
            const auto errs = validateMoERoutedExpertStartupSeedingConfig(
                cfg, MoERebalanceRuntimeMode::Dynamic);
            EXPECT_FALSE(errs.empty());
        }
        // Negative or non-finite interval is rejected.
        for (const double bad : {-1.0, std::numeric_limits<double>::quiet_NaN(),
                                 std::numeric_limits<double>::infinity()})
        {
            MoERoutedExpertStartupSeedingConfig cfg;
            cfg.export_prior_path = "/tmp/prior.json";
            cfg.export_domain_name = "serve";
            cfg.export_interval_seconds = bad;
            const auto errs = validateMoERoutedExpertStartupSeedingConfig(
                cfg, MoERebalanceRuntimeMode::Dynamic);
            EXPECT_FALSE(errs.empty());
        }
        // Positive finite interval with export path + domain + Dynamic is valid.
        {
            MoERoutedExpertStartupSeedingConfig cfg;
            cfg.export_prior_path = "/tmp/prior.json";
            cfg.export_domain_name = "serve";
            cfg.export_interval_seconds = 300.0;
            EXPECT_TRUE(validateMoERoutedExpertStartupSeedingConfig(
                            cfg, MoERebalanceRuntimeMode::Dynamic)
                            .empty());
        }

        // Pure schedule predicate: disabled at 0, respects interval, skips unchanged activations.
        EXPECT_FALSE(moeRoutedExpertPeriodicExportDue(0.0, 999.0, 100, 0));
        EXPECT_FALSE(moeRoutedExpertPeriodicExportDue(60.0, 59.9, 100, 0));
        EXPECT_FALSE(moeRoutedExpertPeriodicExportDue(60.0, 60.0, 0, 0));
        EXPECT_FALSE(moeRoutedExpertPeriodicExportDue(60.0, 120.0, 100, 100));
        EXPECT_TRUE(moeRoutedExpertPeriodicExportDue(60.0, 60.0, 100, 0));
        EXPECT_TRUE(moeRoutedExpertPeriodicExportDue(60.0, 61.5, 250, 100));
    }

    TEST(Test__MoERoutedExpertStartupSeedingReplay, PeriodicExportAtomicallyUpdatesPriorAcrossIntervals)
    {
        constexpr int kLayers = 2;
        constexpr int kExperts = 8;
        const auto tmp_dir = std::filesystem::temp_directory_path() /
                             ("llaminar_periodic_prior_test_" + std::to_string(::getpid()));
        std::filesystem::create_directories(tmp_dir);
        const auto prior_path = tmp_dir / "learned.json";

        const auto plan = MoERoutedExpertPlacementPlanner::plan(
            makeTwoTierOverlayPlan(false, RoutedExpertResidencyPolicy::StaticById, 0, {4, 4}, kExperts),
            makeMetadata(0, kLayers, kLayers, kExperts)).planned_plan;
        const auto owner_map =
            std::make_shared<MoEExpertOwnerMap>(MoEExpertOwnerMap::build(plan));

        DecodeExpertHistogram hist(DecodeExpertHistogramConfig{
            .num_layers = kLayers,
            .num_experts = kExperts,
            .top_k = 2,
            .window_size = 64,
            .token_boundary_layer_idx = kLayers - 1,
            .placement_ownership = owner_map,
        });
        MoERoutedExpertStartupSeedingConfig cfg{
            .mode = MoERoutedExpertStartupSeedingMode::BalancedDomainUnion,
            .export_prior_path = prior_path.string(),
            .export_domain_name = "live-serve",
            .export_domain_weight = 1.0,
            .export_interval_seconds = 60.0,
        };

        // Interval 1: observe counts and export.
        std::vector<uint64_t> counts1 = {10, 2, 0, 0, 5, 1, 0, 0};
        hist.mergeLayerCounts(0, counts1.data(), kExperts, false);
        hist.mergeLayerCounts(1, counts1.data(), kExperts, false);
        const auto sum1 = exportMoERoutedExpertRoutingPriorFromHistogram(hist, plan, cfg, kLayers);
        EXPECT_EQ(sum1.total_activations, 36u);
        const auto loaded1 = loadMoERoutedExpertRoutingPrior(prior_path.string());
        ASSERT_EQ(loaded1.domains.size(), 1u);
        EXPECT_DOUBLE_EQ(loaded1.domains[0].layer_expert_scores[0], 10.0);

        // Interval 2: more activations arrive; periodic upsert atomically updates same domain.
        std::vector<uint64_t> counts2 = {0, 0, 0, 0, 20, 0, 0, 0};
        hist.mergeLayerCounts(0, counts2.data(), kExperts, false);
        const auto sum2 = exportMoERoutedExpertRoutingPriorFromHistogram(hist, plan, cfg, kLayers);
        EXPECT_EQ(sum2.total_activations, 56u);
        const auto loaded2 = loadMoERoutedExpertRoutingPrior(prior_path.string());
        ASSERT_EQ(loaded2.domains.size(), 1u);
        EXPECT_DOUBLE_EQ(loaded2.domains[0].layer_expert_scores[0], 10.0);
        EXPECT_DOUBLE_EQ(loaded2.domains[0].layer_expert_scores[4], 25.0);

        std::filesystem::remove_all(tmp_dir);
    }

} // namespace llaminar2::test

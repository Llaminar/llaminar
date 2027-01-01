/**
 * @file Test__ModelParityDefinition.cpp
 * @brief Device-free contracts for canonical model-parity matrix expansion.
 *
 * These tests prove that a model/topology declaration expands into the exact
 * standard matrix and that every generated policy reaches the production
 * configuration without parsing its GoogleTest name.  They intentionally load
 * no model and touch no accelerator; real-weight campaigns certify execution.
 * Domain checks use production normalization and the public CLI round trip so
 * matching test names cannot hide contradictory dense/routed declarations.
 * Phase-specific numerical allowances must survive expansion without changing
 * the ordinary decode or recursively conditioned MTP logit budgets.
 * Observed GPU pipeline policy siblings retain physical ownership while their
 * full15/static placement/export contracts remain distinct from old evidence.
 * Setup-only diagnostic requests must freeze exact capture keys without
 * inventing reference tensors or changing numerical comparison obligations.
 */

#include "integration/parity/ModelParityDefinition.h"
#include "integration/parity/ProductionParityModelPath.h"
#include "integration/parity/qwen4exp/Qwen4ExpModelParityDefinitions.h"
#include "integration/parity/qwen4exp/Qwen4ExpObservedPipelineCases.h"
#include "integration/parity/qwen4exp/Qwen4ExpObservedPipelineTerminalEvidence.h"
#include "execution/qwen4exp/FixedHeadPipelineTerminalEvidence.h"
#include "config/OrchestrationConfigParser.h"

#include "config/OrchestrationConfig.h"
#include "kernels/common/SamplingMath.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include "execution/moe/DeviceMoERebalancePolicyShared.h"

namespace llaminar2::test::parity
{
    namespace
    {
        /** @return Minimal valid real-model identity for generator tests. */
        ModelParityModelDefinition makeModelDefinition(int maximum_mtp_depth = 0)
        {
            return ModelParityModelDefinition{
                .test_id = "QwenTest",
                .model_path = "/models/qwen-test.gguf",
                .reference_directory = "/references/qwen-test",
                .prompt = "typed parity",
                .token_ids = {1, 2, 3},
                .decode_steps = 5,
                .max_seq_len = 8192,
                .transformer_layers = 24,
                .attention_heads = 14,
                .kv_heads = 2,
                .maximum_mtp_draft_depth = maximum_mtp_depth,
                .prefix_state = ModelParityPrefixState::AttentionKV,
            };
        }

        /** @return Minimal single-CUDA topology with no ExpertOverlay. */
        ModelParityTopologyDefinition makeSingleDeviceTopology()
        {
            return ModelParityTopologyDefinition{
                .test_id = "CUDA0",
                .kind = ModelParityTopologyKind::SingleDevice,
                .participants = {
                    ModelParityParticipant{
                        .address = GlobalDeviceAddress::cuda(0),
                        .world_rank = 0,
                    },
                },
            };
        }

        /** @return Enabled immutable blueprint sufficient for policy projection. */
        std::shared_ptr<const MoERoutedExpertPlacementPlan> makeOverlayPlan()
        {
            auto plan = std::make_shared<MoERoutedExpertPlacementPlan>();
            plan->enabled = true;
            plan->topology = RoutedExpertPlacementTopology::TieredOverlay;
            plan->residency_policy = RoutedExpertResidencyPolicy::StaticById;
            plan->owner_order = RoutedExpertOwnerOrder::Ordinal;
            return plan;
        }

        /** @return Overlay plan with one explicitly typed continuation domain. */
        std::shared_ptr<const MoERoutedExpertPlacementPlan>
        makeContinuationOverlayPlan(
            std::vector<GlobalDeviceAddress> participants)
        {
            auto plan = std::make_shared<MoERoutedExpertPlacementPlan>();
            plan->enabled = true;
            plan->topology = RoutedExpertPlacementTopology::TieredOverlay;
            plan->residency_policy = RoutedExpertResidencyPolicy::StaticById;
            plan->owner_order = RoutedExpertOwnerOrder::Ordinal;
            plan->continuation_domain = "continuation";
            RoutedExpertDomain continuation;
            continuation.name = plan->continuation_domain;
            continuation.participants = std::move(participants);
            plan->domains.push_back(std::move(continuation));
            return plan;
        }

        /**
         * @return Two-rank heterogeneous ExpertOverlay topology.
         *
         * Rank zero deliberately owns two CUDA participants while rank one
         * owns four ROCm participants.  This catches accidental rank inference
         * from participant order or a presumed one-device-per-rank topology.
         */
        ModelParityTopologyDefinition makeOverlayTopology()
        {
            return ModelParityTopologyDefinition{
                .test_id = "CUDA2_ROCm4_NodeOverlay",
                .kind = ModelParityTopologyKind::NodeMultiDomain,
                .participants = {
                    {GlobalDeviceAddress::cuda(0), 0},
                    {GlobalDeviceAddress::cuda(1), 0},
                    {GlobalDeviceAddress::rocm(0), 1},
                    {GlobalDeviceAddress::rocm(1), 1},
                    {GlobalDeviceAddress::rocm(2), 1},
                    {GlobalDeviceAddress::rocm(3), 1},
                },
                .collective = Collective::HETEROGENEOUS,
                .mpi_ranks = 2,
                .expert_overlay_plan = makeOverlayPlan(),
            };
        }

        /** @return Definition with deterministic threshold/config sentinels. */
        ModelParityDefinition makeDefinition(
            ModelParityTopologyDefinition topology,
            int maximum_mtp_depth = 0)
        {
            ModelParityDefinition definition;
            definition.model = makeModelDefinition(maximum_mtp_depth);
            definition.topology = std::move(topology);
            definition.thresholds.cosine_threshold = 0.9999f;
            definition.thresholds.decode_cosine_threshold = 0.999f;
            MoERebalanceRuntimeConfig dynamic_policy;
            dynamic_policy.window_size = 17;
            dynamic_policy.migration_transfer_slots = 3;
            dynamic_policy.device_maintenance_slack_tokens = 0;
            dynamic_policy
                .device_min_maintenance_period_tokens =
                    maximum_mtp_depth >=
                            kModelParityRequiredMaximumMTPDepth
                        ? kModelParityRequiredMaximumMTPDepth + 1
                        : 1;
            dynamic_policy
                .device_initial_maintenance_period_tokens = 1;
            definition.dynamic_rebalance = {
                .economic_movement = dynamic_policy,
                .economic_movement_and_observed_speedup = dynamic_policy,
            };
            return definition;
        }

        /** @return Canonical case matching an exact typed policy tuple. */
        const ModelParityCase &findCase(
            const std::vector<ModelParityCase> &cases,
            RoutedExpertOwnerOrder owner_order,
            ModelParityExpertMovement movement,
            ModelParityMTP mtp)
        {
            const auto found = std::find_if(
                cases.begin(), cases.end(),
                [&](const ModelParityCase &test_case)
                {
                    return test_case.expert_overlay.has_value() &&
                           test_case.expert_overlay->owner_order == owner_order &&
                           test_case.expert_overlay->movement == movement &&
                           test_case.mtp == mtp;
                });
            EXPECT_NE(found, cases.end());
            return *found;
        }

        /**
         * @brief Device-free access to the parity graph inventory policy.
         *
         * The production fixture normally evaluates this policy during runner
         * construction.  The probe deliberately does not invoke fixture setup,
         * load a model, or create a backend context.
         */
        class SnapshotInventoryProbe final : public ParityTestBase
        {
        public:
            void TestBody() override
            {
            }

            std::string getBackendName() override
            {
                return "InventoryProbe";
            }

            void configure(
                const std::filesystem::path &reference_directory,
                ParitySnapshotCaptureInventory inventory)
            {
                config_.snapshot_dir = reference_directory.string();
                config_.graph_snapshot_policy.enabled = true;
                config_.graph_snapshot_policy.capture_inventory = inventory;
                config_.graph_snapshot_policy
                    .prefill_snapshot_capture_filter = {"LM_HEAD"};
            }

            std::vector<std::string> captureFilter() const
            {
                return paritySnapshotSetupCaptureFilter();
            }

            /** Freeze through the same pre-initialization gate as runner setup. */
            void freezeCaptureRequest(bool snapshots_enabled = true) const
            {
                freezeParityDiagnosticSnapshotKeys(snapshots_enabled);
            }

            /** Disable the typed diagnostic graph policy for admission tests. */
            void disableSnapshots()
            {
                config_.graph_snapshot_policy.enabled = false;
            }

            /** @return Numerical obligations; diagnostic requests must not add any. */
            std::vector<std::string> requiredKeys() const
            {
                return config_.graph_snapshot_policy.required_prefill_snapshot_keys;
            }

            /** Declare stages whose oracle values require live collectives. */
            void requirePostCollectiveSnapshots(
                std::vector<std::string> semantic_stages)
            {
                config_.collective_evidence_source =
                    ParityCollectiveEvidenceSource::PostCollectiveSnapshot;
                config_.allreduce_stages = std::move(semantic_stages);
            }
        };

        /** @brief Unique temporary reference directory removed at scope exit. */
        class ScopedReferenceDirectory final
        {
        public:
            ScopedReferenceDirectory()
                : path_(
                      std::filesystem::temp_directory_path() /
                      ("llaminar_parity_inventory_" +
                       std::to_string(
                           std::chrono::steady_clock::now()
                               .time_since_epoch()
                               .count())))
            {
                std::filesystem::create_directories(path_);
            }

            ~ScopedReferenceDirectory()
            {
                std::error_code ignored;
                std::filesystem::remove_all(path_, ignored);
            }

            const std::filesystem::path &path() const
            {
                return path_;
            }

            void add(const std::string &filename) const
            {
                std::ofstream output(path_ / filename, std::ios::binary);
                ASSERT_TRUE(output.is_open());
                output.put('\0');
                ASSERT_TRUE(output.good());
            }

        private:
            std::filesystem::path path_;
        };

        /** @brief Restore one process environment variable at scope exit. */
        class ScopedEnvironmentVariable final
        {
        public:
            /**
             * @brief Install or remove an environment value for one test.
             * @param name Environment variable name.
             * @param value Replacement value, or nullopt to remove it.
             */
            ScopedEnvironmentVariable(
                std::string name,
                std::optional<std::string> value)
                : name_(std::move(name))
            {
                if (const char *previous = std::getenv(name_.c_str()))
                    previous_ = previous;
                if (value.has_value())
                {
                    if (setenv(name_.c_str(), value->c_str(), 1) != 0)
                    {
                        throw std::runtime_error(
                            "failed to install unit-test environment variable " +
                            name_);
                    }
                }
                else
                {
                    if (unsetenv(name_.c_str()) != 0)
                    {
                        throw std::runtime_error(
                            "failed to remove unit-test environment variable " +
                            name_);
                    }
                }
            }

            /** Restore the exact environment state observed on construction. */
            ~ScopedEnvironmentVariable()
            {
                if (previous_.has_value())
                    static_cast<void>(
                        setenv(name_.c_str(), previous_->c_str(), 1));
                else
                    static_cast<void>(unsetenv(name_.c_str()));
            }

            ScopedEnvironmentVariable(
                const ScopedEnvironmentVariable &) = delete;
            ScopedEnvironmentVariable &operator=(
                const ScopedEnvironmentVariable &) = delete;

        private:
            std::string name_;                    ///< Variable being guarded.
            std::optional<std::string> previous_; ///< Original optional value.
        };
    } // namespace

    /** @brief Shared execution/admission geometry rejects unusable requests. */
    TEST(ModelParityDefinition, PartialPrefixPlanOwnsSeedAndSuffixGeometry)
    {
        for (const std::size_t prompt : {1u, 9u, 17u, 4096u, 8192u})
        {
            const ProductionParityPrefixRestorePlan plan(prompt);
            EXPECT_EQ(plan.seedTokens(), prompt);
            EXPECT_EQ(plan.suffixTokens(), 1);
            EXPECT_EQ(plan.extendedTokens(), prompt + 1u);
            EXPECT_EQ(plan.routedRows(), prompt + 1u);
        }
        EXPECT_THROW(ProductionParityPrefixRestorePlan{0u}, std::invalid_argument);
        EXPECT_THROW(
            ProductionParityPrefixRestorePlan{static_cast<std::size_t>(std::numeric_limits<int>::max())},
            std::invalid_argument);
        EXPECT_THROW(
            ProductionParityPrefixRestorePlan{std::numeric_limits<std::size_t>::max()},
            std::invalid_argument);
        constexpr ProductionParityPrefixRestorePlan largest{
            static_cast<std::size_t>(std::numeric_limits<int>::max()) - 1u};
        EXPECT_EQ(largest.extendedTokens(), std::numeric_limits<int>::max());
    }

    TEST(ModelParityDefinition, ProcessCampaignRejectsMissingTmpfsAuthority)
    {
        ScopedEnvironmentVariable process_campaign(
            std::string(kProductionParityProcessCampaignEnvironment),
            std::string("1"));
        ScopedEnvironmentVariable no_ramdisk(
            std::string(kProductionParityModelRamdiskEnvironment),
            std::nullopt);

        try
        {
            static_cast<void>(productionParityResolvedModelPath(
                "/models/must-not-be-opened.gguf"));
            FAIL() << "A process campaign used its source GGUF without tmpfs";
        }
        catch (const std::runtime_error &error)
        {
            EXPECT_NE(
                std::string(error.what()).find(
                    "bypassed authenticated tmpfs model staging"),
                std::string::npos);
        }
    }

    /**
     * @brief MTP movement proof must retain every sidecar route projection.
     *
     * The executor filters each named stage output independently. This test
     * prevents a numerical `MTP0_MOE_EXPERT_OUTPUT` key from being mistaken
     * for implicit capture of the placement banks and domain assignment.
     */
    TEST(ModelParitySnapshotInventory,
         ExpertOverlayMTPIncludesPinnedSidecarRouteEvidence)
    {
        EXPECT_THROW(
            static_cast<void>(
                modelParityExpertOverlayRouteSnapshotInventory(
                    /*main_layer_count=*/0,
                    ModelParityMTP::Off)),
            std::invalid_argument);

        const auto without_mtp =
            modelParityExpertOverlayRouteSnapshotInventory(
                /*main_layer_count=*/2,
                ModelParityMTP::Off);
        const auto with_mtp =
            modelParityExpertOverlayRouteSnapshotInventory(
                /*main_layer_count=*/2,
                ModelParityMTP::Depth1);

        EXPECT_EQ(without_mtp.main_model.size(), 16u);
        EXPECT_TRUE(without_mtp.mtp_sidecar.empty());
        EXPECT_EQ(with_mtp.main_model.size(), 16u);
        EXPECT_EQ(with_mtp.mtp_sidecar.size(), 8u);
        for (const std::string_view suffix : {
                 "MOE_DOMAIN_ROUTE_PARTICIPANT_IDS",
                 "MOE_RUNTIME_ROUTE_WEIGHTS",
                 "MOE_ROUTE_CONTRIBUTIONS",
                 "MOE_OVERLAY_ROUTE_PARTICIPANTS_BANK0",
                 "MOE_OVERLAY_ROUTE_BANK0_EPOCH",
                 "MOE_OVERLAY_ROUTE_PARTICIPANTS_BANK1",
                 "MOE_OVERLAY_ROUTE_BANK1_EPOCH",
                 "MOE_OVERLAY_ROUTE_SELECTED_BANK",
             })
        {
            EXPECT_NE(
                std::find(
                    with_mtp.mtp_sidecar.begin(),
                    with_mtp.mtp_sidecar.end(),
                    "MTP0_" + std::string(suffix)),
                with_mtp.mtp_sidecar.end())
                << suffix;
        }
    }

    TEST(ModelParityDefinition, FocusedDiagnosticMayUseExplicitModelPath)
    {
        ScopedEnvironmentVariable no_process_campaign(
            std::string(kProductionParityProcessCampaignEnvironment),
            std::nullopt);
        ScopedEnvironmentVariable no_ramdisk(
            std::string(kProductionParityModelRamdiskEnvironment),
            std::nullopt);
        const std::string configured = "/models/focused-diagnostic.gguf";

        EXPECT_EQ(productionParityResolvedModelPath(configured), configured);
    }

    /** @brief Distinct mount paths must authenticate by file identity, not text. */
    TEST(ModelParityDefinition, ModelManifestAcceptsSameFileThroughAnotherFilesystemAlias)
    {
        ScopedReferenceDirectory declared;
        ScopedReferenceDirectory alias;
        ScopedReferenceDirectory staged;
        declared.add("declared.gguf");
        staged.add("declared.gguf");
        const auto declared_path = declared.path() / "declared.gguf";
        const auto alias_path = alias.path() / "alias.gguf";
        // Hard links reproduce the distinct canonical names but identical
        // device/inode pair produced by two Docker bind mounts, without sudo.
        std::filesystem::create_hard_link(declared_path, alias_path);
        ASSERT_NE(std::filesystem::canonical(declared_path),
                  std::filesystem::canonical(alias_path));
        ASSERT_TRUE(std::filesystem::equivalent(declared_path, alias_path));
        ScopedEnvironmentVariable manifest(
            std::string(kProductionParityDeclaredModelsEnvironment), declared_path.string());
        ScopedEnvironmentVariable ramdisk(
            std::string(kProductionParityModelRamdiskEnvironment), staged.path().string());
        const auto expected = (staged.path() / "declared.gguf").string();
        EXPECT_EQ(productionParityResolvedModelPath(alias_path.string()), expected);
        EXPECT_EQ(productionParityResolvedModelPath(expected), expected);
    }

    /** @brief Same name/size/content is not authority to select another source. */
    TEST(ModelParityDefinition, ModelManifestRejectsDistinctSameNamedFileAndMissingStagedCopy)
    {
        ScopedReferenceDirectory declared;
        ScopedReferenceDirectory impostor;
        ScopedReferenceDirectory staged;
        declared.add("model.gguf");
        impostor.add("model.gguf");
        staged.add("model.gguf");
        const auto declared_path = declared.path() / "model.gguf";
        ScopedEnvironmentVariable manifest(
            std::string(kProductionParityDeclaredModelsEnvironment), declared_path.string());
        ScopedEnvironmentVariable ramdisk(
            std::string(kProductionParityModelRamdiskEnvironment), staged.path().string());
        EXPECT_THROW(productionParityResolvedModelPath(
                         (impostor.path() / "model.gguf").string()), std::runtime_error);
        std::filesystem::remove(staged.path() / "model.gguf");
        EXPECT_THROW(productionParityResolvedModelPath(declared_path.string()), std::runtime_error);
    }

    TEST(ModelParityDefinition, SnapshotInventoryDefaultsToAuthenticatedCheckpoints)
    {
        ScopedEnvironmentVariable request(
            "LLAMINAR_PARITY_CAPTURE_SNAPSHOT_KEYS", std::nullopt);
        ScopedReferenceDirectory reference;
        reference.add("EMBEDDING.npy");
        reference.add("decode_step3_MTP2_FINAL_NORM.npy");
        reference.add("decode_step_bad.npy");
        reference.add("untrusted_scratch.txt");

        SnapshotInventoryProbe probe;
        probe.configure(
            reference.path(),
            ParitySnapshotCaptureInventory::AuthenticatedReferenceCheckpoints);

        EXPECT_EQ(
            probe.captureFilter(),
            (std::vector<std::string>{
                "EMBEDDING",
                "LM_HEAD",
                "MTP0_FINAL_NORM",
                "MTP2_FINAL_NORM",
            }));
    }

    TEST(ModelParityDefinition, EveryPublishedOutputIsAnExplicitEmptyFilter)
    {
        ScopedEnvironmentVariable request(
            "LLAMINAR_PARITY_CAPTURE_SNAPSHOT_KEYS", std::nullopt);
        SnapshotInventoryProbe probe;
        probe.configure(
            "/reference-pack-is-deliberately-not-read",
            ParitySnapshotCaptureInventory::EveryPublishedOutput);

        EXPECT_TRUE(probe.captureFilter().empty());
    }

    TEST(ModelParityDefinition, PostCollectiveEvidenceInstallsCompletedGraphKeys)
    {
        ScopedEnvironmentVariable request(
            "LLAMINAR_PARITY_CAPTURE_SNAPSHOT_KEYS", std::nullopt);
        ScopedReferenceDirectory reference;
        reference.add("layer0_ATTENTION_OUTPUT.npy");
        reference.add("layer0_FFN_NORM.npy");
        reference.add("layer0_MOE_EXPERT_OUTPUT.npy");

        SnapshotInventoryProbe probe;
        probe.configure(
            reference.path(),
            ParitySnapshotCaptureInventory::AuthenticatedReferenceCheckpoints);
        probe.requirePostCollectiveSnapshots(
            {"ATTENTION_OUTPUT", "MOE_EXPERT_OUTPUT"});

        const auto filter = probe.captureFilter();
        EXPECT_NE(
            std::find(
                filter.begin(), filter.end(),
                "layer0_ATTENTION_OUTPUT_ALLREDUCED"),
            filter.end());
        EXPECT_NE(
            std::find(
                filter.begin(), filter.end(),
                "layer0_MOE_EXPERT_OUTPUT_ALLREDUCED"),
            filter.end());
        EXPECT_EQ(
            std::find(
                filter.begin(), filter.end(),
                "layer0_FFN_NORM_ALLREDUCED"),
            filter.end());
    }

    TEST(ModelParityDefinition, DiagnosticCaptureKeysExtendSetupInventory)
    {
        ScopedEnvironmentVariable request(
            "LLAMINAR_PARITY_CAPTURE_SNAPSHOT_KEYS",
            " layer0_HC_ATTN_WRITE_LOGITS,layer0_HC_FFN_BRANCH_NORM,"
            "layer0_HC_ATTN_WRITE_LOGITS,LM_HEAD ");
        ScopedReferenceDirectory reference;
        reference.add("EMBEDDING.npy");
        SnapshotInventoryProbe probe;
        probe.configure(
            reference.path(),
            ParitySnapshotCaptureInventory::AuthenticatedReferenceCheckpoints);

        EXPECT_EQ(probe.captureFilter(), (std::vector<std::string>{
            "EMBEDDING", "LM_HEAD", "layer0_HC_ATTN_WRITE_LOGITS",
            "layer0_HC_FFN_BRANCH_NORM"}));
        EXPECT_TRUE(probe.requiredKeys().empty());
        EXPECT_FALSE(std::filesystem::exists(
            reference.path() / "layer0_HC_FFN_BRANCH_NORM.npy"));
    }

    TEST(ModelParityDefinition, DiagnosticCaptureKeysFreezeBeforeInitialization)
    {
        ScopedEnvironmentVariable request(
            "LLAMINAR_PARITY_CAPTURE_SNAPSHOT_KEYS", "layer0_HC_ATTN_WRITE_LOGITS");
        ScopedReferenceDirectory reference;
        reference.add("EMBEDDING.npy");
        SnapshotInventoryProbe probe;
        probe.configure(
            reference.path(),
            ParitySnapshotCaptureInventory::AuthenticatedReferenceCheckpoints);
        probe.freezeCaptureRequest();
        {
            ScopedEnvironmentVariable later_request(
                "LLAMINAR_PARITY_CAPTURE_SNAPSHOT_KEYS", "layer0_HC_FFN_BRANCH_NORM");
            const auto filter = probe.captureFilter();
            EXPECT_EQ(filter, (std::vector<std::string>{
                "EMBEDDING", "LM_HEAD", "layer0_HC_ATTN_WRITE_LOGITS"}));
            EXPECT_EQ(probe.captureFilter(), filter);
        }
    }

    TEST(ModelParityDefinition, DiagnosticCaptureKeysFreezeEmptyRequest)
    {
        ScopedEnvironmentVariable request(
            "LLAMINAR_PARITY_CAPTURE_SNAPSHOT_KEYS", std::nullopt);
        ScopedReferenceDirectory reference;
        reference.add("EMBEDDING.npy");
        SnapshotInventoryProbe probe;
        probe.configure(
            reference.path(),
            ParitySnapshotCaptureInventory::AuthenticatedReferenceCheckpoints);
        probe.freezeCaptureRequest();
        ScopedEnvironmentVariable later_request(
            "LLAMINAR_PARITY_CAPTURE_SNAPSHOT_KEYS", "layer0_HC_FFN_BRANCH_NORM");
        EXPECT_EQ(probe.captureFilter(), (std::vector<std::string>{
            "EMBEDDING", "LM_HEAD"}));
    }

    TEST(ModelParityDefinition, DiagnosticCaptureKeysRejectMalformedRequests)
    {
        for (const auto *value : {
                 "layer*_HC_FFN_BRANCH_NORM", "layer?_HC_ATTN_WRITE_LOGITS",
                 "layer[0]_HC_FFN_BRANCH_NORM", "layer0_HC_FFN_BRANCH_NORM.npy",
                 "../LM_HEAD", "layer0_HC FFN_BRANCH_NORM", "0_LM_HEAD",
                 " ", ",LM_HEAD", "LM_HEAD,", "LM_HEAD,,EMBEDDING", "LM_HEAD,  "})
        {
            SCOPED_TRACE(value);
            ScopedEnvironmentVariable request(
                "LLAMINAR_PARITY_CAPTURE_SNAPSHOT_KEYS", value);
            SnapshotInventoryProbe probe;
            // Validation must precede both reference access and the explicit
            // all-publications early return; a pattern never selects all nodes.
            probe.configure(
                "/no-reference-pack-needed",
                ParitySnapshotCaptureInventory::EveryPublishedOutput);
            EXPECT_THROW(probe.captureFilter(), std::invalid_argument);
        }
    }
} // namespace llaminar2::test::parity

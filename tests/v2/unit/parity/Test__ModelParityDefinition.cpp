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
#include "integration/parity/qwen2/Qwen2ModelParityDefinitions.h"
#include "integration/parity/qwen3/Qwen3ModelParityDefinitions.h"
#include "integration/parity/qwen35/Qwen35ModelParityDefinitions.h"
#include "integration/parity/qwen35moe/Qwen35MoEModelParityDefinitions.h"
#include "integration/parity/qwen36/Qwen36ModelParityDefinitions.h"
#include "integration/parity/qwen36/Ornith15ModelParityDefinitions.h"
#include "integration/parity/qwen38/Qwen38ModelParityDefinitions.h"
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

    /**
     * @brief A mandatory partial-cache proof is new routed work after decode.
     *
     * The public purge removes the prompt-plus-token entry produced by decode.
     * Its following seed must execute the base prompt again before the final
     * one-row suffix can prove a partial hit. Neither operation is optional or
     * covered by the earlier numerical prefill/decode request.
     */
    TEST(ModelParityDefinition, OrdinaryTrafficIncludesPartialPrefixReseed)
    {
        using namespace qwen35moe;
        const auto prompt = kQwen35MoEParityTokenIds.size();
        const std::array<std::uint64_t, 4> required_forward_rows{
            prompt, // Fresh numerical prefill.
            kQwen35MoEMaximumParityDecodeForwards,
            prompt, // Mandatory seed after the public prefix purge.
            1u,     // Uncached suffix of the required partial restore.
        };
        std::uint64_t actual_request_rows = 0;
        for (const auto rows : required_forward_rows)
            actual_request_rows += rows;
        EXPECT_EQ(qwen35MoEMaximumNumericalParityRoutedRows(), actual_request_rows);
        EXPECT_GT(
            static_cast<std::uint64_t>(kQwen35MoEConvergenceHistogramWindowRows),
            qwen35MoEConvergenceTrainingMaximumRoutedRows() +
                qwen35MoEConvergenceTimingCohortRoutedRows() + actual_request_rows)
            << "Publication overlap, the measured cohort, and the complete prefix proof must fit strictly before another wave";
    }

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

    /** @brief Publication can turn the second training prefill into real work. */
    TEST(ModelParityDefinition, TrainingOverlapIncludesInvalidatedRepeatedPrefixes)
    {
        using namespace qwen35moe;
        std::uint64_t maximum_rows = 0u;
        for (int sample = 0; sample < kQwen35MoEConvergenceTimingDecodeForwards; ++sample)
        {
            maximum_rows += kQwen35MoEConvergenceTimingPromptRows;
            ++maximum_rows; // The sampled prefill boundary itself forwards no row.
        }
        EXPECT_EQ(maximum_rows, 36u);
        EXPECT_EQ(qwen35MoEConvergenceTrainingMaximumRoutedRows(), maximum_rows);
        EXPECT_EQ(
            kQwen35MoEConvergenceHistogramWindowRows,
            maximum_rows + qwen35MoEConvergenceProtectedRoutedRows() + 1u);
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

    TEST(ModelParityDefinition, DiagnosticCaptureKeysRejectDisabledSnapshots)
    {
        ScopedEnvironmentVariable request(
            "LLAMINAR_PARITY_CAPTURE_SNAPSHOT_KEYS", "layer0_HC_FFN_BRANCH_NORM");
        SnapshotInventoryProbe probe;
        probe.configure(
            "/no-reference-pack-needed",
            ParitySnapshotCaptureInventory::AuthenticatedReferenceCheckpoints);
        probe.disableSnapshots();
        try
        {
            static_cast<void>(probe.captureFilter());
            FAIL() << "explicit capture request accepted with disabled snapshot policy";
        }
        catch (const std::invalid_argument &error)
        {
            EXPECT_NE(std::string(error.what()).find(
                "requires enabled diagnostic snapshot capture"), std::string::npos);
        }
        // The orchestration setup mode independently rejects a lean-only
        // initialization even when the fixture's diagnostic policy is enabled.
        SnapshotInventoryProbe setup_probe;
        setup_probe.configure(
            "/no-reference-pack-needed",
            ParitySnapshotCaptureInventory::AuthenticatedReferenceCheckpoints);
        setup_probe.freezeCaptureRequest();
        EXPECT_THROW(setup_probe.freezeCaptureRequest(false), std::invalid_argument);

        ScopedEnvironmentVariable no_request(
            "LLAMINAR_PARITY_CAPTURE_SNAPSHOT_KEYS", std::nullopt);
        SnapshotInventoryProbe default_probe;
        default_probe.configure(
            "/no-reference-pack-needed",
            ParitySnapshotCaptureInventory::AuthenticatedReferenceCheckpoints);
        default_probe.disableSnapshots();
        EXPECT_TRUE(default_probe.captureFilter().empty());
        EXPECT_NO_THROW(default_probe.freezeCaptureRequest(false));
    }

    TEST(ModelParityDefinition, DenseQwen36DeclaresExactOptimizedMTPCheckpointSurface)
    {
        const auto definition = qwen36::qwen36DenseParityDefinition(
            qwen36::qwen36SingleDeviceTopology(
                "ROCm0", GlobalDeviceAddress::rocm(0)),
            "/references/qwen36-dense-rocm");

        const auto &surface = definition.model.mtp_checkpoint_surface;
        EXPECT_EQ(
            surface.size(),
            qwen36::kQwen36DenseMTPModelStageSuffixes.size() + 1u);
        EXPECT_EQ(surface.front(), "TERMINAL_HIDDEN_ROW_SELECT");
        EXPECT_EQ(
            std::find(surface.begin(), surface.end(), "FFN_SWIGLU"),
            surface.end())
            << "the optimized dense graph must not manufacture a fused-away "
               "temporary merely for parity";
        EXPECT_NE(
            std::find(surface.begin(), surface.end(), "FFN_DOWN"),
            surface.end());

        const std::set<std::string> unique_surface(
            surface.begin(), surface.end());
        EXPECT_EQ(unique_surface.size(), surface.size());

        const auto cases = expandModelParityDefinition(definition);
        ASSERT_EQ(cases.size(), 6u);
        for (const auto &test_case : cases)
            EXPECT_EQ(test_case.model.mtp_checkpoint_surface, surface);
    }

    TEST(ModelParityDefinition, Qwen36DynamicEconomicsAreProductionValid)
    {
        const auto economics = qwen36::qwen36MoEDynamicParityEconomics();

        EXPECT_EQ(economics.mode, MoERebalanceRuntimeMode::Dynamic);
        EXPECT_GE(economics.dynamic_imbalance_threshold_per_mille, 1000u);
        EXPECT_EQ(
            economics.device_min_maintenance_period_tokens,
            kModelParityRequiredMaximumMTPDepth + 1);
    }

    TEST(ModelParityDefinition, PlainDefinitionHasOneMandatoryPrefixLifecycleCell)
    {
        const auto cases = expandModelParityDefinition(
            makeDefinition(makeSingleDeviceTopology()));

        ASSERT_EQ(cases.size(), 1u);
        EXPECT_FALSE(cases.front().expert_overlay.has_value());
        EXPECT_EQ(cases.front().mtp, ModelParityMTP::Off);
        EXPECT_EQ(cases.front().retained_mtp_draft_capacity, 0);
        EXPECT_EQ(
            cases.front().prefix_restore_geometry,
            ModelParityPrefixRestoreGeometry::AuthenticatedPromptBlock);
        EXPECT_EQ(
            cases.front().movementEvidence(),
            ModelParityMovementEvidence::NotApplicable);
        EXPECT_EQ(
            cases.front().testName(),
            "QwenTest_CUDA0_ActFP32_KVFP16_MTPOff");
    }

    TEST(ModelParityDefinition,
         MandatoryPrefixGeometryArchivesOneAuthenticatedPromptBlock)
    {
        EXPECT_EQ(productionParityPrefixRestoreProofBlockSize(1u), 1);
        EXPECT_EQ(productionParityPrefixRestoreProofBlockSize(9u), 9);
        EXPECT_THROW(
            (void)productionParityPrefixRestoreProofBlockSize(0u),
            std::invalid_argument);
    }

    TEST(ModelParityDefinition,
         DynamicSpeedupWitnessRejectsNonOverlayTopology)
    {
        auto definition = makeDefinition(makeSingleDeviceTopology());
        definition.features.dynamic_speedup_witness =
            ModelParityDynamicSpeedupWitness::Ordinal;

        try
        {
            (void)expandModelParityDefinition(definition);
            FAIL() << "A speed witness without ExpertOverlay must be rejected";
        }
        catch (const std::invalid_argument &error)
        {
            EXPECT_NE(
                std::string(error.what()).find(
                    "requires an ExpertOverlay topology"),
                std::string::npos);
        }
    }

    TEST(ModelParityDefinition, ExpertOverlayStandardMTPExpandsExactTwentyFourCells)
    {
        auto definition = makeDefinition(
            makeOverlayTopology(), kModelParityRequiredMaximumMTPDepth);
        definition.features.mtp = ModelParityAxisProfile::Standard;

        const auto cases = expandModelParityDefinition(definition);

        ASSERT_EQ(cases.size(), 24u);
        std::set<std::string> names;
        std::set<std::tuple<int, int, int>> policies;
        std::size_t economic_movement_cells = 0;
        for (const auto &test_case : cases)
        {
            ASSERT_TRUE(test_case.expert_overlay.has_value());
            EXPECT_EQ(
                test_case.retained_mtp_draft_capacity,
                kModelParityRequiredMaximumMTPDepth)
                << "every active and control cell must share one setup-capacity identity";
            EXPECT_EQ(
                test_case.prefix_restore_geometry,
                ModelParityPrefixRestoreGeometry::AuthenticatedPromptBlock);
            names.insert(test_case.testName());
            policies.emplace(
                static_cast<int>(test_case.expert_overlay->owner_order),
                static_cast<int>(test_case.expert_overlay->movement),
                static_cast<int>(test_case.mtp));
            economic_movement_cells +=
                test_case.dynamic_evidence ==
                        ModelParityDynamicEvidence::EconomicMovement
                    ? 1u
                    : 0u;
            EXPECT_FALSE(test_case.requiresObservedConvergenceSpeedup())
                << "a GPU-only topology has no CPU-tier convergence witness";
        }
        EXPECT_EQ(names.size(), 24u);
        EXPECT_EQ(policies.size(), 24u);
        EXPECT_EQ(economic_movement_cells, 12u);
    }

    TEST(ModelParityDefinition,
         CanonicalTPAllreduceDiagnosticsRequireMTPAndHomogeneousTPAboveTwo)
    {
        const auto make_case = [](
                                   std::vector<GlobalDeviceAddress> participants,
                                   ModelParityMTP mtp)
        {
            ModelParityCase test_case;
            test_case.topology.test_id = "TypedContinuation";
            test_case.topology.expert_overlay_plan =
                makeContinuationOverlayPlan(std::move(participants));
            test_case.expert_overlay = ModelParityExpertOverlayPolicy{};
            test_case.mtp = mtp;
            return test_case;
        };

        EXPECT_FALSE(
            make_case(
                {GlobalDeviceAddress::cuda(0)},
                ModelParityMTP::Depth1)
                .requiresCanonicalTPAllreduceMTPDiagnostics());
        EXPECT_FALSE(
            make_case(
                {GlobalDeviceAddress::cuda(0),
                 GlobalDeviceAddress::cuda(1),
                 GlobalDeviceAddress::cuda(2),
                 GlobalDeviceAddress::cuda(3)},
                ModelParityMTP::Off)
                .requiresCanonicalTPAllreduceMTPDiagnostics());
        EXPECT_TRUE(
            make_case(
                {GlobalDeviceAddress::cuda(0),
                 GlobalDeviceAddress::cuda(1),
                 GlobalDeviceAddress::cuda(2),
                 GlobalDeviceAddress::cuda(3)},
                ModelParityMTP::Depth1)
                .requiresCanonicalTPAllreduceMTPDiagnostics());
        EXPECT_TRUE(
            make_case(
                {GlobalDeviceAddress::rocm(0),
                 GlobalDeviceAddress::rocm(1),
                 GlobalDeviceAddress::rocm(2),
                 GlobalDeviceAddress::rocm(3)},
                ModelParityMTP::DynamicDepth)
                .requiresCanonicalTPAllreduceMTPDiagnostics());
        EXPECT_FALSE(
            make_case(
                {GlobalDeviceAddress::cuda(0),
                 GlobalDeviceAddress::cuda(1),
                 GlobalDeviceAddress::rocm(0),
                 GlobalDeviceAddress::rocm(1)},
                ModelParityMTP::Depth1)
                .requiresCanonicalTPAllreduceMTPDiagnostics());
    }

    TEST(ModelParityDefinition,
         ExplicitDynamicWitnessSelectsOneOwnerAndOnePrecisionPair)
    {
        auto topology = makeOverlayTopology();
        topology.test_id = "CUDA2_CPU2_NodeOverlay";
        topology.participants = {
            {GlobalDeviceAddress::cuda(0), 0},
            {GlobalDeviceAddress::cuda(1), 0},
            {GlobalDeviceAddress::cpu(0), 1},
            {GlobalDeviceAddress::cpu(1), 1},
        };
        auto definition = makeDefinition(
            std::move(topology), kModelParityRequiredMaximumMTPDepth);
        definition.features.mtp = ModelParityAxisProfile::Standard;
        definition.features.dynamic_speedup_witness =
            ModelParityDynamicSpeedupWitness::Random;
        definition.precisions.activation = {
            ActivationPrecision::FP32,
        };
        definition.precisions.kv_cache = {
            KVCachePrecision::FP16,
            KVCachePrecision::Q8_1,
        };
        definition.dynamic_rebalance.economic_movement.window_size = 19;
        definition.dynamic_rebalance.economic_movement.max_window_size = 4096;
        definition.dynamic_rebalance.economic_movement
            .migration_transfer_slots = 49;
        definition.dynamic_rebalance.economic_movement
            .migration_cycles_per_wave = 2;
        definition.dynamic_rebalance
            .economic_movement_and_observed_speedup.window_size = 640;
        definition.dynamic_rebalance
            .economic_movement_and_observed_speedup.max_window_size = 640;
        definition.dynamic_rebalance
            .economic_movement_and_observed_speedup
            .migration_transfer_slots = 49;

        const auto cases = expandModelParityDefinition(definition);

        ASSERT_EQ(cases.size(), 48u);
        std::size_t witnesses = 0;
        std::size_t movement_only = 0;
        for (const auto &test_case : cases)
        {
            if (!test_case.requiresPhysicalExpertMovement())
            {
                EXPECT_EQ(
                    test_case.dynamic_evidence,
                    ModelParityDynamicEvidence::NotApplicable);
                EXPECT_EQ(test_case.dynamic_rebalance.window_size, 19);
                EXPECT_EQ(
                    test_case.dynamic_rebalance.migration_transfer_slots,
                    49u);
                EXPECT_EQ(
                    test_case.dynamic_rebalance
                        .resolvedMigrationExecutionStreams(),
                    moe_rebalance_policy::
                        kDefaultMigrationExecutionStreams);
                EXPECT_EQ(
                    test_case.dynamic_rebalance
                        .resolvedMigrationCyclesPerWave(),
                    2u);
                continue;
            }
            if (test_case.requiresObservedConvergenceSpeedup())
            {
                ++witnesses;
                EXPECT_EQ(test_case.mtp, ModelParityMTP::Off);
                EXPECT_EQ(test_case.dynamic_rebalance.window_size, 640);
                EXPECT_EQ(
                    test_case.dynamic_rebalance.migration_transfer_slots,
                    49u);
                EXPECT_EQ(
                    test_case.dynamic_rebalance
                        .resolvedMigrationExecutionStreams(),
                    moe_rebalance_policy::
                        kDefaultMigrationExecutionStreams);
                EXPECT_EQ(
                    test_case.dynamic_rebalance
                        .resolvedMigrationCyclesPerWave(),
                    49u);
            }
            else
            {
                ++movement_only;
                EXPECT_EQ(
                    test_case.dynamic_evidence,
                    ModelParityDynamicEvidence::EconomicMovement);
                EXPECT_EQ(test_case.dynamic_rebalance.window_size, 19);
                EXPECT_EQ(
                    test_case.dynamic_rebalance.migration_transfer_slots,
                    49u);
                EXPECT_EQ(
                    test_case.dynamic_rebalance
                        .resolvedMigrationExecutionStreams(),
                    moe_rebalance_policy::
                        kDefaultMigrationExecutionStreams);
                EXPECT_EQ(
                    test_case.dynamic_rebalance
                        .resolvedMigrationCyclesPerWave(),
                    2u);
            }
        }
        EXPECT_EQ(witnesses, 1u);
        EXPECT_EQ(movement_only, 23u);
    }

    TEST(ModelParityDefinition,
         Qwen35MoEMovementPublicationsFollowTypedEvidenceRole)
    {
        using qwen35moe::qwen35MoEMinimumMovementPublications;
        EXPECT_EQ(qwen35MoEMinimumMovementPublications(
                      ModelParityDynamicEvidence::NotApplicable), 0u);
        EXPECT_EQ(qwen35MoEMinimumMovementPublications(
                      ModelParityDynamicEvidence::EconomicMovement), 1u);
        EXPECT_EQ(qwen35MoEMinimumMovementPublications(
                      ModelParityDynamicEvidence::EconomicMovementAndObservedSpeedup),
                  4u);
        EXPECT_THROW(static_cast<void>(qwen35MoEMinimumMovementPublications(
                         static_cast<ModelParityDynamicEvidence>(255))),
                     std::invalid_argument);

        // Exercise the real 35B declarations: ordinary cells must not inherit
        // the timing witness's publication count from their model identity.
        for (const auto &spec : qwen35moe::qwen35MoE35BOverlayTopologySpecs())
        {
            const auto cases = expandModelParityDefinition(
                qwen35moe::qwen35MoE35BGraphNativeParityDefinition(spec));
            for (const auto &test_case : cases)
            {
                const auto required = qwen35MoEMinimumMovementPublications(
                    test_case.dynamic_evidence);
                EXPECT_EQ(required,
                          test_case.requiresObservedConvergenceSpeedup() ? 4u :
                          test_case.requiresPhysicalExpertMovement() ? 1u : 0u)
                    << test_case.testName();
            }
        }
    }

    TEST(ModelParityDefinition,
         Qwen35MoE35BSeparatesMovementAndObservedSpeedupHistogramPolicies)
    {
        const auto &spec =
            qwen35moe::qwen35MoE35BOverlayTopologySpecs().front();
        const auto cases = expandModelParityDefinition(
            qwen35moe::qwen35MoE35BGraphNativeParityDefinition(spec));

        const auto find_dynamic = [&cases](
                                      RoutedExpertOwnerOrder owner_order,
                                      ModelParityPrefillGraphMode prefill_mode)
            -> const ModelParityCase &
        {
            const auto found = std::find_if(
                cases.begin(), cases.end(),
                [&](const ModelParityCase &test_case)
                {
                    return test_case.expert_overlay.has_value() &&
                           test_case.expert_overlay->owner_order ==
                               owner_order &&
                           test_case.expert_overlay->movement ==
                               ModelParityExpertMovement::Dynamic &&
                           test_case.prefill_graph.mode == prefill_mode;
                });
            if (found == cases.end())
            {
                throw std::logic_error(
                    "Generated Qwen3.5 MoE 35B Dynamic cell is missing");
            }
            return *found;
        };

        for (const auto owner_order : {
                 RoutedExpertOwnerOrder::Ordinal,
                 RoutedExpertOwnerOrder::Random})
        {
            const auto &speedup = find_dynamic(
                owner_order, ModelParityPrefillGraphMode::Standard);
            const bool selected =
                owner_order == RoutedExpertOwnerOrder::Random;
            EXPECT_EQ(
                speedup.requiresObservedConvergenceSpeedup(), selected);
            EXPECT_EQ(
                speedup.dynamic_rebalance.window_size,
                selected
                    ? qwen35moe::kQwen35MoEConvergenceHistogramWindowRows
                    : 256);
            EXPECT_EQ(
                speedup.dynamic_rebalance.max_window_size,
                selected
                    ? qwen35moe::kQwen35MoEConvergenceHistogramWindowRows
                    : 256);
            if (selected)
            {
                EXPECT_GT(
                    static_cast<std::uint64_t>(
                        speedup.dynamic_rebalance.window_size),
                    qwen35moe::qwen35MoEConvergenceTimingCohortRoutedRows());
            }

            const auto &movement = find_dynamic(
                owner_order,
                ModelParityPrefillGraphMode::SegmentedCaptured);
            EXPECT_FALSE(movement.requiresObservedConvergenceSpeedup());
            EXPECT_EQ(movement.dynamic_rebalance.window_size, 256);
            EXPECT_EQ(movement.dynamic_rebalance.max_window_size, 256);
        }
    }

    TEST(ModelParityDefinition, PrefixRestoreDoesNotMultiplyOverlayMTPMatrix)
    {
        auto definition = makeDefinition(
            makeOverlayTopology(), kModelParityRequiredMaximumMTPDepth);
        definition.features.mtp = ModelParityAxisProfile::Standard;

        const auto cases = expandModelParityDefinition(definition);

        ASSERT_EQ(cases.size(), 24u);
        for (const auto &test_case : cases)
        {
            EXPECT_EQ(
                test_case.prefix_restore_geometry,
                ModelParityPrefixRestoreGeometry::AuthenticatedPromptBlock);
            EXPECT_EQ(
                test_case.testName().find("Prefix"),
                std::string::npos)
                << "mandatory prefix restore must not be encoded as a case axis";
        }
    }

    TEST(ModelParityDefinition, PrefillGraphProfilesUseTheCentralCrossProduct)
    {
        auto definition = makeDefinition(
            makeOverlayTopology(), kModelParityRequiredMaximumMTPDepth);
        definition.features.mtp = ModelParityAxisProfile::Standard;
        definition.features.prefill_graph = {
            ModelParityPrefillGraphPolicy{},
            ModelParityPrefillGraphPolicy{
                .mode = ModelParityPrefillGraphMode::SegmentedCaptured,
                .captured_rows = 4,
            },
        };

        const auto cases = expandModelParityDefinition(definition);

        ASSERT_EQ(cases.size(), 48u);
        EXPECT_EQ(
            std::count_if(
                cases.begin(), cases.end(),
                [](const ModelParityCase &test_case)
                { return test_case.prefill_graph.isSegmentedCaptured(); }),
            24);
        const auto segmented = std::find_if(
            cases.begin(), cases.end(),
            [](const ModelParityCase &test_case)
            { return test_case.prefill_graph.isSegmentedCaptured(); });
        ASSERT_NE(segmented, cases.end());
        EXPECT_EQ(segmented->prefill_graph.captured_rows, 4);
        EXPECT_NE(
            segmented->testName().find("SegmentedPrefillRows4"),
            std::string::npos);
    }

    TEST(ModelParityDefinition, Qwen35GraphNativeHasNoPrivatePolicyCells)
    {
        const auto generic_multi_device =
            qwen35moe::qwen35MoEMultiDeviceThresholds();
        EXPECT_NE(
            std::find(
                generic_multi_device.excluded_stages.begin(),
                generic_multi_device.excluded_stages.end(),
                "MOE_EXPERT_OUTPUT"),
            generic_multi_device.excluded_stages.end())
            << "ordinary tensor-parallel snapshots remain branch-local";

        std::vector<ModelParityCase> cases;
        for (const auto &spec :
             qwen35moe::qwen35MoE35BOverlayTopologySpecs())
        {
            auto topology_cases = expandModelParityDefinition(
                qwen35moe::qwen35MoE35BGraphNativeParityDefinition(spec));
            cases.insert(
                cases.end(),
                std::make_move_iterator(topology_cases.begin()),
                std::make_move_iterator(topology_cases.end()));
        }

        ASSERT_EQ(cases.size(), 20u);
        std::set<std::string> names;
        std::set<std::string> topology_ids;
        std::size_t segmented = 0;
        std::size_t static_ordinal = 0;
        std::size_t dynamic_ordinal = 0;
        std::size_t static_random = 0;
        std::size_t dynamic_random = 0;
        for (const auto &test_case : cases)
        {
            EXPECT_EQ(
                std::find(
                    test_case.thresholds.excluded_stages.begin(),
                    test_case.thresholds.excluded_stages.end(),
                    "MOE_EXPERT_OUTPUT"),
                test_case.thresholds.excluded_stages.end())
                << "ExpertOverlay must compare its canonical sparse-return sum";
            names.insert(test_case.testName());
            topology_ids.insert(test_case.topology.test_id);
            segmented +=
                test_case.prefill_graph.isSegmentedCaptured() ? 1u : 0u;
            ASSERT_TRUE(test_case.expert_overlay.has_value());
            const bool dynamic =
                test_case.expert_overlay->movement ==
                ModelParityExpertMovement::Dynamic;
            const bool random =
                test_case.expert_overlay->owner_order ==
                RoutedExpertOwnerOrder::Random;
            if (dynamic && random)
                ++dynamic_random;
            else if (dynamic)
                ++dynamic_ordinal;
            else if (random)
                ++static_random;
            else
                ++static_ordinal;
        }
        EXPECT_EQ(names.size(), cases.size());
        EXPECT_EQ(topology_ids.size(), 4u);
        EXPECT_EQ(segmented, 4u);
        EXPECT_EQ(static_ordinal, 5u);
        EXPECT_EQ(dynamic_ordinal, 5u);
        EXPECT_EQ(static_random, 5u);
        EXPECT_EQ(dynamic_random, 5u);
    }

    TEST(ModelParityDefinition, UnimplementedActivationAxesFailBeforeExpansion)
    {
        for (const auto activation : {
                 ActivationPrecision::FP16, ActivationPrecision::BF16,
                 ActivationPrecision::Q8_1, ActivationPrecision::Q16_1,
                 ActivationPrecision::Hybrid, ActivationPrecision::HybridQ16,
                 ActivationPrecision::TQ4, ActivationPrecision::TQ8,
                 ActivationPrecision::AQ8})
        {
            SCOPED_TRACE(activationPrecisionToString(activation));
            auto definition = makeDefinition(makeSingleDeviceTopology());
            definition.precisions.activation = {activation};
            EXPECT_THROW((void)expandModelParityDefinition(definition), std::invalid_argument);
        }
    }

    TEST(ModelParityDefinition, PrecisionAxesUseTheSameCentralCrossProduct)
    {
        auto definition = makeDefinition(makeSingleDeviceTopology());
        definition.precisions.activation = {
            ActivationPrecision::FP32,
        };
        definition.precisions.kv_cache = {
            KVCachePrecision::FP32,
            KVCachePrecision::FP16,
            KVCachePrecision::Q8_1,
        };
        auto q8_thresholds = definition.thresholds;
        q8_thresholds.kl_threshold = 0.123f;
        q8_thresholds.mtp_kl_threshold = 0.234f;
        definition.precisions.threshold_overrides = {
            {
                .activation = ActivationPrecision::FP32,
                .kv_cache = KVCachePrecision::Q8_1,
                .thresholds = q8_thresholds,
            },
        };

        const auto cases = expandModelParityDefinition(definition);

        ASSERT_EQ(cases.size(), 3u);
        std::set<std::pair<int, int>> precision_pairs;
        for (const auto &test_case : cases)
        {
            precision_pairs.emplace(
                static_cast<int>(test_case.activation_precision),
                static_cast<int>(test_case.kv_cache_precision));
        }
        EXPECT_EQ(precision_pairs.size(), 3u);
        const auto overridden = std::find_if(
            cases.begin(), cases.end(),
            [](const ModelParityCase &test_case)
            {
                return test_case.activation_precision ==
                           ActivationPrecision::FP32 &&
                       test_case.kv_cache_precision ==
                           KVCachePrecision::Q8_1;
            });
        ASSERT_NE(overridden, cases.end());
        EXPECT_FLOAT_EQ(overridden->thresholds.kl_threshold, 0.123f);
        ASSERT_TRUE(overridden->thresholds.mtp_kl_threshold.has_value());
        EXPECT_FLOAT_EQ(
            *overridden->thresholds.mtp_kl_threshold,
            0.234f);
    }

    TEST(ModelParityDefinition, PrefillKLOverrideDoesNotChangeDecodeOrMTPBudgets)
    {
        ParityConfig config;
        config.kl_threshold = 0.005f;
        config.mtp_kl_threshold = 0.004f;
        EXPECT_FLOAT_EQ(config.prefillKLThreshold(), 0.005f);

        config.prefill_kl_threshold = 0.008f;
        EXPECT_FLOAT_EQ(config.prefillKLThreshold(), 0.008f);
        EXPECT_FLOAT_EQ(config.kl_threshold, 0.005f);
        EXPECT_FLOAT_EQ(config.mtp_kl_threshold.value_or(config.kl_threshold), 0.004f);
        config.mtp_kl_threshold.reset();
        EXPECT_FLOAT_EQ(config.mtp_kl_threshold.value_or(config.kl_threshold), 0.005f);

        config.prefill_kl_threshold.reset();
        config.kl_threshold = 0.003f;
        EXPECT_FLOAT_EQ(config.prefillKLThreshold(), 0.003f);
    }

    TEST(ModelParityDefinition, PrefillAllowanceIsConfinedToItsDeclaredKVPrecision)
    {
        auto definition = makeDefinition(makeSingleDeviceTopology());
        definition.precisions.kv_cache = {
            KVCachePrecision::FP16, KVCachePrecision::Q8_1, KVCachePrecision::TQ};
        definition.thresholds.kl_threshold = 0.005f;
        definition.thresholds.mtp_kl_threshold = 0.004f;
        definition.thresholds.min_top5_accuracy = 95.0f;
        auto approved = definition.thresholds;
        approved.prefill_kl_threshold = 0.008f;
        approved.min_top5_accuracy = 80.0f;
        definition.precisions.threshold_overrides = {{
            .activation = ActivationPrecision::FP32,
            .kv_cache = KVCachePrecision::TQ,
            .thresholds = approved,
        }};

        const auto cases = expandModelParityDefinition(definition);
        ASSERT_EQ(cases.size(), 3u);
        for (const auto &test_case : cases)
        {
            const bool selected = test_case.kv_cache_precision == KVCachePrecision::TQ;
            const auto config = test_case.toTestConfig();
            EXPECT_EQ(config.thresholds.prefill_kl_threshold.has_value(), selected);
            if (selected)
                EXPECT_FLOAT_EQ(*config.thresholds.prefill_kl_threshold, 0.008f);
            EXPECT_FLOAT_EQ(config.thresholds.kl_threshold, 0.005f);
            ASSERT_TRUE(config.thresholds.mtp_kl_threshold.has_value());
            EXPECT_FLOAT_EQ(*config.thresholds.mtp_kl_threshold, 0.004f);
            EXPECT_FLOAT_EQ(config.thresholds.min_top5_accuracy, selected ? 80.0f : 95.0f);
            EXPECT_FLOAT_EQ(config.thresholds.cosine_threshold, definition.thresholds.cosine_threshold);
            EXPECT_FLOAT_EQ(config.thresholds.decode_cosine_threshold, definition.thresholds.decode_cosine_threshold);
            EXPECT_FLOAT_EQ(config.thresholds.min_top1_accuracy, definition.thresholds.min_top1_accuracy);
        }
    }

    TEST(ModelParityDefinition, MTPKLOverrideChangesOnlyItsTypedPolicy)
    {
        auto definition = makeDefinition(
            makeOverlayTopology(), kModelParityRequiredMaximumMTPDepth);
        definition.thresholds.mtp_kl_threshold = 0.05f;
        definition.features.mtp = ModelParityAxisProfile::Standard;
        definition.features.mtp_kl_threshold_overrides = {
            {
                .policy = ModelParityMTP::Depth15,
                .maximum_kl_divergence = 0.06f,
            },
        };

        const auto cases = expandModelParityDefinition(definition);
        const auto &depth_three = findCase(
            cases,
            RoutedExpertOwnerOrder::Ordinal,
            ModelParityExpertMovement::Static,
            ModelParityMTP::Depth3);
        const auto &depth_fifteen = findCase(
            cases,
            RoutedExpertOwnerOrder::Ordinal,
            ModelParityExpertMovement::Static,
            ModelParityMTP::Depth15);
        const auto &dynamic_depth = findCase(
            cases,
            RoutedExpertOwnerOrder::Ordinal,
            ModelParityExpertMovement::Static,
            ModelParityMTP::DynamicDepth);

        ASSERT_TRUE(depth_three.thresholds.mtp_kl_threshold.has_value());
        ASSERT_TRUE(depth_fifteen.thresholds.mtp_kl_threshold.has_value());
        ASSERT_TRUE(dynamic_depth.thresholds.mtp_kl_threshold.has_value());
        EXPECT_FLOAT_EQ(*depth_three.thresholds.mtp_kl_threshold, 0.05f);
        EXPECT_FLOAT_EQ(*depth_fifteen.thresholds.mtp_kl_threshold, 0.06f);
        EXPECT_FLOAT_EQ(*dynamic_depth.thresholds.mtp_kl_threshold, 0.05f);
        EXPECT_FLOAT_EQ(
            *depth_fifteen.toTestConfig().thresholds.mtp_kl_threshold,
            0.06f);
    }

    /**
     * @brief Recursive/grouped LM-head proofs consume the canonical typed K.
     *
     * The reference argmax is rank four in production, while production's
     * argmax is absent from the reference top four. This catches both a
     * hardcoded top-three gate and an accidental reverse-direction gate that
     * the canonical PyTorch-top1-in-production-topK policy does not declare.
     */
    TEST(ModelParityDefinition, LMHeadContainmentUsesConfiguredReferenceDirection)
    {
        constexpr std::array<float, 6> production{
            10.0f, 9.0f, 8.0f, 7.0f, 6.0f, 5.0f};
        constexpr std::array<float, 6> reference{
            1.0f, 8.0f, 9.0f, 10.0f, 7.0f, 6.0f};

        const ReferenceTopKContainmentResult top3 =
            evaluateReferenceTopKContainment(
                production.data(),
                reference.data(),
                production.size(),
                production.size(),
                3);
        EXPECT_TRUE(top3.enabled);
        EXPECT_FALSE(top3.passed);
        EXPECT_FLOAT_EQ(top3.reference_top1_in_production, 0.0f);
        EXPECT_FLOAT_EQ(top3.production_top1_in_reference, 0.0f);

        const ReferenceTopKContainmentResult top4 =
            evaluateReferenceTopKContainment(
                production.data(),
                reference.data(),
                production.size(),
                production.size(),
                4);
        EXPECT_TRUE(top4.enabled);
        EXPECT_TRUE(top4.passed);
        EXPECT_FLOAT_EQ(top4.reference_top1_in_production, 1.0f);
        EXPECT_FLOAT_EQ(top4.production_top1_in_reference, 0.0f);

        const ReferenceTopKContainmentResult disabled =
            evaluateReferenceTopKContainment(
                production.data(),
                reference.data(),
                production.size(),
                production.size(),
                0);
        EXPECT_FALSE(disabled.enabled);
        EXPECT_TRUE(disabled.passed);
    }

    TEST(ModelParityDefinition,
         RecursiveMTPCosineOverrideChangesOnlyDeepTypedPolicies)
    {
        auto definition = makeDefinition(
            makeOverlayTopology(), kModelParityRequiredMaximumMTPDepth);
        definition.features.mtp = ModelParityAxisProfile::Standard;
        definition.features
            .mtp_recursive_aggregate_cosine_threshold_overrides = {
            {
                .policy = ModelParityMTP::Depth15,
                .minimum_cosine_similarity = 0.98f,
            },
            {
                .policy = ModelParityMTP::DynamicDepth,
                .minimum_cosine_similarity = 0.981f,
            },
        };

        const auto cases = expandModelParityDefinition(definition);
        const auto &depth_three = findCase(
            cases,
            RoutedExpertOwnerOrder::Ordinal,
            ModelParityExpertMovement::Static,
            ModelParityMTP::Depth3);
        const auto &depth_fifteen = findCase(
            cases,
            RoutedExpertOwnerOrder::Ordinal,
            ModelParityExpertMovement::Static,
            ModelParityMTP::Depth15);
        const auto &dynamic_depth = findCase(
            cases,
            RoutedExpertOwnerOrder::Ordinal,
            ModelParityExpertMovement::Static,
            ModelParityMTP::DynamicDepth);

        EXPECT_FALSE(
            depth_three.mtp_recursive_aggregate_cosine_floor.has_value());
        ASSERT_TRUE(
            depth_fifteen.mtp_recursive_aggregate_cosine_floor.has_value());
        ASSERT_TRUE(
            dynamic_depth.mtp_recursive_aggregate_cosine_floor.has_value());
        EXPECT_FLOAT_EQ(
            *depth_fifteen.mtp_recursive_aggregate_cosine_floor,
            0.98f);
        EXPECT_FLOAT_EQ(
            *dynamic_depth.mtp_recursive_aggregate_cosine_floor,
            0.981f);
        ASSERT_TRUE(
            depth_fifteen.toTestConfig()
                .mtp_recursive_aggregate_cosine_floor.has_value());
        EXPECT_FLOAT_EQ(
            *depth_fifteen.toTestConfig()
                 .mtp_recursive_aggregate_cosine_floor,
            0.98f);
    }

    TEST(ModelParityDefinition, TypedCaseProjectsStaticPolicyWithoutMovement)
    {
        auto definition = makeDefinition(
            makeOverlayTopology(), kModelParityRequiredMaximumMTPDepth);
        definition.features.mtp = ModelParityAxisProfile::Standard;
        const auto cases = expandModelParityDefinition(definition);
        const auto &test_case = findCase(
            cases,
            RoutedExpertOwnerOrder::Random,
            ModelParityExpertMovement::Static,
            ModelParityMTP::Off);

        const TestConfig legacy = test_case.toTestConfig();
        ASSERT_EQ(legacy.devices.size(), 6u);
        EXPECT_EQ(legacy.devices[0], ParityDeviceType::CUDA);
        EXPECT_EQ(legacy.devices[2], ParityDeviceType::ROCm);
        EXPECT_EQ(legacy.parallelism, Parallelism::None);
        EXPECT_EQ(legacy.mpi_ranks, 2);
        EXPECT_EQ(legacy.moe_rebalance.mode, MoERebalanceRuntimeMode::Off);
        EXPECT_EQ(
            legacy.moe_movement_expectation,
            ParityMoEMovementExpectation::NoMovement);
        EXPECT_EQ(
            legacy.mtp_expectation,
            ParityMTPExpectation::Disabled);
        EXPECT_EQ(legacy.mtp_expected_draft_depth, 0);
        EXPECT_EQ(
            legacy.mtp_expected_graph_capacity,
            kModelParityRequiredMaximumMTPDepth)
            << "The adapter must expose physical capacity independently of active MTP execution";
        EXPECT_FALSE(legacy.moe_rebalance_exercise.enabled);
        EXPECT_EQ(
            legacy.routed_expert_owner_order,
            RoutedExpertOwnerOrder::Random);
        ASSERT_NE(legacy.moe_routed_expert_plan, nullptr);
        EXPECT_NE(
            legacy.moe_routed_expert_plan.get(),
            test_case.topology.expert_overlay_plan.get());
        EXPECT_EQ(
            legacy.moe_routed_expert_plan->residency_policy,
            RoutedExpertResidencyPolicy::StaticById);
        EXPECT_EQ(
            test_case.movementEvidence(),
            ModelParityMovementEvidence::NoMovement);

        OrchestrationConfig runtime;
        test_case.applyRuntimePolicy(runtime);
        EXPECT_FALSE(runtime.mtp.enabled);
        EXPECT_EQ(
            runtime.mtp.graph_capacity_draft_tokens,
            kModelParityRequiredMaximumMTPDepth)
            << "The execution-off control must retain the same setup envelope as enabled cells";
        EXPECT_TRUE(runtime.prefix_cache.enabled);
        EXPECT_EQ(
            runtime.prefix_cache.storage_mode,
            PrefixCacheStorageMode::Tiered);
        EXPECT_EQ(
            test_case.prefix_restore_geometry,
            ModelParityPrefixRestoreGeometry::AuthenticatedPromptBlock);
        EXPECT_GT(runtime.prefix_cache.ram_budget_bytes, 0u);
        EXPECT_GT(runtime.prefix_cache.device_budget_bytes, 0u);
        EXPECT_GT(runtime.prefix_cache.disk_budget_bytes, 0u);
        EXPECT_EQ(runtime.moe_rebalance.mode, MoERebalanceRuntimeMode::Off);
        ASSERT_NE(runtime.moe_routed_expert_plan, nullptr);
        EXPECT_EQ(
            runtime.moe_routed_expert_plan->owner_order,
            RoutedExpertOwnerOrder::Random);
    }

    TEST(ModelParityDefinition, TypedCaseProjectsDynamicDepthPrefixAndMovement)
    {
        auto definition = makeDefinition(
            makeOverlayTopology(), kModelParityRequiredMaximumMTPDepth);
        definition.features.mtp = ModelParityAxisProfile::Standard;
        definition.precisions.activation = {ActivationPrecision::FP32};
        definition.precisions.kv_cache = {KVCachePrecision::Q8_1};
        const auto cases = expandModelParityDefinition(definition);
        const auto &test_case = findCase(
            cases,
            RoutedExpertOwnerOrder::Ordinal,
            ModelParityExpertMovement::Dynamic,
            ModelParityMTP::DynamicDepth);

        OrchestrationConfig runtime;
        test_case.applyRuntimePolicy(runtime);

        EXPECT_EQ(runtime.activation_precision, "fp32");
        EXPECT_EQ(runtime.kv_cache_precision, "q8_1");
        EXPECT_TRUE(runtime.prefix_cache.enabled);
        EXPECT_EQ(runtime.prefix_cache.storage_mode, PrefixCacheStorageMode::Tiered);
        EXPECT_EQ(
            test_case.prefix_restore_geometry,
            ModelParityPrefixRestoreGeometry::AuthenticatedPromptBlock);
        EXPECT_TRUE(runtime.mtp.enabled);
        EXPECT_EQ(runtime.mtp.draft_tokens, 15);
        EXPECT_EQ(runtime.mtp.graph_capacity_draft_tokens, 15);
        EXPECT_EQ(runtime.mtp.depth_policy.mode, MTPDepthPolicyMode::Dynamic);
        EXPECT_EQ(runtime.mtp.depth_policy.min_depth, 1);
        EXPECT_EQ(runtime.mtp.depth_policy.max_depth, 15);
        EXPECT_EQ(runtime.mtp.depth_policy.initial_depth, 15);
        EXPECT_EQ(runtime.mtp.depth_policy.window_size, 1);
        EXPECT_EQ(runtime.moe_rebalance.mode, MoERebalanceRuntimeMode::Dynamic);
        EXPECT_EQ(runtime.moe_rebalance.window_size, 17);
        EXPECT_EQ(runtime.moe_rebalance.migration_transfer_slots, 3u);
        EXPECT_EQ(runtime.moe_rebalance.device_maintenance_slack_tokens, 0);
        EXPECT_EQ(
            runtime.moe_rebalance.device_min_maintenance_period_tokens,
            kModelParityRequiredMaximumMTPDepth + 1);
        EXPECT_EQ(
            runtime.moe_rebalance.device_initial_maintenance_period_tokens,
            1);
        ASSERT_NE(runtime.moe_routed_expert_plan, nullptr);
        EXPECT_EQ(
            runtime.moe_routed_expert_plan->residency_policy,
            RoutedExpertResidencyPolicy::RoutedTierRebalanced);
        EXPECT_EQ(
            test_case.movementEvidence(),
            ModelParityMovementEvidence::MovementRequired);
        EXPECT_EQ(
            test_case.mtpEvidence(),
            ModelParityMTPEvidence::DynamicDepth);

        const TestConfig legacy = test_case.toTestConfig();
        EXPECT_EQ(
            legacy.moe_movement_expectation,
            ParityMoEMovementExpectation::PhysicalMovement);
        EXPECT_TRUE(legacy.moe_rebalance_exercise.enabled);
        EXPECT_TRUE(
            legacy.moe_rebalance_exercise
                .require_production_overlay_authority);
        EXPECT_TRUE(legacy.moe_rebalance_exercise.request_after_prefill);
        EXPECT_EQ(
            legacy.moe_rebalance_exercise.request_every_decode_steps,
            1);
        EXPECT_EQ(legacy.moe_rebalance_exercise.min_decode_steps, 2);
        EXPECT_FALSE(
            legacy.moe_rebalance_exercise.require_movement_epoch_advance);
        EXPECT_EQ(
            legacy.mtp_expectation,
            ParityMTPExpectation::DynamicDepth);
        EXPECT_EQ(legacy.mtp_expected_draft_depth, 15);
        EXPECT_EQ(legacy.mtp_expected_graph_capacity, 15);
    }

    /** Prove the declared first epoch cannot split a reusable MTP checkpoint. */
    TEST(ModelParityDefinition, Qwen36InitialEpochAdmitsOneMTPCheckpoint)
    {
        using namespace sampling_math;
        const auto economics = qwen36::qwen36MoEDynamicParityEconomics();
        for (int depth = 1; depth <= kModelParityRequiredMaximumMTPDepth; ++depth)
        {
            const auto checkpoint = makeMTPParityCheckpointTransactionPlan(true, depth);
            std::array<int, kDeviceGenerationControlCount> controller{};
            ASSERT_TRUE(initialize_device_generation_control(
                checkpoint.response_token_budget, checkpoint.response_token_budget,
                DeviceGenerationPolicy::fixed(depth), controller.data()));
            // Exercise the same host/device transition called by both vendor
            // kernels. A one-row cadence legally clips the two-row response;
            // it cannot certify one transaction from reusable snapshot banks.
            EXPECT_EQ(prepare_device_generation_transaction_budget(
                          depth + 1, economics.device_initial_maintenance_period_tokens,
                          controller.data()),
                      checkpoint.response_token_budget)
                << "depth=" << depth;
        }
    }

    TEST(ModelParityDefinition, ExpertOverlayRejectsEnvironmentOwnedMovementCadence)
    {
        auto definition = makeDefinition(makeOverlayTopology());
        definition.dynamic_rebalance.economic_movement
            .device_initial_maintenance_period_tokens = -1;

        EXPECT_THROW(
            (void)expandModelParityDefinition(definition),
            std::invalid_argument);
    }

    TEST(ModelParityDefinition, ServerConfigProjectsRankLocalHybridPipelineExactly)
    {
        auto topology = ModelParityTopologyDefinition{
            .test_id = "CUDA2_ROCm1_LocalPipeline",
            .kind = ModelParityTopologyKind::RankLocalPipelineParallel,
            .participants = {
                {GlobalDeviceAddress::cuda(0), 0},
                {GlobalDeviceAddress::cuda(1), 0},
                {GlobalDeviceAddress::rocm(0), 0},
            },
            .mpi_ranks = 1,
            .pipeline_stage_sizes = {2, 1},
            .pipeline_weights = {0.25f, 0.75f},
            .tensor_parallel_collective = Collective::NCCL,
        };
        const auto cases = expandModelParityDefinition(
            makeDefinition(std::move(topology)));
        ASSERT_EQ(cases.size(), 1u);

        const auto config = cases.front().makeOrchestrationConfig(
            "/tmp/staged-model.gguf", 0);

        EXPECT_EQ(config.model_path, "/tmp/staged-model.gguf");
        EXPECT_EQ(config.max_seq_len, 8192);
        EXPECT_EQ(config.tp_degree, 1);
        EXPECT_EQ(config.pp_degree, 2);
        EXPECT_EQ(config.pp_split, PPSplitMode::MANUAL);
        ASSERT_EQ(config.domain_definitions.size(), 2u);
        ASSERT_EQ(config.pp_stage_definitions.size(), 2u);
        EXPECT_EQ(config.domain_definitions[0].devices.size(), 2u);
        EXPECT_EQ(config.domain_definitions[0].scope, TPScope::RANK_LOCAL);
        EXPECT_EQ(config.domain_definitions[0].owner_rank, 0);
        EXPECT_EQ(
            config.domain_definitions[0].backend,
            CollectiveBackendType::NCCL);
        EXPECT_EQ(config.domain_definitions[1].devices.size(), 1u);
        EXPECT_EQ(config.pp_stage_definitions[0].first_layer, 0);
        EXPECT_EQ(config.pp_stage_definitions[0].last_layer, 5);
        EXPECT_EQ(config.pp_stage_definitions[1].first_layer, 6);
        EXPECT_EQ(config.pp_stage_definitions[1].last_layer, 23);
        EXPECT_TRUE(config.prefix_cache.enabled);
    }

    TEST(ModelParityDefinition, ServerConfigProjectsNodeTPRankOwnershipExactly)
    {
        auto topology = ModelParityTopologyDefinition{
            .test_id = "CPU2_NodeTP",
            .kind = ModelParityTopologyKind::NodeTensorParallel,
            .participants = {
                {GlobalDeviceAddress::cpu(0), 0},
                {GlobalDeviceAddress::cpu(1), 1},
            },
            .collective = Collective::MPI,
            .mpi_ranks = 2,
        };
        const auto cases = expandModelParityDefinition(
            makeDefinition(std::move(topology)));
        ASSERT_EQ(cases.size(), 1u);

        const auto config = cases.front().makeOrchestrationConfig(
            "/tmp/staged-model.gguf", 1);

        EXPECT_EQ(config.device_mode, DeviceAssignmentMode::EXPLICIT);
        EXPECT_EQ(config.tp_scope, TPScope::NODE_LOCAL);
        EXPECT_EQ(config.tp_degree, 2);
        EXPECT_EQ(config.pp_degree, 1);
        EXPECT_EQ(config.default_backend, CollectiveBackendType::MPI);
        ASSERT_EQ(config.device_map.size(), 2u);
        EXPECT_EQ(config.device_map[0].first, 0);
        EXPECT_EQ(config.device_map[0].second, GlobalDeviceAddress::cpu(0));
        EXPECT_EQ(config.device_map[1].first, 1);
        EXPECT_EQ(config.device_map[1].second, GlobalDeviceAddress::cpu(1));
    }

    TEST(ModelParityDefinition, ServerConfigLeavesOverlayAsSoleTopologyAuthority)
    {
        auto definition = makeDefinition(makeOverlayTopology());
        const auto cases = expandModelParityDefinition(definition);
        ASSERT_EQ(cases.size(), 4u);

        const auto config = cases.front().makeOrchestrationConfig(
            "/tmp/staged-model.gguf", 0);

        EXPECT_EQ(config.tp_degree, 1);
        EXPECT_EQ(config.pp_degree, 1);
        EXPECT_TRUE(config.device_map.empty());
        EXPECT_TRUE(config.tp_devices.empty());
        EXPECT_TRUE(config.domain_definitions.empty());
        ASSERT_NE(config.moe_routed_expert_plan, nullptr);
    }

    TEST(ModelParityDefinition, RejectsIncompleteOrContradictoryDeclarations)
    {
        auto insufficient_mtp = makeDefinition(
            makeSingleDeviceTopology(),
            kModelParityRequiredMaximumMTPDepth - 1);
        insufficient_mtp.features.mtp = ModelParityAxisProfile::Standard;
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(insufficient_mtp)),
            std::invalid_argument);

        auto disabled_mtp_override =
            makeDefinition(makeSingleDeviceTopology());
        disabled_mtp_override.features.mtp_kl_threshold_overrides = {
            {
                .policy = ModelParityMTP::Depth15,
                .maximum_kl_divergence = 0.06f,
            },
        };
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(
                disabled_mtp_override)),
            std::invalid_argument);

        auto shallow_recursive_cosine_override = makeDefinition(
            makeOverlayTopology(),
            kModelParityRequiredMaximumMTPDepth);
        shallow_recursive_cosine_override.features.mtp =
            ModelParityAxisProfile::Standard;
        shallow_recursive_cosine_override.features
            .mtp_recursive_aggregate_cosine_threshold_overrides = {
            {
                .policy = ModelParityMTP::Depth3,
                .minimum_cosine_similarity = 0.98f,
            },
        };
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(
                shallow_recursive_cosine_override)),
            std::invalid_argument);

        auto clipped_adaptive_mtp = makeDefinition(
            makeOverlayTopology(),
            kModelParityRequiredMaximumMTPDepth);
        clipped_adaptive_mtp.features.mtp =
            ModelParityAxisProfile::Standard;
        clipped_adaptive_mtp.dynamic_rebalance.economic_movement
            .device_min_maintenance_period_tokens =
            kModelParityRequiredMaximumMTPDepth;
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(
                clipped_adaptive_mtp)),
            std::invalid_argument);

        auto empty_precision = makeDefinition(makeSingleDeviceTopology());
        empty_precision.precisions.activation.clear();
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(empty_precision)),
            std::invalid_argument);

        auto empty_prefill = makeDefinition(makeSingleDeviceTopology());
        empty_prefill.features.prefill_graph.clear();
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(empty_prefill)),
            std::invalid_argument);

        auto invalid_segmented = makeDefinition(makeSingleDeviceTopology());
        invalid_segmented.features.prefill_graph = {
            ModelParityPrefillGraphPolicy{
                .mode = ModelParityPrefillGraphMode::SegmentedCaptured,
                .captured_rows = 0,
            },
        };
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(invalid_segmented)),
            std::invalid_argument);

        auto duplicate_prefill = makeDefinition(makeSingleDeviceTopology());
        duplicate_prefill.features.prefill_graph = {
            ModelParityPrefillGraphPolicy{},
            ModelParityPrefillGraphPolicy{},
        };
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(duplicate_prefill)),
            std::invalid_argument);

        auto invalid_identifier = makeDefinition(makeSingleDeviceTopology());
        invalid_identifier.topology.test_id = "CUDA:0";
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(invalid_identifier)),
            std::invalid_argument);

        auto duplicate_precision =
            makeDefinition(makeSingleDeviceTopology());
        duplicate_precision.precisions.kv_cache = {
            KVCachePrecision::FP16,
            KVCachePrecision::FP16,
        };
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(
                duplicate_precision)),
            std::invalid_argument);

        auto invalid_precision_override =
            makeDefinition(makeSingleDeviceTopology());
        invalid_precision_override.precisions.threshold_overrides = {
            {
                .activation = ActivationPrecision::BF16,
                .kv_cache = KVCachePrecision::FP16,
            },
        };
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(
                invalid_precision_override)),
            std::invalid_argument);

        auto invalid_rank = makeDefinition(makeOverlayTopology());
        invalid_rank.topology.participants.back().world_rank = 2;
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(invalid_rank)),
            std::invalid_argument);

        auto duplicate_participant = makeDefinition(makeOverlayTopology());
        duplicate_participant.topology.participants.back().address =
            duplicate_participant.topology.participants.front().address;
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(
                duplicate_participant)),
            std::invalid_argument);

        auto uncovered_rank = makeDefinition(makeOverlayTopology());
        for (auto &participant : uncovered_rank.topology.participants)
            participant.world_rank = 0;
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(uncovered_rank)),
            std::invalid_argument);

        auto inventory_bound = makeDefinition(makeOverlayTopology());
        for (auto &participant : inventory_bound.topology.participants)
            participant.world_rank = std::nullopt;
        EXPECT_NO_THROW(
            static_cast<void>(expandModelParityDefinition(inventory_bound)));

        auto unresolved_local = makeDefinition(makeSingleDeviceTopology());
        unresolved_local.topology.participants.front().world_rank =
            std::nullopt;
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(unresolved_local)),
            std::invalid_argument);

        auto bad_pipeline = makeDefinition(makeSingleDeviceTopology());
        bad_pipeline.topology.pipeline_stage_sizes = {1};
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(bad_pipeline)),
            std::invalid_argument);

        auto missing_pipeline_layers = makeDefinition(
            ModelParityTopologyDefinition{
                .test_id = "CUDA_ROCm_LocalPipeline",
                .kind = ModelParityTopologyKind::RankLocalPipelineParallel,
                .participants = {
                    {GlobalDeviceAddress::cuda(0), 0},
                    {GlobalDeviceAddress::rocm(0), 0},
                },
                .pipeline_stage_sizes = {1, 1},
            });
        missing_pipeline_layers.model.transformer_layers = 0;
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(
                missing_pipeline_layers)),
            std::invalid_argument);

        auto missing_overlay_layers = makeDefinition(makeOverlayTopology());
        missing_overlay_layers.model.transformer_layers = 0;
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(
                missing_overlay_layers)),
            std::invalid_argument);

        auto invalid_uniform_node_tp = makeDefinition(
            ModelParityTopologyDefinition{
                .test_id = "CPU4_NodeTP",
                .kind = ModelParityTopologyKind::NodeTensorParallel,
                .participants = {
                    {GlobalDeviceAddress::cpu(0), 0},
                    {GlobalDeviceAddress::cpu(1), 1},
                    {GlobalDeviceAddress::cpu(2), 2},
                    {GlobalDeviceAddress::cpu(3), 3},
                },
                .collective = Collective::MPI,
                .mpi_ranks = 4,
            });
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(
                invalid_uniform_node_tp)),
            std::invalid_argument);

        auto disabled_overlay = makeDefinition(makeOverlayTopology());
        auto disabled_plan =
            std::make_shared<MoERoutedExpertPlacementPlan>();
        disabled_overlay.topology.expert_overlay_plan = disabled_plan;
        EXPECT_THROW(
            static_cast<void>(expandModelParityDefinition(disabled_overlay)),
            std::invalid_argument);
    }

    TEST(ModelParityDefinition, E2ETagsSelectExistingCellsWithoutChangingMatrix)
    {
        // Export needs a real domain policy; the deliberately skeletal overlay
        // used by axis-only tests is not an automatically executable topology.
        auto definition = makeDefinition(qwen36::qwen36MoECuda2ExpertOverlayTopology(), 15);
        definition.features.mtp = ModelParityAxisProfile::Standard;
        const auto before = expandModelParityDefinition(definition);
        definition.e2e_certifiable = {{
            .mtp = ModelParityMTP::Depth2,
            .owner_order = RoutedExpertOwnerOrder::Random,
            .movement = ModelParityExpertMovement::Dynamic,
            .profile = {.readiness_timeout_seconds = 180},
        }};
        const auto after = expandModelParityDefinition(definition);
        ASSERT_EQ(before.size(), after.size());
        int tags = 0;
        for (std::size_t i = 0; i < after.size(); ++i)
        {
            EXPECT_EQ(before[i].testName(), after[i].testName());
            if (after[i].e2e_certification)
            {
                ++tags;
                EXPECT_EQ(after[i].mtp, ModelParityMTP::Depth2);
                EXPECT_EQ(after[i].expert_overlay->movement, ModelParityExpertMovement::Dynamic);
                EXPECT_EQ(after[i].expert_overlay->owner_order, RoutedExpertOwnerOrder::Random);
                EXPECT_EQ(after[i].e2e_certification->readiness_timeout_seconds, 180);
                EXPECT_EQ(after[i].e2e_certification->cell_timeout_seconds, ModelParityE2ECellTimeouts{});
                std::ostringstream exported;
                PrintTo(after[i], &exported);
                EXPECT_NE(exported.str().find("\"readiness_timeout_seconds\":180"), std::string::npos);
                EXPECT_NE(exported.str().find("\"cell_timeout_seconds\":{\"AVX512\":900,\"AVX2\":900}"), std::string::npos);
            }
        }
        EXPECT_EQ(tags, 1);
    }

    /** @brief Discovery carries the matrix's obligation, not CLI default inference. */
    TEST(ModelParityDefinition, E2EExportsTypedMovementObligations)
    {
        const auto expect_export = [](const ModelParityDefinition &definition,
                                      const std::string &expected)
        {
            std::size_t tagged = 0;
            for (const auto &cell : expandModelParityDefinition(definition))
            {
                if (!cell.e2e_certification) continue;
                ++tagged;
                std::ostringstream exported;
                PrintTo(cell, &exported);
                EXPECT_NE(exported.str().find(
                              "\"movement_evidence\":\"" + expected + "\""),
                          std::string::npos);
            }
            EXPECT_GT(tagged, 0u);
        };
        auto single = makeDefinition(makeSingleDeviceTopology());
        single.e2e_certifiable = {{}};
        expect_export(single, "not_applicable");
        for (const auto movement : {ModelParityExpertMovement::Static,
                                    ModelParityExpertMovement::Dynamic})
        {
            auto overlay = makeDefinition(qwen36::qwen36MoECuda2ExpertOverlayTopology());
            overlay.e2e_certifiable = {{
                .owner_order = RoutedExpertOwnerOrder::Ordinal,
                .movement = movement,
            }};
            expect_export(overlay, movement == ModelParityExpertMovement::Static
                                       ? "forbidden" : "required");
        }
        EXPECT_THROW(modelParityE2EMovementEvidenceName(
                         static_cast<ModelParityMovementEvidence>(255)),
                     std::invalid_argument);
    }

    TEST(ModelParityDefinition, E2ETagsRejectUnmatchedOverlappingAndInvalidProfiles)
    {
        auto definition = makeDefinition(makeSingleDeviceTopology());
        definition.e2e_certifiable = {{.mtp = ModelParityMTP::Depth15}};
        EXPECT_THROW((void)expandModelParityDefinition(definition), std::invalid_argument);
        definition.e2e_certifiable = {{}, {}};
        EXPECT_THROW((void)expandModelParityDefinition(definition), std::invalid_argument);
        definition.e2e_certifiable = {{.owner_order = RoutedExpertOwnerOrder::Ordinal}};
        EXPECT_THROW((void)expandModelParityDefinition(definition), std::invalid_argument);
        definition.e2e_certifiable = {{.profile = {.context_length = 100}}};
        EXPECT_THROW((void)expandModelParityDefinition(definition), std::invalid_argument);
        for (int timeout : {0, -1})
        {
            definition.e2e_certifiable = {{.profile = {.readiness_timeout_seconds = timeout}}};
            EXPECT_THROW((void)expandModelParityDefinition(definition), std::invalid_argument);
            definition.e2e_certifiable = {{.profile = {.cell_timeout_seconds = {.avx512 = timeout}}}};
            EXPECT_THROW((void)expandModelParityDefinition(definition), std::invalid_argument);
            definition.e2e_certifiable = {{.profile = {.cell_timeout_seconds = {.avx2 = timeout}}}};
            EXPECT_THROW((void)expandModelParityDefinition(definition), std::invalid_argument);
        }
        definition.e2e_certifiable = {{.profile = {.readiness_timeout_seconds = 901}}};
        EXPECT_THROW((void)expandModelParityDefinition(definition), std::invalid_argument);
        definition.e2e_certifiable = {{}};
        const auto cells = expandModelParityDefinition(definition);
        ASSERT_TRUE(cells.front().e2e_certification);
        EXPECT_EQ(cells.front().e2e_certification->readiness_timeout_seconds, 60);
    }

    /** @return Public CLI round trip of one exported certification cell. */
    OrchestrationConfig parseE2EArguments(const ModelParityCase &cell)
    {
        auto args = modelParityServerArguments(cell);
        args.insert(args.begin(), "llaminar2");
        std::vector<char *> argv;
        for (auto &arg : args) argv.push_back(arg.data());
        return OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
    }

    TEST(ModelParityDefinition, E2EAutomaticProjectionPreservesPoliciesWithoutAuthoredPlacement)
    {
        auto definitions = qwen38::qwen38DenseMultiDeviceDefinitions();
        definitions.push_back(qwen36::qwen36MoECPU2NodeTPParityDefinition());
        for (const auto address : {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::rocm(0)})
            definitions.push_back(qwen38::qwen38DenseParityDefinition(
                qwen36::qwen36SingleDeviceTopology("single", address), "/references"));
        int tags = 0;
        for (const auto &definition : definitions)
            for (const auto &cell : expandModelParityDefinition(definition))
            {
                if (!cell.e2e_certification) continue;
                ++tags;
                std::ostringstream output;
                PrintTo(cell, &output);
                const auto record = nlohmann::json::parse(output.str());
                const auto &profile = record.at("e2e");
                auto arguments = profile.at("server_args").get<std::vector<std::string>>();
                EXPECT_EQ(profile.at("planning").at("mode"), "auto");
                EXPECT_EQ(profile.at("planning").at("mpi_ranks"),
                          cell.topology.mpi_ranks);
                EXPECT_EQ(profile.at("tool_calling"), "required");
                EXPECT_EQ(profile.at("planning").at("device_counts"), modelParityAutomaticDeviceCounts(cell));
                if (cell.topology.mpi_ranks > 1)
                {
                    const auto rank_flag = std::find(arguments.begin(), arguments.end(),
                                                     "--mpi-procs");
                    ASSERT_NE(rank_flag, arguments.end());
                    ASSERT_NE(std::next(rank_flag), arguments.end());
                    EXPECT_EQ(*std::next(rank_flag),
                              std::to_string(cell.topology.mpi_ranks));
                }
                if (cell.topology.kind == ModelParityTopologyKind::RankLocalPipelineParallel)
                {
                    const auto &domains = profile.at("planning").at("pipeline_domains");
                    ASSERT_EQ(domains.size(), cell.topology.pipeline_stage_sizes.size());
                    EXPECT_EQ(profile.at("planning").at("pipeline_layers"), cell.model.transformer_layers);
                    size_t participant = 0;
                    for (size_t stage = 0; stage < domains.size(); ++stage)
                    {
                        const auto &address = cell.topology.participants.at(participant).address;
                        EXPECT_EQ(domains[stage].at("backend"), address.isCUDA() ? "cuda" : address.isROCm() ? "rocm" : "cpu");
                        EXPECT_EQ(domains[stage].at("devices"), cell.topology.pipeline_stage_sizes[stage]);
                        participant += cell.topology.pipeline_stage_sizes[stage];
                    }
                }
                else EXPECT_FALSE(profile.at("planning").contains("pipeline_domains"));
                arguments.insert(arguments.begin(), "llaminar2");
                std::vector<char *> argv;
                for (auto &arg : arguments) argv.push_back(arg.data());
                const auto config = OrchestrationConfigParser{}.parseArgs(argv.size(), argv.data());
                const auto intent = resolveOrchestrationIntent(config);
                ASSERT_TRUE(std::holds_alternative<AutomaticOrchestrationRequest>(intent));
                const auto &policy = std::get<AutomaticOrchestrationRequest>(intent);
                std::vector<DeviceType> devices;
                for (const auto &participant : cell.topology.participants) devices.push_back(participant.address.device_type);
                EXPECT_TRUE(policy.allows(modelParityAutomaticStrategy(cell), devices));
                devices.pop_back();
                EXPECT_FALSE(policy.allows(modelParityAutomaticStrategy(cell), devices));
                EXPECT_FALSE(config.device_for_this_rank);
                EXPECT_TRUE(config.tp_devices.empty());
                EXPECT_TRUE(config.device_map.empty());
                EXPECT_TRUE(config.domain_definitions.empty());
                EXPECT_TRUE(config.pp_stage_definitions.empty());
                EXPECT_FALSE(config.moe_routed_expert_plan);
                EXPECT_TRUE(config.mtp.enabled);
                EXPECT_EQ(config.mtp.depth_policy.mode, MTPDepthPolicyMode::Dynamic);
                EXPECT_TRUE(config.prefix_cache.enabled);
                EXPECT_EQ(config.moe_rebalance.mode,
                    cell.makeOrchestrationConfig(cell.model.model_path, 0).moe_rebalance.mode);
                EXPECT_EQ(config.activation_precision, "fp32");
                EXPECT_EQ(config.kv_cache_precision, "fp16");
                // Exact-token regression stays on its original fixed topology;
                // changing HTTP admission must not silently rebaseline controls.
                EXPECT_EQ(record.at("runtime").at("server_args"), modelParityServerArguments(cell));
            }
        EXPECT_EQ(tags, 3);
    }

    /** @test Existing numerical topologies remain, with only three explicit release selections. */
    TEST(ModelParityDefinition, DenseQwen38MultiDeviceMatrixHasThreeBlessedTopologies)
    {
        const auto definitions=qwen38::qwen38DenseMultiDeviceDefinitions();
        ASSERT_EQ(definitions.size(),8u);
        std::set<std::string> names;
        std::size_t selected=0;
        for(const auto &definition:definitions)
        {
            EXPECT_TRUE(names.insert(definition.topology.test_id).second);
            const auto cases=expandModelParityDefinition(definition);
            ASSERT_EQ(cases.size(),6u);
            for(const auto &cell:cases)if(cell.e2e_certification)
            {
                ++selected;
                EXPECT_EQ(cell.mtp,ModelParityMTP::DynamicDepth);
            }
        }
        EXPECT_EQ(selected,3u);
        const auto mixed=expandModelParityDefinition(definitions.back()).front()
            .makeOrchestrationConfig("/models/qwen.gguf",0);
        ASSERT_EQ(mixed.domain_definitions.size(),3u);
        const std::array backends{CollectiveBackendType::NCCL,CollectiveBackendType::RCCL,CollectiveBackendType::AUTO};
        const std::array widths{2u,4u,1u};
        for(std::size_t i=0;i<3;++i)
        {
            EXPECT_EQ(mixed.domain_definitions[i].backend,backends[i]);
            EXPECT_EQ(mixed.domain_definitions[i].devices.size(),widths[i]);
        }
        auto malformed=definitions.back();
        malformed.topology.pipeline_tensor_parallel_collectives.pop_back();
        EXPECT_THROW(expandModelParityDefinition(malformed),std::invalid_argument);
    }

    TEST(ModelParityDefinition, E2EThinkingModesAreTypedAndExportedWithoutFilenameInference)
    {
        auto definition = qwen36::qwen36MoECPU2NodeTPParityDefinition();
        definition.e2e_certifiable = {{.mtp=ModelParityMTP::DynamicDepth,
            .owner_order=RoutedExpertOwnerOrder::Ordinal,.movement=ModelParityExpertMovement::Dynamic}};
        for (const auto mode : {ModelParityE2EThinkingModes::NonThinkingOnly,
                                ModelParityE2EThinkingModes::ThinkingAndNonThinking})
        {
            definition.e2e_certifiable.front().profile.thinking_modes = mode;
            for (const auto &cell : expandModelParityDefinition(definition))
            {
                if (!cell.e2e_certification) continue;
                std::ostringstream exported;
                PrintTo(cell, &exported);
                EXPECT_NE(exported.str().find(std::string("\"thinking_modes\":\"") +
                    modelParityE2EThinkingModesName(mode) + "\""), std::string::npos);
            }
        }
        definition.e2e_certifiable.front().profile.thinking_modes =
            static_cast<ModelParityE2EThinkingModes>(-1);
        EXPECT_THROW(expandModelParityDefinition(definition), std::invalid_argument);
    }

    TEST(ModelParityDefinition, RuntimeExportCoversUntaggedCellsWithoutChangingE2ESelection)
    {
        std::vector<ModelParityDefinition> definitions{
            qwen36::qwen36MoECPU2NodeTPParityDefinition(),
            qwen36::qwen36MoEParityDefinition(qwen36::qwen36MoECuda2ExpertOverlayTopology(), "/reference", {}),
            qwen36::qwen36MoEParityDefinition(qwen36::qwen36MoERocm2ExpertOverlayTopology(), "/reference", {})};
        for (const auto address : {GlobalDeviceAddress::cpu(), GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::rocm(0)})
            definitions.push_back(qwen38::qwen38DenseParityDefinition(
                qwen36::qwen36SingleDeviceTopology("single", address), "/reference"));
        for (auto definition : definitions)
        {
            // Tagging governs the expensive HTTP workload, not whether the
            // cell can use the public production runner for token regression.
            const auto tagged = expandModelParityDefinition(definition);
            definition.e2e_certifiable.clear();
            const auto untagged = expandModelParityDefinition(definition);
            ASSERT_EQ(tagged.size(), untagged.size());
            for (std::size_t i = 0; i < untagged.size(); ++i)
            {
                const auto &cell = untagged[i];
                SCOPED_TRACE(cell.testName());
                EXPECT_EQ(modelParityServerArguments(cell), modelParityServerArguments(tagged[i]));
                const auto config = parseE2EArguments(cell);
                const auto expected = cell.makeOrchestrationConfig(cell.model.model_path, 0);
                EXPECT_EQ(config.mtp.enabled, cell.mtpEnabled());
                if (cell.mtpEnabled())
                    EXPECT_EQ(config.mtp.verify_mode, MTPVerifyMode::SpeculativeSampling);
                EXPECT_EQ(config.mtp.graph_capacity_draft_tokens, expected.mtp.graph_capacity_draft_tokens);
                EXPECT_EQ(config.moe_rebalance.mode, expected.moe_rebalance.mode);
                EXPECT_EQ(config.activation_precision, expected.activation_precision);
                EXPECT_EQ(config.kv_cache_precision, expected.kv_cache_precision);
                EXPECT_TRUE(config.prefix_cache.enabled);
                std::ostringstream output;
                PrintTo(cell, &output);
                const auto record = nlohmann::json::parse(output.str());
                EXPECT_TRUE(record.at("e2e").is_null());
                EXPECT_EQ(record.at("runtime").at("context_length"), cell.model.max_seq_len);
                EXPECT_EQ(record.at("runtime").at("generation").at("max_tokens"), 384);
                EXPECT_EQ(record.at("runtime").at("generation").at("minimum_completion_tokens"), 384);
                const auto &generation = record.at("runtime").at("generation");
                auto control = cell;
                control.mtp = ModelParityMTP::Off;
                EXPECT_EQ(generation.at("serial_control_id"), control.testName());
                EXPECT_EQ(generation.at("mtp_policy"), modelParityMTPPolicyName(cell.mtp));
                EXPECT_EQ(generation.at("mtp_verify_mode"), "speculative-sampling");
                EXPECT_EQ(generation.at("prefix_state"), modelParityPrefixStateName(cell.model.prefix_state));
                ASSERT_EQ(generation.at("requests").size(), 4u);
                for (const auto &request : generation.at("requests"))
                {
                    EXPECT_EQ(request.at("body").at("return_runtime_summary"), true);
                    EXPECT_GT(request.at("body").at("seed").get<int>(), 0);
                    EXPECT_GT(request.at("body").at("temperature").get<float>(), 0.0f);
                }
                EXPECT_EQ(generation.at("requests")[0].at("prefix"), "fresh");
                EXPECT_EQ(generation.at("requests")[1].at("prefix"), "full");
                EXPECT_EQ(generation.at("requests")[2].at("prefix"), "partial");
                EXPECT_EQ(generation.at("requests")[0].at("body"), generation.at("requests")[1].at("body"));
                EXPECT_EQ(generation.at("requests")[2].at("body"), generation.at("requests")[3].at("body"));
                const auto &seed_messages = generation.at("requests")[0].at("body").at("messages");
                const auto &extended_messages = generation.at("requests")[2].at("body").at("messages");
                ASSERT_EQ(seed_messages.size(), 2u);
                ASSERT_EQ(extended_messages.size(), 3u);
                EXPECT_EQ(extended_messages[0], seed_messages[0]);
                EXPECT_EQ(extended_messages[1], seed_messages[1]);
                EXPECT_EQ(extended_messages[2].at("role"), "assistant");
                EXPECT_EQ(record.at("runtime").at("server_args"), modelParityServerArguments(cell));
                EXPECT_EQ(record.at("runtime").at("movement_evidence"),
                          modelParityE2EMovementEvidenceName(cell.movementEvidence()));
                if (cell.expert_overlay)
                {
                    ASSERT_TRUE(config.moe_routed_expert_plan);
                    EXPECT_EQ(config.moe_routed_expert_plan->owner_order, cell.expert_overlay->owner_order);
                    EXPECT_EQ(config.moe_routed_expert_plan->residency_policy,
                              expected.moe_routed_expert_plan->residency_policy);
                }
            }
        }
    }

    TEST(ModelParityDefinition, ModelPrefixStateIsMandatoryAndIndependentOfMTP)
    {
        auto definition = makeDefinition(makeSingleDeviceTopology(), kModelParityRequiredMaximumMTPDepth);
        definition.features.mtp = ModelParityAxisProfile::Standard;
        for (const auto invalid : {ModelParityPrefixState::Unspecified, static_cast<ModelParityPrefixState>(99)})
        {
            definition.model.prefix_state = invalid;
            EXPECT_THROW(expandModelParityDefinition(definition), std::invalid_argument);
            EXPECT_THROW(modelParityPrefixStateName(invalid), std::invalid_argument);
        }
        for (const auto state : {ModelParityPrefixState::AttentionKV, ModelParityPrefixState::HybridRecurrent})
        {
            definition.model.prefix_state = state;
            const auto cells = expandModelParityDefinition(definition);
            ASSERT_EQ(cells.size(), 6u);
            for (const auto &cell : cells)
            {
                SCOPED_TRACE(cell.testName());
                EXPECT_EQ(cell.model.prefix_state, state);
                std::ostringstream output;
                PrintTo(cell, &output);
                EXPECT_EQ(nlohmann::json::parse(output.str())["runtime"]["generation"]["prefix_state"],
                          modelParityPrefixStateName(state));
            }
        }
    }

    TEST(ModelParityDefinition, RealModelFamiliesDeclareTheirMainStateWithoutFilenameInference)
    {
        for (auto model : {qwen2::qwen2Q40ParityModel(), qwen3::qwen3Q80ParityModel()})
        {
            model.model_path = "/renamed/hybrid.gguf";
            EXPECT_EQ(model.prefix_state, ModelParityPrefixState::AttentionKV);
        }
        for (auto model : {qwen35::qwen35_08B_Q40ParityModel(), qwen35::qwen35_4B_Q80ParityModel(),
                           qwen35::qwen35_27B_Q4KMParityModel(), qwen35moe::qwen35MoE35BQ4KXLParityModel(),
                           qwen36::qwen36Dense27BQ4KSParityModel(), qwen36::qwen36MoE35BIQ3SParityModel("reference"),
                           qwen38::qwen38DenseParityDefinition(makeSingleDeviceTopology(), "reference").model})
        {
            model.model_path = "/renamed/attention-only.gguf";
            EXPECT_EQ(model.prefix_state, ModelParityPrefixState::HybridRecurrent);
        }
    }

    TEST(ModelParityDefinition, ModelOwnedGenerationTextPreservesEveryPolicyAndPrefixBoundary)
    {
        const ModelParityGenerationPrompt defaults;
        EXPECT_EQ(defaults.system(), ModelParityGenerationWorkload::systemPrompt());
        EXPECT_EQ(defaults.user(), ModelParityGenerationWorkload::userPrompt());
        EXPECT_EQ(defaults.continuation(), ModelParityGenerationWorkload::assistantContinuation());
        EXPECT_FALSE(defaults.followup());
        EXPECT_THROW((ModelParityGenerationPrompt("", "user", "continuation")), std::invalid_argument);
        EXPECT_THROW((ModelParityGenerationPrompt("system", "", "continuation")), std::invalid_argument);
        EXPECT_THROW((ModelParityGenerationPrompt("system", "user", "")), std::invalid_argument);
        EXPECT_THROW((ModelParityGenerationPrompt("system", "user", "continuation", "")), std::invalid_argument);
        for (const ModelParityGenerationPrompt custom : {
                 ModelParityGenerationPrompt("Exact system\nwith quotes: \"text\"", "Exact user", "Fixed continuation"),
                 ModelParityGenerationPrompt("Exact system\nwith quotes: \"text\"", "Exact user", "Fixed continuation",
                                             "Next user turn\nwith \"quotes\"")})
        for (auto topology : {makeSingleDeviceTopology(), makeOverlayTopology()})
        {
            auto definition = makeDefinition(std::move(topology), kModelParityRequiredMaximumMTPDepth);
            definition.features.mtp = ModelParityAxisProfile::Standard;
            definition.model.generation_prompt = custom;
            for (const auto &cell : expandModelParityDefinition(definition))
            {
                SCOPED_TRACE(cell.testName());
                EXPECT_EQ(cell.model.generation_prompt, custom);
                std::ostringstream output;
                PrintTo(cell, &output);
                const auto generation = nlohmann::json::parse(output.str())["runtime"]["generation"];
                EXPECT_EQ(generation["max_tokens"], 384);
                EXPECT_EQ(generation["minimum_completion_tokens"], 384);
                for (const auto &request : generation["requests"])
                {
                    const auto &body = request["body"];
                    EXPECT_EQ(body["seed"], 4242);
                    EXPECT_EQ(body["messages"][0]["content"], custom.system());
                    EXPECT_EQ(body["messages"][1]["content"], custom.user());
                    if (body["messages"].size() > 2)
                    {
                        EXPECT_EQ(body["messages"][2]["content"], custom.continuation());
                        ASSERT_EQ(body["messages"].size(), custom.followup() ? 4u : 3u);
                        if (custom.followup())
                        {
                            EXPECT_EQ(body["messages"][3]["role"], "user");
                            EXPECT_EQ(body["messages"][3]["content"], *custom.followup());
                        }
                    }
                }
                EXPECT_EQ(generation["requests"][0]["body"], generation["requests"][1]["body"]);
                EXPECT_EQ(generation["requests"][2]["body"], generation["requests"][3]["body"]);
            }
        }
        EXPECT_NE(qwen2::qwen2Q40ParityModel().generation_prompt,
                  qwen2::qwen2ParityModel("Qwen2_Q8_0", "other.gguf", "other-reference").generation_prompt);
        EXPECT_EQ(qwen2::qwen2ParityModel("Qwen2_Q8_0", "other.gguf", "other-reference").generation_prompt,
                  longFormTranslationGenerationPrompt());
        EXPECT_NE(qwen2::qwen2Q40ParityModel().generation_prompt, defaults);
        EXPECT_NE(qwen3::qwen3Q80ParityModel().generation_prompt,
                  qwen2::qwen2Q40ParityModel().generation_prompt);
        EXPECT_EQ(qwen36::qwen36MoE35BIQ3SParityModel("reference").generation_prompt, defaults);
    }

    TEST(ModelParityDefinition, SmallModelRevisionDoesNotChangeNumericalInputsOrRequestPolicy)
    {
        const auto prompt = longFormRevisionGenerationPrompt();
        for (const auto &model : {qwen2::qwen2Q40ParityModel(),
                                 qwen3::qwen3Q80ParityModel()})
        {
            const auto &model_prompt = model.generation_prompt;
            EXPECT_EQ(model_prompt.system(), prompt.system());
            EXPECT_EQ(model_prompt.user(), prompt.user());
            EXPECT_EQ(model_prompt.continuation(), prompt.continuation());
            EXPECT_EQ(model.prompt, "The quick brown fox jumps over the lazy dog");
            EXPECT_EQ(model.token_ids, (std::vector<int>{785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562}));
            EXPECT_EQ(model.decode_steps, 5);
            for (const auto device : {GlobalDeviceAddress::cpu(), GlobalDeviceAddress::cuda(0),
                                      GlobalDeviceAddress::rocm(0)})
            {
                auto topology = makeSingleDeviceTopology();
                topology.participants.front().address = device;
                auto definition = makeDefinition(std::move(topology));
                definition.model = model;
                for (const auto &cell : expandModelParityDefinition(definition))
                {
                    std::ostringstream output;
                    PrintTo(cell, &output);
                    const auto runtime = nlohmann::json::parse(output.str())["runtime"];
                    const auto &generation = runtime["generation"];
                    EXPECT_EQ(generation["max_tokens"], 384);
                    EXPECT_EQ(generation["minimum_completion_tokens"], 384);
                    ASSERT_EQ(generation["requests"].size(), 4u);
                    for (const auto &request : generation["requests"])
                    {
                        const auto &body = request["body"];
                        EXPECT_EQ(body["seed"], model.generation_seed.value());
                        EXPECT_EQ(body["temperature"], 0.7);
                        EXPECT_EQ(body["top_k"], 40);
                        EXPECT_EQ(body["top_p"], 0.9);
                        EXPECT_EQ(body["messages"][0]["content"], prompt.system());
                        EXPECT_EQ(body["messages"][1]["content"], prompt.user());
                    }
                    const auto &requests = generation["requests"];
                    EXPECT_EQ(requests[0]["body"], requests[1]["body"]);
                    EXPECT_EQ(requests[2]["body"], requests[3]["body"]);
                    EXPECT_EQ(requests[2]["body"]["messages"][2]["content"], prompt.continuation());
                    const auto &initial = requests[0]["body"]["messages"];
                    const auto &extended = requests[2]["body"]["messages"];
                    ASSERT_EQ(initial.size(), 2u);
                    ASSERT_EQ(extended.size(), model_prompt.followup() ? 4u : 3u);
                    EXPECT_EQ(extended[0], initial[0]);
                    EXPECT_EQ(extended[1], initial[1]);
                    if (model_prompt.followup())
                    {
                        EXPECT_EQ(extended[3]["role"], "user");
                        EXPECT_EQ(extended[3]["content"], *model_prompt.followup());
                    }
                }
            }
        }
        EXPECT_TRUE(qwen2::qwen2Q40ParityModel().generation_prompt.followup());
        EXPECT_FALSE(qwen3::qwen3Q80ParityModel().generation_prompt.followup());
        EXPECT_EQ(qwen2::qwen2Q40ParityModel().generation_seed.value(), 17u);
        EXPECT_EQ(qwen3::qwen3Q80ParityModel().generation_seed.value(), 4242u);
        EXPECT_EQ(qwen2::qwen2ParityModel("Qwen2_Q8_0", "other.gguf", "reference").generation_seed.value(), 4242u);
        // Larger hybrid families retain their existing independently acquired
        // workload; a small-model EOS must not silently invalidate that corpus.
        EXPECT_EQ(qwen35::qwen35_08B_Q40ParityModel().generation_prompt, ModelParityGenerationPrompt{});
        EXPECT_EQ(qwen36::qwen36MoE35BIQ3SParityModel("reference").generation_prompt, ModelParityGenerationPrompt{});
        EXPECT_EQ(qwen38::qwen38DenseParityDefinition(makeSingleDeviceTopology(), "reference").model.generation_prompt,
                  ModelParityGenerationPrompt{});
    }

    TEST(ModelParityDefinition, ModelOwnedGenerationSeedIsValidatedAndSharedByEveryCell)
    {
        EXPECT_EQ(ModelParityGenerationSeed{}.value(), 4242u);
        EXPECT_THROW((ModelParityGenerationSeed{0}), std::invalid_argument);
        EXPECT_THROW((ModelParityGenerationSeed{-1}), std::invalid_argument);
        EXPECT_THROW((ModelParityGenerationSeed{std::int64_t{1} << 32}), std::invalid_argument);
        for (const auto seed : std::array<std::int64_t, 3>{17, 42, std::numeric_limits<std::uint32_t>::max()})
        for (auto topology : {makeSingleDeviceTopology(), makeOverlayTopology()})
        {
            auto definition = makeDefinition(std::move(topology), kModelParityRequiredMaximumMTPDepth);
            definition.features.mtp = ModelParityAxisProfile::Standard;
            definition.model.generation_seed = ModelParityGenerationSeed{seed};
            for (const auto &cell : expandModelParityDefinition(definition))
            {
                SCOPED_TRACE(cell.testName());
                EXPECT_EQ(cell.model.generation_seed, definition.model.generation_seed);
                std::ostringstream output;
                PrintTo(cell, &output);
                const auto requests = nlohmann::json::parse(output.str())["runtime"]["generation"]["requests"];
                ASSERT_EQ(requests.size(), 4u);
                for (const auto &request : requests)
                {
                    EXPECT_EQ(request["body"]["seed"], seed);
                    EXPECT_EQ(request["body"]["temperature"], 0.7);
                    EXPECT_EQ(request["body"]["top_k"], 40);
                    EXPECT_EQ(request["body"]["top_p"], 0.9);
                }
                EXPECT_EQ(requests[0]["body"], requests[1]["body"]);
                EXPECT_EQ(requests[2]["body"], requests[3]["body"]);
            }
        }
    }

    TEST(ModelParityDefinition, ContinuousGenerationHorizonIsSharedByEveryMTPPolicyAndSerialControl)
    {
        for (auto definition : std::vector<ModelParityDefinition>{
                 qwen38::qwen38DenseParityDefinition(makeSingleDeviceTopology(), "/reference"),
                 qwen36::qwen36MoECPU2NodeTPParityDefinition(),
                 qwen36::qwen36MoEParityDefinition(qwen36::qwen36MoERocm2ExpertOverlayTopology(), "/reference", {})})
        {
            // A longer model-specific workload is inherited by Off and all
            // speculative policies equally, without multiplying the matrix.
            definition.generation_workload = ModelParityGenerationWorkload(1024, 768);
            std::set<ModelParityMTP> policies;
            for (const auto &cell : expandModelParityDefinition(definition))
            {
                SCOPED_TRACE(cell.testName());
                policies.insert(cell.mtp);
                EXPECT_EQ(cell.generation_workload, definition.generation_workload);
                std::ostringstream output;
                PrintTo(cell, &output);
                const auto exported = nlohmann::json::parse(output.str());
                EXPECT_EQ(exported.at("runtime").at("generation").at("max_tokens"), 1024);
                EXPECT_EQ(exported.at("runtime").at("generation").at("minimum_completion_tokens"), 768);
            }
            EXPECT_EQ(policies, (std::set<ModelParityMTP>{ModelParityMTP::Off,
                ModelParityMTP::Depth1, ModelParityMTP::Depth2, ModelParityMTP::Depth3,
                ModelParityMTP::Depth15, ModelParityMTP::DynamicDepth}));
        }
    }

    TEST(ModelParityDefinition, ContinuousGenerationHorizonRejectsShortOrImpossibleEvidence)
    {
        for (const int minimum : {-1, 0, 1, 200, 383})
            EXPECT_THROW(ModelParityGenerationWorkload(384, minimum), std::invalid_argument);
        for (const int maximum : {-1, 0, 200, 383, 767})
            EXPECT_THROW(ModelParityGenerationWorkload(maximum, 768), std::invalid_argument);
        EXPECT_NO_THROW(ModelParityGenerationWorkload(384, 384));
        EXPECT_NO_THROW(ModelParityGenerationWorkload(1024, 768));
        EXPECT_THROW(ModelParityGenerationWorkload{}.withReadiness(0), std::invalid_argument);
        EXPECT_THROW(ModelParityGenerationWorkload{}.withReadiness(901), std::invalid_argument);
        EXPECT_EQ(ModelParityGenerationWorkload{}.withReadiness(180).minimumTokens(), 384);
    }

    TEST(ModelParityDefinition, ContinuousHorizonIncludesModelsWithoutAnMTPLane)
    {
        for (const auto device : {GlobalDeviceAddress::cpu(), GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::rocm(0)})
        {
            auto topology = makeSingleDeviceTopology();
            topology.participants.front().address = device;
            for (const int capacity : {0, kModelParityRequiredMaximumMTPDepth})
            {
                auto definition = makeDefinition(topology, capacity);
                definition.features.mtp = capacity ? ModelParityAxisProfile::Standard : ModelParityAxisProfile::Disabled;
                for (const auto &cell : expandModelParityDefinition(definition))
                {
                    SCOPED_TRACE(cell.testName());
                    std::ostringstream output;
                    PrintTo(cell, &output);
                    const auto profile = nlohmann::json::parse(output.str())["runtime"]["generation"];
                    EXPECT_EQ(profile["minimum_completion_tokens"], 384);
                    EXPECT_EQ(profile["max_tokens"], 384);
                }
            }
        }
    }

    TEST(ModelParityDefinition,
         ExpertOverlayThresholdsRetainCompletedMoEPublicationCheckpoints)
    {
        const auto assert_complete_publications =
            [](const BackendThresholds &thresholds)
        {
            const auto excluded = [&](std::string_view stage)
            {
                return std::find(
                           thresholds.excluded_stages.begin(),
                           thresholds.excluded_stages.end(),
                           stage) != thresholds.excluded_stages.end();
            };
            EXPECT_FALSE(excluded("MOE_EXPERT_OUTPUT"));
            EXPECT_FALSE(excluded("MOE_SHARED_GATE_OUTPUT"));
            EXPECT_FALSE(excluded("MOE_COMBINED_OUTPUT"));
            EXPECT_TRUE(excluded("MOE_SHARED_EXPERT_OUTPUT"));
        };

        assert_complete_publications(qwen35moe::qwen35MoEExpertOverlayThresholds());
        assert_complete_publications(qwen36::qwen36MoEExpertOverlayThresholds());
    }

    TEST(ModelParityDefinition, OrnithCertificationInheritsTopologyButNotReferenceIdentity)
    {
        std::vector<ModelParityDefinition> originals;
        for (const auto address : {GlobalDeviceAddress::cpu(), GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::rocm(0)})
            originals.push_back(qwen36::qwen36MoEParityDefinition(
                qwen36::qwen36SingleDeviceTopology(address.toString(), address),
                "/references/qwen36", qwen36::qwen36MoESingleDeviceThresholds()));
        // Test identifiers are separate from the CLI's punctuation-bearing addresses.
        originals[0].topology.test_id = "CPU0";
        originals[1].topology.test_id = "CUDA0";
        originals[2].topology.test_id = "ROCm0";
        originals.push_back(qwen36::qwen36MoECPU2NodeTPParityDefinition());
        for (const auto &topology : {qwen36::qwen36MoECuda2ExpertOverlayTopology(),
                                    qwen36::qwen36MoERocm2ExpertOverlayTopology()})
            originals.push_back(qwen36::qwen36MoEParityDefinition(
                topology, "/references/qwen36", qwen36::qwen36MoEExpertOverlayThresholds()));

        const auto definitions = qwen36::withOrnith15CertificationModels(originals);
        ASSERT_EQ(definitions.size(), originals.size() + 4);
        std::set<std::string> names;
        std::set<std::string> references;
        std::size_t added_cells = 0, added_tags = 0;
        for (std::size_t i = 0; i < originals.size(); ++i)
        {
            const auto before = expandModelParityDefinition(originals[i]);
            const auto after = expandModelParityDefinition(definitions[i]);
            ASSERT_EQ(before.size(), after.size());
            for (std::size_t j = 0; j < before.size(); ++j)
            {
                EXPECT_EQ(before[j].testName(), after[j].testName());
                EXPECT_EQ(before[j].model.model_path, after[j].model.model_path);
                EXPECT_TRUE(names.insert(after[j].testName()).second);
            }
        }
        for (std::size_t i = originals.size(); i < definitions.size(); ++i)
        {
            const auto &variant = definitions[i];
            const auto source = std::find_if(originals.begin(), originals.end(),
                [&](const auto &d) { return d.topology.test_id == variant.topology.test_id; });
            ASSERT_NE(source, originals.end());
            EXPECT_NE(variant.model.reference_directory, source->model.reference_directory);
            EXPECT_TRUE(references.insert(variant.model.reference_directory).second);
            auto expected_definition = *source;
            expected_definition.e2e_certifiable.clear();
            const auto before = expandModelParityDefinition(expected_definition);
            const auto after = expandModelParityDefinition(variant);
            ASSERT_EQ(before.size(), after.size());
            added_cells += after.size();
            for (std::size_t j = 0; j < after.size(); ++j)
            {
                EXPECT_TRUE(names.insert(after[j].testName()).second);
                EXPECT_EQ(after[j].testName().substr(variant.model.test_id.size()),
                          before[j].testName().substr(source->model.test_id.size()));
                ASSERT_EQ(before[j].e2e_certification.has_value(), after[j].e2e_certification.has_value());
                if (!after[j].e2e_certification) continue;
                ++added_tags;
                auto expected = modelParityServerArguments(before[j]);
                std::replace(expected.begin(), expected.end(), source->model.model_path, variant.model.model_path);
                EXPECT_EQ(expected, modelParityServerArguments(after[j]));
                EXPECT_EQ(after[j].e2e_certification->readiness_timeout_seconds,
                          before[j].e2e_certification->readiness_timeout_seconds);
                EXPECT_EQ(after[j].e2e_certification->cell_timeout_seconds,
                          before[j].e2e_certification->cell_timeout_seconds);
                EXPECT_EQ(after[j].e2e_certification->thinking_modes,
                          ModelParityE2EThinkingModes::ThinkingAndNonThinking);
                const auto config = parseE2EArguments(after[j]);
                EXPECT_EQ(config.mtp.depth_policy.max_depth, 15);
                EXPECT_TRUE(config.prefix_cache.enabled);
            }
        }
        EXPECT_EQ(added_cells, 78u);
        EXPECT_EQ(added_tags, 0u);
    }

    /** The reported Q8 workload must stay distinct from the Q4 HTTP certificate. */
    TEST(ModelParityDefinition, OrnithQ8AccuracyUsesExactWorkloadAndStandardMatrix)
    {
        const auto cpu = qwen36::ornith15MoEQ8AccuracyParityDefinition(
            qwen36::qwen36SingleDeviceTopology("CPU0", GlobalDeviceAddress::cpu()),
            "pytorch_ornith15_q8_natural_decode_cpu_snapshots");
        const auto rocm = qwen36::ornith15MoEQ8AccuracyParityDefinition(
            qwen36::ornith15MoERocm4ExpertOverlayTopology(),
            "pytorch_ornith15_q8_natural_decode_rocm4_snapshots");
        EXPECT_EQ(cpu.model.model_path, rocm.model.model_path);
        EXPECT_EQ(cpu.model.model_path,
                  "/opt/llaminar-models/Ornith-1.5-35B-Q8_0.gguf");
        EXPECT_NE(cpu.model.reference_directory, rocm.model.reference_directory);
        EXPECT_EQ(cpu.model.prompt, rocm.model.prompt);
        EXPECT_EQ(cpu.model.token_ids, rocm.model.token_ids);
        ASSERT_EQ(cpu.model.token_ids.size(), 424u);
        EXPECT_EQ(cpu.model.decode_steps, 89);
        EXPECT_EQ(rocm.model.decode_steps, 89);
        EXPECT_EQ(rocm.model.maximum_mtp_draft_depth, 15);
        EXPECT_EQ(rocm.topology.collective, Collective::RCCL);
        EXPECT_EQ(rocm.topology.mpi_ranks, 1);
        ASSERT_EQ(rocm.topology.participants.size(), 4u);
        for (std::size_t index = 0; index < 4; ++index)
        {
            EXPECT_EQ(rocm.topology.participants[index].address,
                      GlobalDeviceAddress::rocm(static_cast<int>(index)));
            EXPECT_EQ(rocm.topology.participants[index].world_rank, 0);
        }

        const auto cpu_cases = expandModelParityDefinition(cpu);
        const auto rocm_cases = expandModelParityDefinition(rocm);
        ASSERT_EQ(cpu_cases.size(), 6u);
        ASSERT_EQ(rocm_cases.size(), 24u);
        std::set<std::tuple<RoutedExpertOwnerOrder,
                            ModelParityExpertMovement, ModelParityMTP>> axes;
        for (const auto &cell : rocm_cases)
        {
            ASSERT_TRUE(cell.expert_overlay);
            EXPECT_TRUE(axes.emplace(cell.expert_overlay->owner_order,
                                     cell.expert_overlay->movement, cell.mtp).second);
            EXPECT_EQ(cell.activation_precision, ActivationPrecision::FP32);
            EXPECT_EQ(cell.kv_cache_precision, KVCachePrecision::FP16);
            EXPECT_EQ(cell.prefix_restore_geometry,
                      ModelParityPrefixRestoreGeometry::AuthenticatedPromptBlock);
            EXPECT_FALSE(cell.e2e_certification);
            const auto config = cell.toTestConfig();
            EXPECT_EQ(config.token_ids, cpu.model.token_ids);
            EXPECT_EQ(config.decode_steps, 89);
        }
        for (const auto &cell : cpu_cases)
        {
            EXPECT_FALSE(cell.e2e_certification);
            EXPECT_EQ(cell.model.decode_steps, 89);
        }
    }

    /** Only the two CPU-only AVX2 certificates receive the approved longer deadline. */
    TEST(ModelParityDefinition, E2ECellTimeoutIsScopedToCPUOnlyAVX2Definitions)
    {
        std::vector<ModelParityDefinition> originals{
            qwen36::qwen36MoECPU2NodeTPParityDefinition()};
        for (const auto &topology : {qwen36::qwen36MoECuda2ExpertOverlayTopology(),
                                    qwen36::qwen36MoERocm2ExpertOverlayTopology()})
            originals.push_back(qwen36::qwen36MoEParityDefinition(
                topology, "/references/qwen36", qwen36::qwen36MoEExpertOverlayThresholds()));
        std::size_t cpu_tags = 0u, gpu_tags = 0u;
        for (const auto &definition : qwen36::withOrnith15CertificationModels(originals))
            for (const auto &cell : expandModelParityDefinition(definition))
            {
                if (!cell.e2e_certification) continue;
                const bool cpu_only = std::all_of(cell.topology.participants.begin(),
                    cell.topology.participants.end(), [](const auto &participant) {
                        return participant.address.isCPU();
                    });
                cpu_only ? ++cpu_tags : ++gpu_tags;
                // Inventory is ISA-independent, including when exported by
                // the AVX2 companion for an AVX512 Release image.
                const int expected_avx2 = cpu_only ? 1200 : 900;
                EXPECT_EQ(cell.e2e_certification->cell_timeout_seconds.avx512, 900);
                EXPECT_EQ(cell.e2e_certification->cell_timeout_seconds.avx2, expected_avx2);
                std::ostringstream exported;
                PrintTo(cell, &exported);
                const auto budgets = nlohmann::json::parse(exported.str()).at("e2e").at("cell_timeout_seconds");
                EXPECT_EQ(budgets.at("AVX512"), 900);
                EXPECT_EQ(budgets.at("AVX2"), expected_avx2);
                EXPECT_EQ(cell.e2e_certification->generation_tokens, 2048);
                EXPECT_EQ(cell.e2e_certification->minimum_prompt_tokens, 4096);
            }
        EXPECT_EQ(cpu_tags, 0u);
        EXPECT_EQ(gpu_tags, 0u);
    }

    /** Both ownership modes expand the identical matrix without sharing mutable plans. */
    TEST(ModelParityDefinition, ProjectionOwnershipRetainsCanonicalMatrixAndControl)
    {
        for (const auto &control_topology : {qwen36::qwen36MoECuda2ExpertOverlayTopology(),
                                           qwen36::qwen36MoERocm2ExpertOverlayTopology()})
        {
            const auto control = qwen36::qwen36MoEParityDefinition(
                control_topology, "/reference", qwen36::qwen36MoEExpertOverlayThresholds());
            auto projection = control;
            projection.topology = qwen36::qwen36MoEProjectionTopology(control_topology);
            const auto before = expandModelParityDefinition(control);
            const auto after = expandModelParityDefinition(projection);
            ASSERT_EQ(before.size(), 24u);
            ASSERT_EQ(after.size(), before.size());
            ASSERT_EQ(control_topology.expert_overlay_plan->domains.size(), 1u);
            EXPECT_EQ(control_topology.expert_overlay_plan->domains.front().routed_compute_policy,
                      RoutedExpertComputePolicy::Apportioned);
            ASSERT_EQ(control_topology.expert_overlay_plan->dense_domains.size(), 1u);
            EXPECT_EQ(control_topology.expert_overlay_plan->dense_domains.front().routed_compute_policy,
                      RoutedExpertComputePolicy::Apportioned);
            for (std::size_t i = 0; i < before.size(); ++i)
            {
                SCOPED_TRACE(after[i].testName());
                EXPECT_NE(before[i].testName(), after[i].testName());
                EXPECT_EQ(before[i].model.reference_directory, after[i].model.reference_directory);
                EXPECT_EQ(before[i].mtp, after[i].mtp);
                EXPECT_EQ(before[i].prefix_restore_geometry, after[i].prefix_restore_geometry);
                ASSERT_TRUE(before[i].expert_overlay);
                ASSERT_TRUE(after[i].expert_overlay);
                EXPECT_EQ(before[i].expert_overlay->owner_order, after[i].expert_overlay->owner_order);
                EXPECT_EQ(before[i].expert_overlay->movement, after[i].expert_overlay->movement);
                const auto config = after[i].toTestConfig();
                ASSERT_TRUE(config.moe_routed_expert_plan);
                EXPECT_EQ(config.moe_routed_expert_plan->domains.front().routed_compute_policy,
                          RoutedExpertComputePolicy::GateUpOwnedDownColumns);
                // The real runner normalizes every declaration of a hardware
                // domain. A routed-only edit used to pass the matrix checks
                // here, then conflict with its copied dense-domain policy
                // before a single model operation could execute.
                auto production = after[i].makeOrchestrationConfig("/model.gguf", 0);
                const auto errors = normalizeMoERoutedExpertPlacementDomains(production);
                ASSERT_TRUE(errors.empty()) << ::testing::PrintToString(errors);
                auto exported = parseE2EArguments(after[i]);
                for (auto *runtime : {&production, &exported})
                {
                    ASSERT_TRUE(normalizeMoERoutedExpertPlacementDomains(*runtime).empty());
                    ASSERT_EQ(runtime->domain_definitions.size(), 1u);
                    EXPECT_EQ(runtime->domain_definitions.front().routed_compute_policy,
                              RoutedExpertComputePolicy::GateUpOwnedDownColumns);
                    ASSERT_TRUE(runtime->moe_routed_expert_plan);
                    const auto &plan = *runtime->moe_routed_expert_plan;
                    ASSERT_EQ(plan.dense_domains.size(), 1u);
                    ASSERT_EQ(plan.domains.size(), 1u);
                    EXPECT_EQ(plan.dense_domains.front().routed_compute_policy,
                              RoutedExpertComputePolicy::GateUpOwnedDownColumns);
                    EXPECT_EQ(plan.domains.front().routed_compute_policy,
                              RoutedExpertComputePolicy::GateUpOwnedDownColumns);
                }
                EXPECT_FALSE(after[i].e2e_certification);
            }
        }
        EXPECT_THROW(qwen36::qwen36MoEProjectionTopology(qwen36::qwen36MoECPU2NodeTPTopology()),
                     std::invalid_argument);
    }

    /** Public auto/benchmark projections must execute the newly tagged ownership mode. */
    TEST(ModelParityDefinition, ProjectionCertificationPreservesAutoComputeIntent)
    {
        for (const auto &topology : {qwen36::qwen36MoECuda2ExpertOverlayTopology(),
                                    qwen36::qwen36MoERocm2ExpertOverlayTopology()})
        {
            auto definition = qwen36::qwen36MoEProjectionParityDefinition(topology, "/reference");
            definition.e2e_certifiable = {{.mtp=ModelParityMTP::DynamicDepth,
                .owner_order=RoutedExpertOwnerOrder::Ordinal,.movement=ModelParityExpertMovement::Dynamic}};
            const auto cells = expandModelParityDefinition(definition);
            ASSERT_EQ(cells.size(), 24u);
            int tagged = 0;
            for (const auto &cell : cells)
            {
                if (!cell.e2e_certification) continue;
                ++tagged;
                EXPECT_EQ(cell.mtp, ModelParityMTP::DynamicDepth);
                ASSERT_TRUE(cell.expert_overlay);
                EXPECT_EQ(cell.expert_overlay->movement, ModelParityExpertMovement::Dynamic);
                EXPECT_EQ(cell.expert_overlay->owner_order, RoutedExpertOwnerOrder::Ordinal);
                EXPECT_EQ(cell.movementEvidence(), ModelParityMovementEvidence::MovementRequired);
                std::ostringstream output;
                PrintTo(cell, &output);
                const auto record = nlohmann::json::parse(output.str());
                EXPECT_EQ(record.at("e2e").at("planning").at("routed_compute"), "gate-up-owned-down-columns");
                for (auto args : {record.at("e2e").at("server_args").get<std::vector<std::string>>(),
                                  modelParityBenchmarkArguments(cell)})
                {
                    args.insert(args.begin(), "llaminar2");
                    std::vector<char *> argv;
                    for (auto &arg : args) argv.push_back(arg.data());
                    const auto runtime = OrchestrationConfigParser{}.parseArgs(argv.size(), argv.data());
                    EXPECT_TRUE(std::holds_alternative<AutomaticOrchestrationRequest>(resolveOrchestrationIntent(runtime)));
                    EXPECT_FALSE(runtime.moe_routed_expert_plan);
                    EXPECT_TRUE(runtime.tp_devices.empty());
                    EXPECT_EQ(runtime.routed_expert_compute_policy, RoutedExpertComputePolicy::Automatic);
                    EXPECT_EQ(std::count(args.begin(), args.end(), "--moe-routed-expert-compute"), 0);
                    EXPECT_TRUE(runtime.mtp.enabled);
                    EXPECT_EQ(runtime.mtp.depth_policy.mode, MTPDepthPolicyMode::Dynamic);
                    EXPECT_EQ(runtime.moe_rebalance.mode, MoERebalanceRuntimeMode::Dynamic);
                }
            }
            EXPECT_EQ(tagged, 1);
            EXPECT_EQ(topology.expert_overlay_plan->domains.front().routed_compute_policy,
                      RoutedExpertComputePolicy::Apportioned);

            auto broken = cells.front();
            auto missing = std::make_shared<MoERoutedExpertPlacementPlan>(*broken.topology.expert_overlay_plan);
            missing->domains.clear();
            broken.topology.expert_overlay_plan = missing;
            EXPECT_THROW((void)modelParityAutomaticRoutedComputePolicy(broken), std::invalid_argument);

            auto unresolved = std::make_shared<MoERoutedExpertPlacementPlan>(*topology.expert_overlay_plan);
            unresolved->domains.front().routed_compute_policy = RoutedExpertComputePolicy::Unspecified;
            broken.topology.expert_overlay_plan = unresolved;
            EXPECT_THROW((void)modelParityAutomaticRoutedComputePolicy(broken), std::invalid_argument);
            unresolved->domains.front().routed_compute_policy = RoutedExpertComputePolicy::Automatic;
            EXPECT_THROW((void)modelParityAutomaticRoutedComputePolicy(broken), std::invalid_argument);

            auto ineligible = std::make_shared<MoERoutedExpertPlacementPlan>(*cells.front().topology.expert_overlay_plan);
            ineligible->domains.front().scope = ExecutionDomainScope::NODE_LOCAL;
            broken.topology.expert_overlay_plan = ineligible;
            EXPECT_THROW((void)modelParityAutomaticPlacementArguments(broken), std::invalid_argument);

            // Tier count is not domain count. Neither a missing tier nor two
            // tiers referencing one domain may certify the single-tier default.
            auto missing_tiers = std::make_shared<MoERoutedExpertPlacementPlan>(*cells.front().topology.expert_overlay_plan);
            missing_tiers->routed_tiers.clear();
            broken.topology.expert_overlay_plan = missing_tiers;
            EXPECT_THROW((void)modelParityAutomaticPlacementArguments(broken), std::invalid_argument);

            auto multiple_tiers = std::make_shared<MoERoutedExpertPlacementPlan>(*cells.front().topology.expert_overlay_plan);
            ASSERT_EQ(multiple_tiers->routed_tiers.size(), 1u);
            auto extra_tier = multiple_tiers->routed_tiers.front();
            extra_tier.name += "_secondary";
            ++extra_tier.priority;
            multiple_tiers->routed_tiers.push_back(std::move(extra_tier));
            broken.topology.expert_overlay_plan = multiple_tiers;
            EXPECT_THROW((void)modelParityAutomaticPlacementArguments(broken), std::invalid_argument);

            auto mixed = std::make_shared<MoERoutedExpertPlacementPlan>(*topology.expert_overlay_plan);
            auto secondary = mixed->domains.front();
            secondary.name = "different_compute_contract";
            secondary.routed_compute_policy = RoutedExpertComputePolicy::GateUpOwnedDownColumns;
            mixed->domains.push_back(std::move(secondary));
            broken.topology.expert_overlay_plan = mixed;
            EXPECT_THROW((void)modelParityAutomaticRoutedComputePolicy(broken), std::invalid_argument);
        }
    }

    TEST(ModelParityDefinition, CPUNodeCertificationRetainsFullMatrixAndOneAuthority)
    {
        auto definition = qwen36::qwen36MoECPU2NodeTPParityDefinition();
        definition.e2e_certifiable = {{.mtp=ModelParityMTP::DynamicDepth,
            .owner_order=RoutedExpertOwnerOrder::Ordinal,.movement=ModelParityExpertMovement::Dynamic}};
        const auto cells = expandModelParityDefinition(definition);
        ASSERT_EQ(cells.size(), 24u);
        std::size_t tagged = 0;
        for (const auto &cell : cells)
        {
            ASSERT_EQ(cell.topology.mpi_ranks, 2);
            if (!cell.e2e_certification) continue;
            ++tagged;
            EXPECT_EQ(cell.mtp, ModelParityMTP::DynamicDepth);
            ASSERT_TRUE(cell.expert_overlay);
            EXPECT_EQ(cell.expert_overlay->movement, ModelParityExpertMovement::Dynamic);
            EXPECT_EQ(cell.expert_overlay->owner_order, RoutedExpertOwnerOrder::Ordinal);
            const auto config = parseE2EArguments(cell);
            ASSERT_TRUE(config.moe_routed_expert_plan);
            const auto &plan = *config.moe_routed_expert_plan;
            ASSERT_EQ(plan.domains.size(), 1u);
            ASSERT_EQ(plan.routed_tiers.size(), 1u);
            EXPECT_EQ(plan.topology, RoutedExpertPlacementTopology::SingleDomain);
            EXPECT_EQ(plan.domains[0].scope, ExecutionDomainScope::NODE_LOCAL);
            EXPECT_EQ(plan.domains[0].participants,
                      (std::vector<GlobalDeviceAddress>{GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)}));
            EXPECT_EQ(config.moe_rebalance.mode, MoERebalanceRuntimeMode::Dynamic);
            EXPECT_EQ(config.mtp.depth_policy.max_depth, 15);
            EXPECT_TRUE(config.prefix_cache.enabled);
        }
        EXPECT_EQ(tagged, 1u);
    }

    TEST(ModelParityDefinition, InitialSingleGPUCertificationSelectsOnlyAdaptiveMTP)
    {
        for (const auto address : {GlobalDeviceAddress::cpu(), GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::rocm(0)})
        {
            const auto topology = qwen36::qwen36SingleDeviceTopology("single", address);
            for (const auto &definition : {
                     qwen38::qwen38DenseParityDefinition(topology, "/references/dense"),
                     qwen36::qwen36MoEParityDefinition(topology, "/references/moe", {})})
            {
                const auto cases = expandModelParityDefinition(definition);
                ASSERT_EQ(cases.size(), 6u);
                std::size_t tagged = 0;
                for (const auto &cell : cases)
                {
                    if (!cell.e2e_certification) continue;
                    ++tagged;
                    EXPECT_EQ(cell.mtp, ModelParityMTP::DynamicDepth);
                    EXPECT_EQ(cell.retained_mtp_draft_capacity, 15);
                    EXPECT_FALSE(cell.expert_overlay.has_value());
                }
                EXPECT_EQ(tagged, 0u);
            }
        }
        for (const auto &topology : {qwen36::qwen36MoECuda2ExpertOverlayTopology(),
                                    qwen36::qwen36MoERocm2ExpertOverlayTopology()})
            EXPECT_TRUE(qwen36::qwen36MoEParityDefinition(topology, "/references/moe", {}).e2e_certifiable.empty());
    }

    TEST(ModelParityDefinition, Qwen38GPUCertificationExportsAdmittedContextForHTTPHarness)
    {
        for (const auto address : {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::rocm(0)})
        {
            const auto topology = qwen36::qwen36SingleDeviceTopology("single", address);
            const auto definition = qwen38::qwen38DenseParityDefinition(topology, "/references/qwen38");
            std::size_t tagged = 0;
            for (const auto &cell : expandModelParityDefinition(definition))
            {
                if (!cell.e2e_certification) continue;
                ++tagged;
                const int expected_context = address.isCUDA() ? 8192 : 32768;
                const int expected_prompt = address.isCUDA() ? 4096 : 16384;
                EXPECT_EQ(cell.e2e_certification->context_length, expected_context);
                EXPECT_EQ(cell.e2e_certification->minimum_prompt_tokens, expected_prompt);
                EXPECT_EQ(cell.e2e_certification->generation_tokens, 2048);
                // The HTTP harness owns context admission; shared runtime argv
                // must not overwrite its E2E geometry with the short HF fixture.
                std::ostringstream exported;
                PrintTo(cell, &exported);
                const auto record = nlohmann::json::parse(exported.str());
                EXPECT_EQ(record.at("e2e").at("context_length"), expected_context);
                EXPECT_EQ(record.at("e2e").at("minimum_prompt_tokens"), expected_prompt);
                EXPECT_EQ(record.at("runtime").at("context_length"), 4096);
                EXPECT_EQ(cell.mtp, ModelParityMTP::DynamicDepth);
            }
            EXPECT_EQ(tagged, 0u);
        }
    }

    TEST(ModelParityDefinition, Qwen38E2ERoundTripsAllMTPPoliciesOnEachBackend)
    {
        for (const auto address : {GlobalDeviceAddress::cpu(), GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::rocm(0)})
        {
            auto topology = makeSingleDeviceTopology();
            topology.participants = {{address, 0}};
            auto definition = qwen38::qwen38DenseParityDefinition(topology, "/references/qwen38");
            definition.e2e_certifiable.clear();
            for (const auto mtp : kCanonicalModelParityMTPPolicies)
                definition.e2e_certifiable.push_back({.mtp = mtp});
            for (const auto &cell : expandModelParityDefinition(definition))
            {
                SCOPED_TRACE(cell.testName());
                const auto expected = cell.makeOrchestrationConfig(cell.model.model_path, 0);
                const auto actual = parseE2EArguments(cell);
                ASSERT_TRUE(actual.device_for_this_rank);
                EXPECT_EQ(actual.device_for_this_rank, expected.device_for_this_rank);
                EXPECT_EQ(actual.activation_precision, "fp32");
                EXPECT_EQ(actual.kv_cache_precision, "fp16");
                EXPECT_EQ(actual.mtp.enabled, cell.mtpEnabled());
                EXPECT_EQ(actual.mtp.graph_capacity_draft_tokens,
                          expected.mtp.graph_capacity_draft_tokens);
                if (cell.mtpEnabled())
                    EXPECT_EQ(actual.mtp.draft_tokens, expected.mtp.draft_tokens);
                EXPECT_EQ(actual.mtp.depth_policy.mode, expected.mtp.depth_policy.mode);
                EXPECT_TRUE(actual.prefix_cache.enabled);
                EXPECT_EQ(actual.prefix_cache.storage_mode, PrefixCacheStorageMode::Tiered);
                EXPECT_EQ(cell.model.transformer_layers, 64);
                EXPECT_NE(cell.model.model_path.find("Qwen3.8-27B-IQ4_XS"), std::string::npos);
            }
        }
    }

    TEST(ModelParityDefinition, E2EOverlayRoundTripPreservesBothPlacementAxesAndEconomics)
    {
        for (auto topology : {qwen36::qwen36MoECuda2ExpertOverlayTopology(), qwen36::qwen36MoERocm2ExpertOverlayTopology()})
        {
            auto definition = qwen36::qwen36MoEParityDefinition(topology, "/references/moe", {});
            definition.e2e_certifiable.clear();
            for (const auto &policy : kCanonicalModelParityExpertOverlayPolicies)
                definition.e2e_certifiable.push_back({
                    .owner_order = policy.owner_order, .movement = policy.movement});
            for (const auto &cell : expandModelParityDefinition(definition))
            {
                if (!cell.e2e_certification) continue;
                SCOPED_TRACE(cell.testName());
                const auto expected = cell.makeOrchestrationConfig(cell.model.model_path, 0);
                const auto actual = parseE2EArguments(cell);
                ASSERT_TRUE(actual.moe_routed_expert_plan);
                const auto &plan = *actual.moe_routed_expert_plan;
                EXPECT_EQ(plan.owner_order, cell.expert_overlay->owner_order);
                EXPECT_EQ(plan.residency_policy, expected.moe_routed_expert_plan->residency_policy);
                EXPECT_EQ(plan.domains.size(), topology.expert_overlay_plan->domains.size());
                EXPECT_EQ(plan.domains[0].participants, topology.expert_overlay_plan->domains[0].participants);
                EXPECT_EQ(plan.domains[0].backend, topology.expert_overlay_plan->domains[0].backend);
                EXPECT_EQ(actual.moe_rebalance.mode, expected.moe_rebalance.mode);
                EXPECT_EQ(actual.moe_rebalance.window_size, expected.moe_rebalance.window_size);
                EXPECT_EQ(actual.moe_rebalance.migration_transfer_slots, expected.moe_rebalance.migration_transfer_slots);
                EXPECT_EQ(actual.moe_rebalance.dynamic_min_improvement_per_mille, expected.moe_rebalance.dynamic_min_improvement_per_mille);
            }
        }
    }

    /** @test Ngram modes multiply only explicitly opted-in real-model definitions. */
    TEST(ModelParityDefinition, FlashNextNgramAxisIsTypedAndIndependent)
    {
        auto definition = qwen4exp::qwen4ExpMainParityDefinition(
            makeSingleDeviceTopology(), "/references/exact-qwen4exp");
        const auto cases = expandModelParityDefinition(definition);
        ASSERT_EQ(cases.size(), 2u);
        std::set<ImmutableRowStoragePreference> modes;
        for (const auto &cell : cases)
        {
            ASSERT_TRUE(cell.ngram_table_policy.has_value());
            modes.insert(cell.ngram_table_policy->storage);
            OrchestrationConfig config;
            cell.applyRuntimePolicy(config);
            EXPECT_EQ(config.ngram_table_policy, *cell.ngram_table_policy);
            EXPECT_EQ(parseE2EArguments(cell).ngram_table_policy, *cell.ngram_table_policy)
                << "Runtime export must preserve the independent native storage cell";
            EXPECT_NE(cell.testName().find(cell.ngram_table_policy->storage == ImmutableRowStoragePreference::RAM
                ? "NgramRAM" : "NgramMmap"), std::string::npos);
        }
        EXPECT_EQ(modes.size(), 2u);
        definition.features.ngram_storage.clear();
        const auto ordinary = expandModelParityDefinition(definition);
        ASSERT_EQ(ordinary.size(), 1u);
        EXPECT_FALSE(ordinary.front().ngram_table_policy.has_value());
        definition.features.ngram_storage = {ImmutableRowTablePolicy{}, ImmutableRowTablePolicy{}};
        EXPECT_THROW(expandModelParityDefinition(definition), std::invalid_argument);
    }

    /** @test Benchmark projection preserves native storage/window policy and ordinary model absence. */
    TEST(ModelParityDefinition, BenchmarkNgramStorageProjectionIsLossless)
    {
        auto definition = makeDefinition(makeSingleDeviceTopology());
        definition.e2e_certifiable = {{}};
        const std::array storagePolicies{
            ImmutableRowTablePolicy{.storage = ImmutableRowStoragePreference::Automatic, .window_bytes = 65536, .window_count = 2},
            ImmutableRowTablePolicy{.storage = ImmutableRowStoragePreference::VRAM, .window_bytes = 65536, .window_count = 3},
            ImmutableRowTablePolicy{.storage = ImmutableRowStoragePreference::RAM, .window_bytes = 131072, .window_count = 7},
            ImmutableRowTablePolicy{.storage = ImmutableRowStoragePreference::MemoryMapped, .window_bytes = 262144, .window_count = 11},
        };
        std::vector<std::vector<std::string>> projections;
        for (const auto &policy : storagePolicies)
        {
            // Certification selects exactly one cell. Exercise each storage
            // policy independently rather than making that selection ambiguous.
            definition.features.ngram_storage = {policy};
            const auto cells = expandModelParityDefinition(definition);
            ASSERT_EQ(cells.size(), 1u);
            const auto &cell = cells.front();
            ASSERT_TRUE(cell.e2e_certification);
            ASSERT_TRUE(cell.ngram_table_policy);
            auto args = modelParityBenchmarkArguments(cell);
            projections.push_back(args);
            EXPECT_EQ(std::count(args.begin(), args.end(), "--ngram-storage"), 1);
            EXPECT_EQ(std::count(args.begin(), args.end(), "--ngram-mmap-window-bytes"), 1);
            EXPECT_EQ(std::count(args.begin(), args.end(), "--ngram-mmap-window-count"), 1);
            args.insert(args.begin(), "llaminar2");
            std::vector<char *> argv;
            for (auto &arg : args) argv.push_back(arg.data());
            const auto actual = OrchestrationConfigParser{}.parseArgs(
                static_cast<int>(argv.size()), argv.data());
            EXPECT_EQ(actual.ngram_table_policy, *cell.ngram_table_policy);
            EXPECT_EQ(actual.ngram_table_policy, parseE2EArguments(cell).ngram_table_policy);
            EXPECT_FALSE(actual.mtp.enabled);
        }
        EXPECT_NE(projections[0], projections[1]);
        EXPECT_NE(projections[2], projections[3]);
        EXPECT_EQ((std::set<std::vector<std::string>>(projections.begin(),projections.end())).size(),4u);
        definition.features.ngram_storage.clear();
        const auto ordinary = expandModelParityDefinition(definition);
        ASSERT_EQ(ordinary.size(), 1u);
        const auto args = modelParityBenchmarkArguments(ordinary.front());
        for (const auto *flag : {"--ngram-storage", "--ngram-mmap-window-bytes", "--ngram-mmap-window-count"})
            EXPECT_EQ(std::count(args.begin(), args.end(), flag), 0);
    }

    /** @test Requested modes export totally while original RAM/mmap identities stay byte-exact. */
    TEST(ModelParityDefinition, RequestedNgramModesKeepDistinctStableIdentities)
    {
        auto definition = makeDefinition(makeSingleDeviceTopology());
        definition.features.ngram_storage = {
            {.storage = ImmutableRowStoragePreference::Automatic},
            {.storage = ImmutableRowStoragePreference::VRAM},
            {.storage = ImmutableRowStoragePreference::RAM},
            {.storage = ImmutableRowStoragePreference::MemoryMapped}};
        const auto cells = expandModelParityDefinition(definition);
        ASSERT_EQ(cells.size(), 4u);
        std::set<std::string> names;
        for (const auto &cell : cells)
        {
            ASSERT_TRUE(cell.ngram_table_policy);
            names.insert(cell.testName());
            EXPECT_EQ(parseE2EArguments(cell).ngram_table_policy, *cell.ngram_table_policy);
            EXPECT_NE(cell.testName().find(ngramStorageTestName(cell.ngram_table_policy->storage)), std::string::npos);
        }
        EXPECT_EQ(names.size(), 4u);
        EXPECT_EQ(ngramStorageTestName(ImmutableRowStoragePreference::RAM), "NgramRAM_");
        EXPECT_EQ(ngramStorageTestName(ImmutableRowStoragePreference::MemoryMapped), "NgramMmap_");
        EXPECT_THROW(ngramStorageTestName(static_cast<ImmutableRowStoragePreference>(255)), std::invalid_argument);
    }

} // namespace llaminar2::test::parity

namespace llaminar2::test::parity {
/** @test New adaptive request identities retain exact ceilings/policy, without relabeling approved whole-tier cells. */
TEST(ModelParityDefinition, HostAdaptiveRamSsdArgumentsAndIdentitiesAreLossless)
{
    auto definition=makeDefinition(makeSingleDeviceTopology());
    ImmutableRowTablePolicy zero{ImmutableRowStoragePreference::HostAdaptiveRAMSSD,131072,7};
    auto bounded=zero;bounded.host_adaptive={17,65536,{.aging_accesses=97,.protected_numerator=2,.protected_denominator=5}};
    auto bytes=bounded;++bytes.host_adaptive.cache_physical_byte_limit;
    auto rows=bounded;++rows.host_adaptive.maximum_cache_rows;
    auto policy=bounded;++policy.host_adaptive.policy.aging_accesses;
    definition.features.ngram_storage={zero,bounded,bytes,rows,policy};
    const auto cells=expandModelParityDefinition(definition);ASSERT_EQ(cells.size(),5u);
    std::set<std::string> names;
    for(const auto &cell:cells)
    {
        ASSERT_TRUE(cell.ngram_table_policy);EXPECT_TRUE(cell.ngram_table_policy->isHostAdaptive());
        names.insert(cell.testName());EXPECT_EQ(parseE2EArguments(cell).ngram_table_policy,*cell.ngram_table_policy);
        EXPECT_NE(cell.testName().find("NgramHostAdaptiveRAMSSD_"),std::string::npos);
        auto single=definition;single.features.ngram_storage={*cell.ngram_table_policy};single.e2e_certifiable={{}};
        const auto certified=expandModelParityDefinition(single);ASSERT_EQ(certified.size(),1u);
        auto args=modelParityBenchmarkArguments(certified.front());
        for(const auto *flag:{"--ngram-cache-max-rows","--ngram-cache-bytes","--ngram-cache-aging-accesses",
            "--ngram-cache-protected-numerator","--ngram-cache-protected-denominator"})
            EXPECT_EQ(std::count(args.begin(),args.end(),flag),1);
        args.insert(args.begin(),"llaminar2");std::vector<char *> argv;
        for(auto &arg:args)argv.push_back(arg.data());
        EXPECT_EQ(OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()),argv.data()).ngram_table_policy,
            *cell.ngram_table_policy);
    }
    EXPECT_EQ(names.size(),5u);
    definition.features.ngram_storage={bounded,bounded};
    EXPECT_THROW((void)expandModelParityDefinition(definition),std::invalid_argument);
    EXPECT_EQ(ngramStorageTestName(ImmutableRowTablePolicy{ImmutableRowStoragePreference::Automatic}),"NgramAuto_");
    EXPECT_EQ(ngramStorageTestName(ImmutableRowTablePolicy{ImmutableRowStoragePreference::VRAM}),"NgramVRAM_");
    EXPECT_EQ(ngramStorageTestName(ImmutableRowTablePolicy{ImmutableRowStoragePreference::RAM}),"NgramRAM_");
    EXPECT_EQ(ngramStorageTestName(ImmutableRowTablePolicy{ImmutableRowStoragePreference::MemoryMapped}),"NgramMmap_");
}
} // namespace llaminar2::test::parity

namespace llaminar2::test::parity {
namespace {
/** @return Existing whole-tier requests and two distinct explicit adaptive profiles, with no new test mode enum. */
std::vector<ImmutableRowTablePolicy> e2eNgramProfiles()
{
    ImmutableRowTablePolicy zero{ImmutableRowStoragePreference::HostAdaptiveRAMSSD,131072,7};
    auto bounded=zero;
    bounded.host_adaptive={64,1048576,{.aging_accesses=97,.protected_numerator=2,.protected_denominator=5}};
    return {{ImmutableRowStoragePreference::Automatic},{ImmutableRowStoragePreference::VRAM},
        {ImmutableRowStoragePreference::RAM},{ImmutableRowStoragePreference::MemoryMapped},zero,bounded};
}
/** @return Parse the actual canonical discovery/export argv, without executing a server or resolving capacity. */
OrchestrationConfig parseE2ENgramArguments(std::vector<std::string> args)
{
    args.insert(args.begin(),"llaminar2");std::vector<char *> argv;
    for(auto &argument:args)argv.push_back(argument.data());
    return OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()),argv.data());
}
}
/** @test Exact storage tags change only eligibility; all canonical discovery/HTTP/benchmark projections retain the request. */
TEST(ModelParityDefinition, E2ENgramSelectionPreservesInventoryAndExportRoundTrips)
{
    auto definition=makeDefinition(makeSingleDeviceTopology());
    definition.features.ngram_storage=e2eNgramProfiles();
    const auto original=expandModelParityDefinition(definition);
    ASSERT_EQ(original.size(),6u);
    for(const auto &policy:definition.features.ngram_storage)
        definition.e2e_certifiable.push_back({.ngram_table_policy=policy});
    const auto selected=expandModelParityDefinition(definition);
    ASSERT_EQ(selected.size(),original.size());std::set<std::string> names;
    for(std::size_t i=0;i<selected.size();++i)
    {
        const auto &cell=selected[i];ASSERT_TRUE(cell.ngram_table_policy);
        ASSERT_TRUE(cell.e2e_certification);EXPECT_FALSE(original[i].e2e_certification);
        EXPECT_EQ(cell.testName(),original[i].testName());EXPECT_TRUE(names.insert(cell.testName()).second);
        EXPECT_EQ(cell.ngram_table_policy,original[i].ngram_table_policy);
        EXPECT_EQ(parseE2EArguments(cell).ngram_table_policy,*cell.ngram_table_policy);
        std::ostringstream output;PrintTo(cell,&output);
        const auto record=nlohmann::json::parse(output.str());
        ASSERT_FALSE(record.at("e2e").is_null());ASSERT_FALSE(record.at("benchmark").is_null());
        EXPECT_EQ(record.at("id"),cell.testName());
        for(const auto &args:{record.at("runtime").at("server_args").get<std::vector<std::string>>(),
            record.at("e2e").at("server_args").get<std::vector<std::string>>(),
            record.at("benchmark").at("args").get<std::vector<std::string>>()})
            EXPECT_EQ(parseE2ENgramArguments(args).ngram_table_policy,*cell.ngram_table_policy);
    }
    EXPECT_EQ(names.size(),6u);
}
/** @test A selector resolves one exact profile while every unselected mathematical cell is retained. */
TEST(ModelParityDefinition, E2ENgramSelectionTagsOnlyExactTypedProfile)
{
    for(const auto &policy:e2eNgramProfiles())
    {
        auto definition=makeDefinition(makeSingleDeviceTopology());
        definition.features.ngram_storage=e2eNgramProfiles();
        definition.e2e_certifiable={{.ngram_table_policy=policy}};
        const auto cells=expandModelParityDefinition(definition);ASSERT_EQ(cells.size(),6u);
        std::size_t selected=0;
        for(const auto &cell:cells)
        {
            ASSERT_TRUE(cell.ngram_table_policy);
            EXPECT_EQ(cell.e2e_certification.has_value(),*cell.ngram_table_policy==policy);
            if(cell.e2e_certification)++selected;
        }
        EXPECT_EQ(selected,1u);
    }
}
/** @test Missing, ambiguous and overlapping storage tags fail instead of choosing a default or erasing adaptive identity. */
TEST(ModelParityDefinition, E2ENgramSelectionRejectsMissingAmbiguousAndOverlappingProfiles)
{
    auto definition=makeDefinition(makeSingleDeviceTopology());
    definition.features.ngram_storage=e2eNgramProfiles();
    ASSERT_EQ(expandModelParityDefinition(definition).size(),6u);
    definition.e2e_certifiable={{}};
    EXPECT_THROW((void)expandModelParityDefinition(definition),std::invalid_argument);
    const auto policy=e2eNgramProfiles().back();
    definition.features.ngram_storage={policy};
    definition.e2e_certifiable={{.ngram_table_policy=policy},{.ngram_table_policy=policy}};
    EXPECT_THROW((void)expandModelParityDefinition(definition),std::invalid_argument);
    definition.e2e_certifiable={{},{.ngram_table_policy=policy}};
    EXPECT_THROW((void)expandModelParityDefinition(definition),std::invalid_argument);
    definition.e2e_certifiable={{.ngram_table_policy=policy},{}};
    EXPECT_THROW((void)expandModelParityDefinition(definition),std::invalid_argument);
    definition.features.ngram_storage.clear();
    definition.e2e_certifiable={{.ngram_table_policy=policy}};
    EXPECT_THROW((void)expandModelParityDefinition(definition),std::invalid_argument);
    definition.features.ngram_storage={{ImmutableRowStoragePreference::RAM}};
    definition.e2e_certifiable={{.ngram_table_policy=ImmutableRowTablePolicy{ImmutableRowStoragePreference::MemoryMapped}}};
    EXPECT_THROW((void)expandModelParityDefinition(definition),std::invalid_argument);
}
/** @test Every original production request field participates even if mode or eventual admitted slots could coincide. */
TEST(ModelParityDefinition, E2ENgramSelectionRejectsWindowCeilingAndReplacementDrift)
{
    const auto exact=e2eNgramProfiles().back();
    std::vector<ImmutableRowTablePolicy> foreign;
    auto changed=exact;changed.window_bytes*=2;foreign.push_back(changed);
    changed=exact;++changed.window_count;foreign.push_back(changed);
    changed=exact;++changed.host_adaptive.maximum_cache_rows;foreign.push_back(changed);
    changed=exact;++changed.host_adaptive.cache_physical_byte_limit;foreign.push_back(changed);
    changed=exact;++changed.host_adaptive.policy.aging_accesses;foreign.push_back(changed);
    changed=exact;--changed.host_adaptive.policy.protected_numerator;foreign.push_back(changed);
    changed=exact;++changed.host_adaptive.policy.protected_denominator;foreign.push_back(changed);
    auto definition=makeDefinition(makeSingleDeviceTopology());definition.features.ngram_storage={exact};
    for(const auto &policy:foreign)
    {
        EXPECT_NO_THROW(policy.validate());
        definition.e2e_certifiable={{.ngram_table_policy=policy}};
        EXPECT_THROW((void)expandModelParityDefinition(definition),std::invalid_argument);
    }
    auto invalid=exact;invalid.storage=static_cast<ImmutableRowStoragePreference>(255);
    definition.e2e_certifiable={{.ngram_table_policy=invalid}};
    EXPECT_THROW((void)expandModelParityDefinition(definition),std::invalid_argument);
    invalid=exact;invalid.window_count=0;definition.e2e_certifiable={{.ngram_table_policy=invalid}};
    EXPECT_THROW((void)expandModelParityDefinition(definition),std::invalid_argument);
    invalid=exact;invalid.storage=ImmutableRowStoragePreference::MemoryMapped;
    definition.e2e_certifiable={{.ngram_table_policy=invalid}};
    EXPECT_THROW((void)expandModelParityDefinition(definition),std::invalid_argument);
}
/** @test Legacy omission remains exact-one only, and current QFN definitions acquire no HTTP/benchmark eligibility. */
TEST(ModelParityDefinition, E2ENgramSelectionPreservesLegacyAndUnqualifiedQFNInventories)
{
    auto legacy=makeDefinition(makeSingleDeviceTopology());
    const auto ordinary=expandModelParityDefinition(legacy);ASSERT_EQ(ordinary.size(),1u);
    legacy.e2e_certifiable={{}};const auto tagged=expandModelParityDefinition(legacy);
    ASSERT_EQ(tagged.size(),1u);EXPECT_EQ(tagged.front().testName(),ordinary.front().testName());
    EXPECT_TRUE(tagged.front().e2e_certification);EXPECT_FALSE(tagged.front().ngram_table_policy);
    for(const auto &policy:e2eNgramProfiles())
    {
        legacy.features.ngram_storage={policy};
        const auto one=expandModelParityDefinition(legacy);ASSERT_EQ(one.size(),1u);
        EXPECT_TRUE(one.front().e2e_certification);EXPECT_EQ(one.front().ngram_table_policy,policy);
    }
    const auto qfn=qwen4exp::qwen4ExpMainParityDefinition(makeSingleDeviceTopology(),"/references/exact-qwen4exp");
    EXPECT_TRUE(qfn.e2e_certifiable.empty());const auto cells=expandModelParityDefinition(qfn);
    ASSERT_EQ(cells.size(),2u);
    for(const auto &cell:cells)
    {
        EXPECT_FALSE(cell.e2e_certification);ASSERT_TRUE(cell.ngram_table_policy);
        EXPECT_TRUE(cell.ngram_table_policy->storage==ImmutableRowStoragePreference::RAM ||
            cell.ngram_table_policy->storage==ImmutableRowStoragePreference::MemoryMapped);
        std::ostringstream output;PrintTo(cell,&output);const auto record=nlohmann::json::parse(output.str());
        EXPECT_TRUE(record.at("e2e").is_null());EXPECT_TRUE(record.at("benchmark").is_null());
    }
}
} // namespace llaminar2::test::parity

namespace llaminar2::test::parity {
/** @test Request/export identity distinguishes explicit sharding without adding any model certificate. */
TEST(ModelParityDefinition, FixedHeadNgramDistributionHasDistinctLosslessExportIdentity)
{
    ImmutableRowTablePolicy ordinary{ImmutableRowStoragePreference::VRAM};auto sharded=ordinary;
    sharded.distribution=ImmutableRowTableDistribution::FixedHeadSharded;
    EXPECT_EQ(ngramStorageTestName(ordinary),"NgramVRAM_");
    EXPECT_NE(ngramStorageTestName(ordinary),ngramStorageTestName(sharded));
    ModelParityCase cell;cell.ngram_table_policy=sharded;
    EXPECT_EQ(parseE2ENgramArguments(modelParityNgramStorageArguments(cell)).ngram_table_policy,sharded);
    cell.ngram_table_policy=ordinary;
    const auto args=modelParityNgramStorageArguments(cell);
    EXPECT_EQ(std::find(args.begin(),args.end(),"--ngram-distribution"),args.end());
    EXPECT_EQ(parseE2ENgramArguments(args).ngram_table_policy,ordinary);
}
}

namespace llaminar2::test::parity {
/** @test Pipeline stage policy axes retain canonical expansion and real discovery/execution namespaces. */
TEST(ModelParityDefinition, PipelineExpertAxesPreserveSelectedOriginalMembership)
{
    ModelParityDefinition definition;
    definition.model = makeModelDefinition(15);
    definition.model.attention_heads = 32;
    definition.model.kv_heads = 8;
    definition.features.mtp = ModelParityAxisProfile::Standard;
    definition.dynamic_rebalance = makeDefinition(makeSingleDeviceTopology(),15).dynamic_rebalance;
    definition.topology = {.test_id="ObservedNative_EP4_EP4",
        .kind=ModelParityTopologyKind::RankLocalPipelineParallel,
        .collective=Collective::RCCL,.mpi_ranks=2,
        .pipeline_stage_sizes={4,4},.pipeline_weights={1.0f,1.0f},
        .pipeline_tensor_parallel_collectives={Collective::RCCL,Collective::RCCL},
        .execution_rank_selection=ExecutionRankSelection({1}),
        .pipeline_routed_compute_policies={RoutedExpertComputePolicy::Apportioned,
            RoutedExpertComputePolicy::GateUpOwnedDownColumns}};
    for(const int ordinal:{0,2,3,5,6,8,9,12})
        definition.topology.participants.push_back({GlobalDeviceAddress::rocm(ordinal),0});
    const auto cells=expandModelParityDefinition(definition);
    ASSERT_EQ(cells.size(),24u); // Four normal owner/movement policies x all six capable-model MTP modes.
    std::set<ModelParityMTP> mtp_modes;
    for(const auto &cell:cells) {
        mtp_modes.insert(cell.mtp);
        ASSERT_TRUE(cell.expert_overlay);
        const auto config=cell.makeOrchestrationConfig(cell.model.model_path,0);
        EXPECT_EQ(config.mpi_procs,2);
        ASSERT_TRUE(config.execution_rank_selection);
        EXPECT_EQ(config.execution_rank_selection->discoveryRanks(),std::vector<int>{1});
        EXPECT_EQ(config.planning_mode,OrchestrationPlanningMode::Apply);
        EXPECT_FALSE(config.moe_routed_expert_plan); // Independent stages own independent real authorities.
        ASSERT_EQ(config.domain_definitions.size(),2u);
        for(std::size_t stage=0;stage<2;++stage) {
            const auto &domain=config.domain_definitions[stage];
            EXPECT_EQ(domain.owner_rank,0);
            EXPECT_EQ(domain.devices.size(),4u);
            EXPECT_EQ(domain.routed_compute_policy,definition.topology.pipeline_routed_compute_policies[stage]);
            EXPECT_EQ(domain.routed_phase_policy,RoutedExpertPhasePolicy::Uniform);
        }
        EXPECT_EQ(config.routed_expert_owner_order,cell.expert_overlay->owner_order);
        EXPECT_EQ(config.moe_rebalance.mode,cell.expert_overlay->movement==ModelParityExpertMovement::Dynamic
            ? MoERebalanceRuntimeMode::Dynamic:MoERebalanceRuntimeMode::Off);
        EXPECT_EQ(cell.toTestConfig().mpi_ranks,1);
        EXPECT_EQ(cell.requiresCanonicalTPAllreduceMTPDiagnostics(),cell.mtpEnabled());
        EXPECT_TRUE(config.prefix_cache.enabled);
    }
    EXPECT_EQ(mtp_modes.size(),kCanonicalModelParityMTPPolicies.size());
    auto bad=definition;bad.topology.pipeline_routed_compute_policies.pop_back();
    EXPECT_THROW((void)expandModelParityDefinition(bad),std::invalid_argument);
    bad=definition;bad.topology.expert_overlay_plan=makeOverlayPlan();
    EXPECT_THROW((void)expandModelParityDefinition(bad),std::invalid_argument);
    bad=definition;bad.topology.execution_rank_selection=ExecutionRankSelection({2});
    EXPECT_THROW((void)expandModelParityDefinition(bad),std::invalid_argument);
}
/** @test Selecting a GPU owner never silently removes an authored multisocket CPU participant. */
TEST(ModelParityDefinition, ExecutionSelectionCannotHideDeclaredCPUSocketMembers)
{
    ModelParityDefinition definition;
    definition.model=makeModelDefinition();
    definition.topology={.test_id="CPUOriginalTwoSockets",
        .kind=ModelParityTopologyKind::NodeTensorParallel,
        .participants={{GlobalDeviceAddress::cpu(7),0},{GlobalDeviceAddress::cpu(11),1}},
        .collective=Collective::MPI,.mpi_ranks=2,
        .execution_rank_selection=ExecutionRankSelection({1})};
    EXPECT_THROW((void)expandModelParityDefinition(definition),std::invalid_argument);
    definition.topology.execution_rank_selection=ExecutionRankSelection({0,1});
    EXPECT_NO_THROW((void)expandModelParityDefinition(definition));
}
} // namespace llaminar2::test::parity

namespace llaminar2::test::parity {
/** @test Unbound ISA requests contain no fake GPU addresses; original membership resolves only after observation. */
TEST(ModelParityDefinition, ObservedPipelineBindsOriginalISAAndRejectsInventedParticipants)
{
    ModelParityDefinition definition;
    definition.model=makeModelDefinition();
    definition.dynamic_rebalance=makeDefinition(makeSingleDeviceTopology()).dynamic_rebalance;
    definition.topology={.test_id="ROCm_Observed_EP4_EP4_2xMPI",
        .kind=ModelParityTopologyKind::RankLocalPipelineParallel,
        .collective=Collective::RCCL,.mpi_ranks=2,.pipeline_stage_sizes={4,4},
        .pipeline_tensor_parallel_collectives={Collective::RCCL,Collective::RCCL},
        .observed_native_pipeline=ModelParityObservedNativePipeline{DeviceType::ROCm,"gfx906"},
        .pipeline_routed_compute_policies={RoutedExpertComputePolicy::Apportioned,RoutedExpertComputePolicy::Apportioned}};
    const auto cells=expandModelParityDefinition(definition);
    ASSERT_EQ(cells.size(),4u);
    for(const auto& cell:cells) {
        EXPECT_TRUE(cell.topology.participants.empty());
        EXPECT_THROW((void)cell.toTestConfig(),std::logic_error);
        EXPECT_THROW((void)cell.makeOrchestrationConfig(cell.model.model_path,0),std::logic_error);
    }
    ClusterInventory observed;observed.world_size=2;
    for(int rank=0;rank<2;++rank) {
        RankInventory owner;owner.rank=rank;owner.hostname="original-host";owner.node_id=0;
        owner.cpu.numa_node=rank?11:7;
        for(const int ordinal:{0,2,3,4,5,6,8,9,12}) {
            DeviceInfo gpu;gpu.type=DeviceType::ROCm;gpu.local_device_id=ordinal;gpu.numa_node=11;
            gpu.uuid="physical-"+std::to_string(ordinal);gpu.native_isa=ordinal==3?"gfx1100":"gfx906:sramecc+";
            owner.gpus.push_back(gpu);
        }
        owner.p2p_rocm_count=9;owner.p2p_rocm.assign(81,true);observed.ranks.push_back(owner);
    }
    for(int replay=0;replay<20;++replay) {
        const auto bound=definition.topology.bindObservedPipeline(observed);
        ASSERT_TRUE(bound.execution_rank_selection);
        EXPECT_EQ(bound.execution_rank_selection->discoveryRanks(),std::vector<int>{1});
        EXPECT_EQ(bound.mpi_ranks,2);EXPECT_EQ(bound.executionRankCount(),1);
        ASSERT_EQ(bound.participants.size(),8u);
        for(const auto& participant:bound.participants) {
            EXPECT_EQ(participant.world_rank,0);EXPECT_EQ(participant.address.numa_node,11);
            EXPECT_NE(participant.address.device_ordinal,3);
        }
        auto concrete=definition;concrete.topology=bound;
        EXPECT_NO_THROW((void)expandModelParityDefinition(concrete));
        EXPECT_THROW((void)bound.bindObservedPipeline(observed),std::invalid_argument);
    }
    auto fake=definition;fake.topology.participants.push_back({GlobalDeviceAddress::rocm(0),0});
    EXPECT_THROW((void)expandModelParityDefinition(fake),std::invalid_argument);
    auto duplicate=observed;duplicate.ranks[1].gpus.front().uuid=duplicate.ranks[1].gpus.back().uuid;
    EXPECT_THROW((void)definition.topology.bindObservedPipeline(duplicate),std::invalid_argument);
    auto oversized=definition.topology;oversized.pipeline_stage_sizes={5,4};
    EXPECT_THROW((void)oversized.bindObservedPipeline(observed),std::invalid_argument);
}
/** @test QFN keeps its actual retained3 source dimension without advertising numerical MTP capability. */
TEST(ModelParityDefinition, ObservedQFNPipelinePreservesNormalSourceAxesAndRetained3)
{
    const auto& seeds=qwen4exp::qwen4ExpObservedMI50PipelineSeeds();
    const auto& cells=qwen4exp::qwen4ExpObservedMI50PipelineSourceCases();
    EXPECT_EQ(seeds.size(),8u);EXPECT_EQ(cells.size(),32u);
    std::set<ModelParityMTP> modes;
    for(const auto& cell:cells) {
        modes.insert(cell.mtp);EXPECT_TRUE(cell.topology.needsObservedPipelineBinding());
        EXPECT_TRUE(cell.topology.participants.empty());
        EXPECT_EQ(cell.topology.pipeline_stage_sizes,std::vector<int>({4,4}));
        EXPECT_TRUE(cell.expert_overlay.has_value());
        EXPECT_EQ(cell.retained_mtp_draft_capacity,cell.mtpEnabled()?3:0);
        EXPECT_EQ(cell.model.maximum_mtp_draft_depth,cell.mtpEnabled()?3:0);
        EXPECT_EQ(bool(cell.model.shared_predictor),cell.mtpEnabled());
        EXPECT_EQ(cell.requiresCanonicalTPAllreduceMTPDiagnostics(),cell.mtpEnabled());
    }
    EXPECT_EQ(modes,std::set<ModelParityMTP>({ModelParityMTP::Off,ModelParityMTP::Depth1,
        ModelParityMTP::Depth3,ModelParityMTP::DynamicDepth}));
}

/** @test The Q7 native fixed VRAM request declares all roles without physical addresses or certification. */
TEST(ModelParityDefinition, ObservedQFNFixedVRAMPreservesSourceAndExactAxes)
{
    const auto& ordinary=qwen4exp::qwen4ExpObservedMI50FixedVRAMCases();
    const auto& source=qwen4exp::qwen4ExpObservedMI50FixedVRAMSourceCases();
    const auto& exact=qwen4exp::qwen4ExpObservedMI50FixedVRAMExactCases();
    ASSERT_EQ(ordinary.size(),4u);ASSERT_EQ(source.size(),16u);ASSERT_EQ(exact.size(),12u);
    std::set<std::string> names;
    for(const auto& cell:source) {
        EXPECT_TRUE(names.insert(cell.testName()).second);
        EXPECT_EQ(cell.inventory_role,ModelParityInventoryRole::NumericalDiagnostic);
        EXPECT_FALSE(cell.e2e_certification);
        EXPECT_TRUE(cell.topology.needsObservedPipelineBinding());
        ASSERT_TRUE(cell.ngram_table_policy);
        EXPECT_EQ(cell.ngram_table_policy->storage,ImmutableRowStoragePreference::VRAM);
        EXPECT_TRUE(cell.ngram_table_policy->isFixedHeadSharded());
        EXPECT_EQ(cell.retained_mtp_draft_capacity,cell.mtpEnabled()?3:0);
        EXPECT_EQ(bool(cell.model.shared_predictor),cell.mtpEnabled());
        EXPECT_THROW((void)cell.makeOrchestrationConfig(cell.model.model_path,0),std::logic_error);
        std::ostringstream stream;PrintTo(cell,&stream);
        const auto exported=nlohmann::json::parse(stream.str());
        const auto& runtime=exported.at("runtime");
        EXPECT_EQ(runtime.at("configuration_policy"),"observed_pipeline_binding_required_v1");
        EXPECT_EQ(runtime.at("observed_pipeline_request").at("stage_sizes"),nlohmann::json({4,4}));
        EXPECT_FALSE(runtime.contains("server_args"));
        EXPECT_FALSE(runtime.contains("configuration_document"));
        EXPECT_FALSE(exported.contains("diagnostic_benchmark"));
    }
    for(const auto& cell:exact)EXPECT_TRUE(cell.mtpEnabled());
}

/** @test Useful native Q7 traffic follows original storage and reader roles, including uneven contributions. */
TEST(ModelParityDefinition, ObservedQFNFixedVRAMTerminalReceiptsUseLiveExtents)
{
    namespace native=::llaminar2::qwen4exp;
    const auto r0=DeviceId::rocm(0),r1=DeviceId::rocm(2),r2=DeviceId::rocm(4),remote=DeviceId::rocm(7);
    const std::vector<std::vector<PhysicalMemoryAllocatorIdentity>> stages{
        {{0,r0},{0,r1},{0,r2}},{{0,remote}}};
    const auto projection=ImmutableFixedHeadPipelineProjection::checked(0,0,8,32,stages);
    constexpr size_t row_bytes=90;
    std::vector<PerfStatRecord> records;
    const auto append=[&](DeviceId device,const native::FixedHeadPipelineTerminalTotals& values) {
        for(size_t metric=0;metric<values.size();++metric) {
            PerfStatRecord record;
            record.kind=PerfStatRecord::Kind::Counter;record.count=1;record.sequence_word_count=1;
            record.domain="immutable_lookup";record.name=native::kFixedHeadPipelineTerminalMetrics[metric];
            record.device=device.to_string();record.phase=native::kFixedHeadPipelineTerminalPhase;
            record.tags={{"authority","pipeline_generation_terminal"},{"request","0"}};
            record.value=static_cast<double>(values[metric]);
            records.push_back(std::move(record));
        }
    };
    // Four transactions include one empty prefix. Actual M=7 owns two IDs
    // per device; one reader also assembles the remote range. Uneven gather
    // attribution may forward another reader's bytes, but its sum is exact.
    append(r0,{4,14,1260,0,112,0,4320,8});
    append(r1,{4,14,1260,0,0,0,3240,0});
    append(r2,{4,14,1260,0,0,0,2520,0});
    append(remote,{4,14,1260,0,0,1260,0,8});
    EXPECT_NO_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(records,projection,row_bytes));
    auto invalid=records;
    invalid.pop_back();
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(invalid,projection,row_bytes),std::invalid_argument);
    invalid=records;
    invalid[4].value=32*2*sizeof(std::int64_t);
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(invalid,projection,row_bytes),std::invalid_argument);
    invalid=records;
    invalid.back().value=4;
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(invalid,projection,row_bytes),std::invalid_argument);
    invalid=records;
    invalid[6].value+=row_bytes;
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(invalid,projection,row_bytes),std::invalid_argument);
    invalid=records;
    invalid.front().phase="decode";
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(invalid,projection,row_bytes),std::invalid_argument);
    invalid=records;
    invalid.front().count=0;
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(invalid,projection,row_bytes),std::invalid_argument);
    invalid=records;
    invalid.front().value=4.5;
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(invalid,projection,row_bytes),std::invalid_argument);
    invalid=records;
    invalid.back().tags.clear();
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(invalid,projection,row_bytes),std::invalid_argument);

    const std::vector<std::vector<PhysicalMemoryAllocatorIdentity>> uniform_stages{
        {{0,r0},{0,r1}},{{0,r2},{0,remote}}};
    const auto uniform=ImmutableFixedHeadPipelineProjection::checked(0,0,8,32,uniform_stages);
    records.clear();
    append(r0,{1,6,540,0,48,0,1080,2});
    append(r1,{1,6,540,0,48,0,1080,2});
    append(r2,{1,6,540,0,0,540,0,2});
    append(remote,{1,6,540,0,0,540,0,2});
    EXPECT_NO_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(records,uniform,row_bytes,3));
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(records,uniform,row_bytes,2),std::invalid_argument);
    auto mixed=records;
    auto& legacy=mixed.emplace_back(records.front());
    legacy.name="adaptive_lookup_calls";
    legacy.phase="generation_terminal";
    legacy.tags={{"authority","terminal_device_generation_control"},{"request","0"}};
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(mixed,uniform,row_bytes),std::invalid_argument);
    legacy.name="fixed_head_lookup_calls";
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(mixed,uniform,row_bytes),std::invalid_argument);
    mixed=records;
    mixed.push_back(records.front());
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(mixed,uniform,row_bytes),std::invalid_argument);
    mixed=records;
    mixed.front().sequence_word_count=0;
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(mixed,uniform,row_bytes),std::invalid_argument);
    records[6].value+=row_bytes;
    records[14].value-=row_bytes;
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(records,uniform,row_bytes),std::invalid_argument);

    // An all-empty request has only the two addressed metadata receipts per endpoint.
    // It cannot certify useful model traffic, even when its progress is otherwise valid.
    records.clear();
    for (const auto device : {r0,r1,r2,remote}) append(device,{1,0,0,0,0,0,0,2});
    EXPECT_THROW((void)native::requireFixedHeadPipelineTerminalEvidence(records,uniform,row_bytes),std::invalid_argument);
}
} // namespace llaminar2::test::parity

/** @test Failed numerics preserve original active-owner config only after actual terminal retirement. */
TEST(ModelParityDefinition, ObservedQFNConfigurationExportRequiresOriginalRetiredOwner)
{
    namespace observed=::llaminar2::test::parity::qwen4exp;
    using ::llaminar2::ExecutionRankSelection;
    using Retirement=observed::ObservedPipelineRetirement;
    using Work=observed::ObservedPipelineWorkOutcome;
    using Outcome=observed::ObservedPipelineRankTerminalOutcome;
    using Evidence=observed::Qwen4ExpObservedPipelineTerminalEvidence;
    const std::optional<ExecutionRankSelection> selected{ExecutionRankSelection({1})};
    std::vector<Outcome> ranks{{Retirement::Retired,Work::Succeeded},{Retirement::Retired,Work::Failed}};
    const Evidence failed(ranks);
    EXPECT_TRUE(failed.allRetired());EXPECT_FALSE(failed.succeeded());
    EXPECT_TRUE(failed.mayExportConfiguration(selected,1));
    EXPECT_FALSE(failed.mayExportConfiguration(selected,0));
    EXPECT_FALSE(failed.mayExportConfiguration(std::nullopt,1));
    EXPECT_FALSE(failed.mayExportConfiguration(selected,-1));
    EXPECT_FALSE(failed.mayExportConfiguration(selected,2));
    EXPECT_FALSE(failed.mayExportConfiguration(ExecutionRankSelection({0,1}),1));
    ranks[1].work=Work::Succeeded;
    const Evidence succeeded(ranks);
    EXPECT_TRUE(succeeded.succeeded());EXPECT_TRUE(succeeded.mayExportConfiguration(selected,1));
    for(const int rank:{0,1}) {
        auto live=ranks;live[rank].retirement=Retirement::Live;
        const Evidence unretired(live);
        EXPECT_FALSE(unretired.succeeded());EXPECT_FALSE(unretired.mayExportConfiguration(selected,1));
    }
    const std::optional<Evidence> before_join;
    EXPECT_FALSE(before_join && before_join->mayExportConfiguration(selected,1));
    EXPECT_THROW((void)Evidence(std::span<const Outcome>{}),std::invalid_argument);
    ranks[1].work=static_cast<Work>(2);
    EXPECT_THROW((void)Evidence(ranks),std::invalid_argument);
}

namespace llaminar2::test::parity
{
/** @test GPU hybrid PP declares full15/static axes without inheriting physical or numerical observations. */
TEST(ModelParityDefinition, ObservedQFNGateUpFull15PreservesStaticSourceAndDeferredExport)
{
    const auto& cases=qwen4exp::qwen4ExpObservedMI50GateUpFixedVRAMCases();ASSERT_EQ(cases.size(),4u);
    std::set<ModelParityMTP> policies;
    for(const auto& cell:cases) {
        EXPECT_TRUE(policies.insert(cell.mtp).second);
        ASSERT_TRUE(cell.expert_overlay);EXPECT_EQ(*cell.expert_overlay,ModelParityExpertOverlayPolicy{});
        EXPECT_EQ(cell.inventory_role,ModelParityInventoryRole::NumericalDiagnostic);
        EXPECT_TRUE(cell.topology.needsObservedPipelineBinding());EXPECT_TRUE(cell.topology.participants.empty());
        EXPECT_EQ(cell.topology.pipeline_routed_compute_policies,(std::vector{
            RoutedExpertComputePolicy::GateUpOwnedDownColumns,RoutedExpertComputePolicy::GateUpOwnedDownColumns}));
        EXPECT_EQ(cell.retained_mtp_draft_capacity,cell.mtpEnabled()?15:0);
        EXPECT_EQ(cell.model.maximum_mtp_draft_depth,cell.mtpEnabled()?15:0);
        ASSERT_TRUE(cell.ngram_table_policy);EXPECT_TRUE(cell.ngram_table_policy->isFixedHeadSharded());
        EXPECT_EQ(cell.ngram_table_policy->storage,ImmutableRowStoragePreference::VRAM);
        EXPECT_THROW((void)cell.makeOrchestrationConfig(cell.model.model_path,0),std::logic_error);
        std::ostringstream out;PrintTo(cell,&out);
        const auto exported=nlohmann::json::parse(out.str());
        EXPECT_EQ(exported.at("runtime").at("configuration_policy"),"observed_pipeline_binding_required_v1");
        EXPECT_FALSE(exported.at("runtime").contains("configuration_document"));
    }
    EXPECT_EQ(policies,(std::set<ModelParityMTP>{ModelParityMTP::Off,ModelParityMTP::Depth1,
        ModelParityMTP::Depth3,ModelParityMTP::DynamicDepth}));
    EXPECT_EQ(qwen4exp::qwen4ExpObservedMI50GateUpFixedVRAMExactCases().size(),3u);
    const auto definition=qwen4exp::qwen4ExpObservedMI50GateUpFixedVRAMDefinition();
    EXPECT_NO_THROW((void)expandModelParityDefinition(definition));
    for(const auto* movement:{&definition.dynamic_rebalance.economic_movement,
                             &definition.dynamic_rebalance.economic_movement_and_observed_speedup}) {
        EXPECT_EQ(movement->device_min_maintenance_period_tokens,16);
        EXPECT_EQ(movement->device_initial_maintenance_period_tokens,16);
    }
    EXPECT_EQ(qwen4exp::qwen4ExpObservedMI50FixedVRAMCases().size(),4u);
    for(const auto& historical:qwen4exp::qwen4ExpObservedMI50FixedVRAMSourceCases()) {
        EXPECT_EQ(historical.retained_mtp_draft_capacity,historical.mtpEnabled()?3:0);
        for(const auto policy:historical.topology.pipeline_routed_compute_policies)
            EXPECT_EQ(policy,RoutedExpertComputePolicy::Apportioned);
    }
}

/** @test The generic observed binder preserves GPU hybrid arithmetic across odd and unequal stage widths. */
TEST(ModelParityDefinition, ObservedQFNGateUpPolicyBindsOriginalNUMAWithoutEightDeviceEnginePath)
{
    for(const auto widths:{std::vector<int>{2,3},std::vector<int>{3,2},std::vector<int>{4,4}}) {
        SCOPED_TRACE(::testing::PrintToString(widths));
        ClusterInventory observed;observed.world_size=2;
        const int total=std::accumulate(widths.begin(),widths.end(),0);
        for(int rank=0;rank<2;++rank) {
            RankInventory owner;owner.rank=rank;owner.hostname="original-host";owner.node_id=0;
            owner.cpu.numa_node=rank?11:7;
            for(int ordinal=0;ordinal<total;++ordinal) {
                DeviceInfo gpu;gpu.type=DeviceType::ROCm;gpu.local_device_id=ordinal+1;gpu.numa_node=11;
                gpu.uuid="physical-"+std::to_string(ordinal);gpu.native_isa="gfx906";owner.gpus.push_back(gpu);
            }
            owner.p2p_rocm_count=total;owner.p2p_rocm.assign(total*total,true);observed.ranks.push_back(owner);
        }
        for(auto cell:qwen4exp::qwen4ExpObservedMI50GateUpFixedVRAMCases()) {
            cell.topology.pipeline_stage_sizes=widths;
            cell.topology=cell.topology.bindObservedPipeline(observed);
            ASSERT_TRUE(cell.topology.execution_rank_selection);
            EXPECT_EQ(cell.topology.execution_rank_selection->discoveryRanks(),std::vector<int>{1});
            const auto config=cell.makeOrchestrationConfig(cell.model.model_path,0);
            ASSERT_EQ(config.domain_definitions.size(),widths.size());
            EXPECT_FALSE(config.moe_routed_expert_plan);
            for(std::size_t stage=0;stage<widths.size();++stage) {
                const auto& domain=config.domain_definitions[stage];
                EXPECT_EQ(domain.devices.size(),std::size_t(widths[stage]));EXPECT_EQ(domain.owner_rank,0);
                EXPECT_EQ(domain.routed_compute_policy,RoutedExpertComputePolicy::GateUpOwnedDownColumns);
                EXPECT_EQ(domain.routed_phase_policy,RoutedExpertPhasePolicy::Uniform);
                for(const auto& member:domain.devices) {EXPECT_TRUE(member.isROCm());EXPECT_EQ(member.numa_node,11);}
            }
            EXPECT_EQ(config.mtp.graph_capacity_draft_tokens,cell.mtpEnabled()?15:0);
            if(cell.usesDynamicMTPDepth())EXPECT_EQ(config.mtp.depth_policy.max_depth,15);
        }
    }
}
}

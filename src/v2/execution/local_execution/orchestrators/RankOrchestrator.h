/**
 * @file RankOrchestrator.h
 * @brief Multi-device orchestrator for LOCAL tensor parallelism
 *
 * Coordinates multiple DeviceGraphOrchestrator instances for LOCAL tensor
 * parallelism across multiple devices within a single MPI rank.
 *
 * Key concepts:
 * - LOCAL TP: Multiple devices owned by one MPI rank (decoupled from MPI world_size)
 * - Proportional TP: Devices can have different capacities (weights)
 * - Backend selection: NCCL, RCCL, or HOST based on device types
 * - Pipeline stages retain independent, checked expert-runtime bindings;
 *   only TP siblings within one stage share a residency authority.
 * - A resident input publication preserves the preceding result; a main-row
 *   advance retires it and republishes only explicitly requested host logits.
 *
 * Design philosophy:
 * - Extends IRankOrchestrator (which extends IInferenceRunner)
 * - Drop-in replacement for single-device DeviceGraphOrchestrator
 * - Coordinates collective operations (AllReduce, AllGather) across local devices
 *
 * Execution flow:
 * 1. Distribute tokens to device runners based on sharding strategy
 * 2. Each runner executes forward pass independently
 * 3. AllGather partial logits to combine results
 * 4. Return combined logits from primary device
 *
 * Usage:
 * @code
 * RankOrchestrator::Config config;
 * config.devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
 * config.weights = {0.73f, 0.27f};  // Optional proportional weights
 * config.backend = CollectiveBackendType::NCCL;
 *
 * auto orchestrator = std::make_unique<RankOrchestrator>(model_ctx, config);
 *
 * // Use as IInferenceRunner (same API as single-device)
 * orchestrator->forward(tokens, seq_len);
 * const float* logits = orchestrator->logits();
 *
 * // Or access multi-device specifics
 * int num_devices = orchestrator->device_count();
 * auto* tp_ctx = orchestrator->localTPContext();
 * @endcode
 *
 * @author David Sanftenberg
 * @date January 2026
 * CPU serial storage declarations survive admission and runtime projection.
 *
 * Local and global pipeline stages share the original rank-owned prepared
 * source and PMA handoff. Global topology remains immutable metadata; remote
 * execution, activation transport and model-context reuse are not impersonated.
 */

#pragma once

#include "ISpeculativeCUDAContinuation.h"
#include "execution/moe/MoEOverlayParticipantGraphRunner.h"
#include "execution/local_execution/graph/IRetainedGraphStorageBoundary.h"
#include "../../factory/TestableInferenceRunnerOverrides.h"

#include "IRankOrchestrator.h"
#include <exception>
#include <algorithm>
#include "TPWorkerPool.h"
#include "../../../backends/GlobalDeviceAddress.h"
#include "../../../config/OrchestrationConfig.h"
#include "../../../collective/ILocalPPContext.h"
#include "../../moe/MoERebalanceController.h"
#include "../../moe/ExpertWeightTransfer.h"
#include "../../moe/MoEOverlayNodeLocalRouteTransport.h"
#include "../../config/RuntimeConfig.h"
#include "../../debug/TPSnapshot.h"
#include "../../factory/FactoryPPStageConfig.h" // For FactoryPPStageConfig (circular-dependency-safe)
#include "../../mtp/MTPSpecStateContract.h"
#include "../../../kernels/common/SamplingMath.h"
#include "../../../planning/MemoryPlanner.h"
#include <array>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>
#include <string>

// Forward declaration for fromPlan() factory method
namespace llaminar2::test {
    struct RankRetainedStorageRetirementReplayAccess;
    struct RankPipelineHostPublicationTestAccess;
}

namespace llaminar2
{
    class IGlobalTPContext;
    class ResolvedImmutableRowTablePlacement;
    class ReusableExecutionWorkspaceRegistry;
    class MoEOverlayNodeLocalRouteExchange;
    struct RankExecutionPlan;
}

namespace llaminar2
{

    // Forward declarations
    class IModelContext;
    class ILocalTPContext;
    class IBackend;
    class TensorBase;
    class LogitsGatherer;
    enum class LogitsForwardPhase : uint8_t;
    class DeviceSampler;
    class IMPIContext;
    class PreparedWeightStore;
    class DecodeExpertHistogram;
    class MoEOverlayResidencyAuthority;
    class MoEOverlayParticipantResidencyRegistry;
    class MoEOverlayRankBatchTransportRegistry;
    class MoEOverlayNodeLocalDeviceControllerFabric;
    class MoEOverlayInferenceInterferenceProbe;
    class MoEOverlayPipelineStageBinding;
    struct GraphExecutorStats;
    struct MoERoutedExpertPlacementPlan;
    struct PlacementPlan;
    struct PPActivationContract;
    class PipelineGraphExecutionPlan;
    class PipelineDeviceGeneration;

    namespace rank_orchestrator_detail
    {
        bool sameBackendGpuExpertTransferIsDirectOnly(DeviceId destination, DeviceId source);

        std::vector<std::vector<std::vector<bool>>> buildReplicaArrivalTransferMasks(
            const MoERebalanceController &controller,
            const ExpertReplicaSet &arrivals);

        /**
         * @brief Mark only exact layer/expert payloads whose owner changed.
         *
         * The previous plan is deliberately layered. A flat expert-owner row
         * would expand one layer's ownership change across every routed layer
         * and transfer unrelated prepared weights.
         */
        std::vector<std::vector<std::vector<bool>>> buildOwnershipArrivalTransferMasks(
            const MoERebalanceController &controller,
            const MoELayeredExpertOwnership &previous_ownership);
    }

    /**
     * @brief Multi-device orchestrator for LOCAL tensor parallelism
     *
     * Coordinates multiple DeviceGraphOrchestrator instances to enable tensor
     * parallelism across devices within a single MPI rank. This is the primary
     * implementation of IRankOrchestrator.
     *
     * Key features:
     * - Manages per-device inference runners (DeviceGraphOrchestrator instances)
     * - Coordinates collective operations via ILocalTPContext
     * - Supports proportional TP for heterogeneous device configurations
     * - Combines partial logits from column-parallel LM head
     *
     * Thread safety: All public methods are thread-safe. Internal synchronization
     * ensures correct ordering of collective operations.
     */
    class RankOrchestrator : public IRankOrchestrator, public ISpeculativeCUDAContinuation
    {
    public:
        // =====================================================================
        // Configuration
        // =====================================================================

        /**
         * @brief Parallelism mode for multi-device orchestration
         */
        enum class ParallelismMode
        {
            AUTO, ///< Auto-detect from configuration
            TP,   ///< Tensor Parallelism only (parallel execution, same layers)
            PP,   ///< Pipeline Parallelism only (sequential execution, different layers)
            TP_PP ///< Combined: PP stages where each stage is a TP domain
        };

        /**
         * @brief Configuration for a single PP stage
         *
         * Specifies layer range and optional TP configuration for this stage.
         */
        struct PPStageConfig
        {
            /// First layer index (inclusive)
            int first_layer = 0;

            /// Last layer index (exclusive)
            int last_layer = 0;

            /// Whether this stage has the embedding layer
            bool has_embedding = false;

            /// Whether this stage has the LM head
            bool has_lm_head = false;

            /// Devices for this stage (single device for pure PP, multiple for TP+PP)
            std::vector<GlobalDeviceAddress> stage_devices;

            /// TP weights for this stage (empty = equal distribution)
            /// Only used when stage_devices.size() > 1
            std::vector<float> tp_weights;

            /// TP backend for this stage (only used when stage_devices.size() > 1)
            CollectiveBackendType tp_backend = CollectiveBackendType::AUTO;

            /** Expert ownership admitted for this exact stage, absent for dense models. */
            std::shared_ptr<const MoEOverlayPipelineStageBinding> moe_runtime;

            /// Get the number of layers in this stage
            int numLayers() const { return last_layer - first_layer; }

            /// Check if this stage is a TP domain (multiple devices)
            bool isTPDomain() const { return stage_devices.size() > 1; }

            /// Validate stage configuration
            bool validate() const;
        };

        /**
         * @brief Borrow the actual runner-resolved immutable PP execution declaration.
         * @return Original plan, after child graph owner construction and before forwards.
         * @throws std::logic_error If this rank has no declared PP graph ownership.
         */
        const PipelineGraphExecutionPlan& pipelineGraphExecutionPlan() const;

        /**
         * @brief Configuration for multi-device orchestration
         *
         * Specifies devices, weights, backend, and inference parameters.
         * Supports both TP (parallel) and PP (sequential) execution modes.
         */
        struct Config
        {
            // =================================================================
            // Parallelism Mode
            // =================================================================

            /// Parallelism mode (AUTO detects from configuration)
            ParallelismMode mode = ParallelismMode::AUTO;

            // =================================================================
            // TP Configuration (used when mode is TP or AUTO with no PP stages)
            // =================================================================

            /// Devices participating in LOCAL TP
            std::vector<GlobalDeviceAddress> devices;

            /// Proportional weights for work distribution (sum to 1.0)
            /// Empty or unset: equal distribution
            /// Example: {0.73f, 0.27f} for 73%/27% split
            std::vector<float> weights;

            /// Backend for collective operations (AUTO for auto-detection)
            CollectiveBackendType backend = CollectiveBackendType::AUTO;

            // =================================================================
            // PP Configuration (used when mode is PP or TP_PP)
            // =================================================================

            /// PP stage configurations (layer ranges per stage)
            /// If non-empty, enables PP mode
            std::vector<PPStageConfig> pp_stages;

            // =================================================================
            // Common Configuration
            /// Exact frozen CPU endpoint/worker root declarations retained with admission.
            std::vector<std::shared_ptr<const CPUSerialExpertStorageAdmission>> cpu_serial_expert_storage;
            // =================================================================

            /// Immutable admitted participant projection shared by LocalTP and pipeline children.
            std::shared_ptr<const std::vector<qwen4exp::QwenSparseAttentionParticipantProgram>>
                attention_participants;

            /// Retained source-qualified dense assignment shared by BOM and prepared weight construction.
            std::shared_ptr<const TensorParallelConfig> retained_local_tp_assignment;

            /// Maximum sequence length
            size_t max_seq_len = 4096;

            /**
             * @brief Common resident graph-row capacity for every participant.
             *
             * LocalTP devices must receive the same value so their captured
             * buckets and serial graph-family workspaces remain symmetric.
             */
            int resident_graph_rows = 0;

            /** Authored ordinary terminal output demand, shared by every participant. */
            OrdinaryTerminalProjectionCapacity ordinary_terminal_projection;

            /// Batch size for inference
            int batch_size = 1;

            /// Activation precision for intermediate buffers
            ActivationPrecision activation_precision = ActivationPrecision::FP32;
            deepseek4::CountedRoutedArithmetic deepseek_v4_routed_prefill_arithmetic = deepseek4::kDefaultCountedRoutedArithmetic;
            /// DeepSeek-V4 speculation: one admitted declaration per device, or empty.
            std::vector<std::shared_ptr<const deepseek4::DeepSeekV4DSparkCUDAColdRequirements>> dspark_cuda;
            /// A serving session over all devices, or null.
            std::shared_ptr<const struct GPUServingGeometry> gpu_serving;

            /// Preserve the selected attention implementation across TP composition.
            FusedAttentionBackend fused_attention_backend = FusedAttentionBackend::JIT;

            /// KV cache scale factors (K and V separate)
            float kv_cache_scale_k = 256.0f;
            float kv_cache_scale_v = 32.0f;

            /// Explicit KV cache precision mode (AUTO preserves legacy behavior)
            KVCachePrecision kv_cache_precision = KVCachePrecision::AUTO;

            /// Optional explicit transport precision for TP allreduces.
            std::string tp_allreduce_precision_override;

            /// Prefix-state cache feature gates and storage limits.
            PrefixCacheRuntimeConfig prefix_cache;
            ImmutableRowTablePolicy ngram_table_policy; ///< Rank-owned native PLE storage policy.
            ImmutableLookupSchedule ngram_lookup_schedule=ImmutableLookupSchedule::ConsumerScheduled; ///< Original planned phase policy.
            std::shared_ptr<const ResolvedImmutableRowTablePlacement> ngram_table_placement; ///< Exact PMA-selected rank placement.
            std::shared_ptr<const RetainedHostServiceDeclarations> retained_host_services; ///< SAME pre-quota rank declaration retained by every TP/PP child.
            LMHeadShadowScreenPolicy lm_head_shadow_screen_policy = LMHeadShadowScreenPolicy::Standard1Pass; ///< Track 70 PMA-admitted M=1 LMHead shadow screen policy.
            MoERoutedExpertStoragePolicy moe_expert_storage_policy; ///< Explicit Issue #76 SSD-backed routed-expert storage tier policy.
            std::vector<AdmittedCpuRoutedExpertStorageGeometry> cpu_expert_storage_geometries; ///< Planner-admitted CPU SSD cache geometries.

            /// Multi-token prediction feature gates and verification mode.
            MTPRuntimeConfig mtp;
            /// Optional Track 77 Diet MTP Drafting policy (decoupled from RuntimeConfig.h).
            std::optional<MTPDraftDietConfig> mtp_draft_diet;

            /// Routed MoE expert execution mode for standard Qwen3.5 MoE.
            RoutedExpertComputePolicy routed_expert_compute_policy = RoutedExpertComputePolicy::Apportioned;

            /// Static whole-expert owner ordering for apportioned execution.
            RoutedExpertOwnerOrder routed_expert_owner_order =
                RoutedExpertOwnerOrder::Ordinal;

            /// Bounded remote-expert cache for dynamic routed-row assignment.
            MoEHotExpertCacheConfig moe_hot_expert_cache;

            /// Ordinary prefill assignment economy and graph-window policy.
            RoutedExpertPrefillRuntimeConfig moe_routed_prefill;

            /// Durable expert-residency observation and maintenance settings.
            MoERebalanceRuntimeConfig moe_rebalance;

            // =================================================================
            // Nested TP-in-PP Configuration
            // =================================================================

            /// For TP domains that are part of a PP stage, this holds the PP stage config.
            /// When set, the TP device runners will build partial graphs instead of full graphs.
            /// Set by the parent MDO when creating a nested TP MDO for a PP stage.
            std::optional<FactoryPPStageConfig> nested_pp_stage_config;

            /// Optional stage-local prepared store shared by this RankOrchestrator
            /// and its per-device runners.
            std::shared_ptr<PreparedWeightStore> prepared_weight_store;

            /// Explicit model-light child admission; concrete factories reject it.
            TestableInferenceRunnerOverrides test_runner_overrides;

            /**
             * @brief Whether rank setup allocates or adopts its complete weight set.
             *
             * ReuseCertifiedCompleteSet may only be selected by an upstream
             * production reuse contract after exact plan and lifecycle
             * validation. It suppresses redundant packing, not graph, arena,
             * stream, or request-state construction.
             */
            PreparedWeightAdmission prepared_weight_admission =
                PreparedWeightAdmission::AllocateCompleteSet;

            /** Model-context-owned backing leases propagated to child graphs. */
            std::shared_ptr<ReusableExecutionWorkspaceRegistry>
                reusable_execution_workspaces;

            /// Optional same-layer MoE expert overlay plan propagated to child graph runners.
            std::shared_ptr<MoERoutedExpertPlacementPlan> moe_routed_expert_plan;

            /// One process-local residency authority shared by every child graph.
            std::shared_ptr<MoEOverlayResidencyAuthority>
                moe_expert_overlay_residency_authority;

            /** Process-local immutable prepared banks keyed by residency epoch. */
            std::shared_ptr<MoEOverlayParticipantResidencyRegistry>
                moe_expert_overlay_participant_residency;
        /** Original CPU expert-domain context; participant-local graph edges borrow, never recreate it. */
        std::shared_ptr<IGlobalTPContext> moe_expert_overlay_cpu_joint_context;

            /// Lifetime owner for the authority's allocation-free route histogram.
            std::shared_ptr<DecodeExpertHistogram>
                moe_expert_overlay_decode_histogram;

            /// Optional MPI context used by MoE overlay domain-worker commands.
            std::shared_ptr<IMPIContext> moe_expert_overlay_mpi_ctx;
            /** Exact admitted parent MPI owner for local pipeline membership; never WORLD/self reconstructed. */
            std::shared_ptr<IMPIContext> original_pipeline_mpi_ctx;

            /** Pre-rendezvoused node-local activation channels for child graphs. */
            std::shared_ptr<MoEOverlayRankBatchTransportRegistry>
                moe_rank_batch_transport_registry;

            /** Mapped all-GPU controller pages retained by every child graph. */
            std::shared_ptr<MoEOverlayNodeLocalDeviceControllerFabric>
                moe_device_controller_fabric;

            /**
             * Actual auxiliary expert ownership, constructed after continuation
             * banks and before the original final host-weight release gate.
             * This is independent of continuation TP membership.
             */
            std::optional<MoEOverlayParticipantGraphRunnerConfig> rank_local_expert_endpoints;

            /**
             * One process-local sparse route fabric shared by continuation
             * device graphs. RankOrchestrator creates it from declared
             * topology before child graph construction.
             */
            std::shared_ptr<MoEOverlayNodeLocalRouteExchange>
                moe_node_local_route_exchange;

            /**
             * Immutable physical lowering for continuation-local route
             * publication. Resolved from exact peer topology before any child
             * graph is built.
             */
            MoEOverlayNodeLocalRouteTransportPolicy
                moe_node_local_route_transport_policy{};

            // =================================================================
            // Helper Methods
            // =================================================================

            /**
             * @brief Check if PP is enabled
             *
             * @return true if pp_stages is non-empty
             */
            bool hasPP() const { return !pp_stages.empty(); }

            /**
             * @brief Detect parallelism mode from configuration
             *
             * - No devices and no PP stages: Invalid
             * - Devices only: TP
             * - PP stages only: PP
             * - PP stages with TP domains: TP_PP
             *
             * @return Detected parallelism mode
             */
            ParallelismMode detectMode() const;

            /**
             * @brief Get effective mode (resolves AUTO)
             *
             * @return Effective parallelism mode
             */
            ParallelismMode effectiveMode() const
            {
                return mode == ParallelismMode::AUTO ? detectMode() : mode;
            }

            /**
             * @brief Validate configuration
             *
             * Checks:
             * - At least one device specified (for TP) or PP stages defined
             * - Weights sum to ~1.0 (if provided)
             * - Weights count matches device count (if provided)
             * - PP stages have valid layer ranges
             * - PP stages cover all layers without gaps
             *
             * @return true if configuration is valid
             */
            bool validate() const;

            /**
             * @brief Get normalized weights (defaults to equal if unset)
             *
             * If weights are empty or invalid, returns equal distribution.
             *
             * @return Vector of normalized weights summing to 1.0
             */
            std::vector<float> getNormalizedWeights() const;

            /**
             * @brief Build layer boundaries vector from PP stages
             *
             * Returns {0, stage0.last_layer, stage1.last_layer, ...}
             *
             * @return Layer boundary indices
             */
            std::vector<int> buildLayerBoundaries() const;

            /**
             * @brief Canonical factory: build Config from a RankExecutionPlan
             *
             * Handles both TP and PP modes:
             * - TP: Copies devices, weights, backend from plan.local_tp_*
             * - PP: Sets mode=PP, builds PPStageConfig entries from
             *       plan.local_pp_devices + plan.local_pp_layer_boundaries
             *       with cross-vendor detection
             *
             * Runtime fields (max_seq_len, activation_precision, etc.) come
             * from plan.runtime which was pre-parsed in ExecutionPlanBuilder.
             *
             * @param plan The rank execution plan
             * @return Populated Config
             */
            static Config fromPlan(const RankExecutionPlan &plan);

            /**
             * @brief Project canonical runtime policy without guessing topology.
             * @param runtime Normalized policy shared by ordinary and PP stages.
             * @return Policy-only config; the caller must bind exact participants.
             */
            static Config fromRuntime(const RuntimeConfig &runtime);

            /**
             * @brief Project one PP stage into its child runner configuration.
             * @param stage_index Exact stage in the authored pipeline order.
             * @return Child topology, common policy and only that stage's expert owners.
             * @throws std::invalid_argument for a model-wide PP expert binding,
             *         incomplete stage installation or a foreign runtime scope.
             * @throws std::out_of_range if the stage does not exist.
             *
             * This setup projection creates no runner or physical allocation.
             * Both single-device and nested-TP children consume this same
             * checked handoff, preventing either path from borrowing another
             * stage's owner epoch, histogram or prepared-bank registry.
             */
            [[nodiscard]] Config forPipelineStage(std::size_t stage_index) const;
            /**
             * @brief Install one original local/global stage's sealed expert runtime.
             * @param binding Exact stage whose scope and devices this child already declares.
             * @throws std::invalid_argument Before mutation for foreign scope or existing owners.
             */
            void installPipelineStageRuntime(const MoEOverlayPipelineStageBinding &binding);
        };

        // =====================================================================
        // Factory Methods
        // =====================================================================

        /**
         * @brief Factory method for unit testing with injected dependencies
         *
         * Allows injection of pre-constructed device runners and TP context
         * for testing without real devices or model files.
         *
         * @param model_ctx Model context (metadata only for testing)
         * @param device_runners Pre-constructed per-device runners
         * @param tp_ctx Pre-constructed LOCAL TP context
         * @param config Configuration
         * @return Unique pointer to RankOrchestrator
         *
         * @code
         * // Test setup with mocks
         * auto model_ctx = std::make_shared<MockModelContext>(preset);
         * std::vector<std::unique_ptr<IInferenceRunner>> runners;
         * runners.push_back(createMockRunner(cuda0));
         * runners.push_back(createMockRunner(cuda1));
         * auto tp_ctx = std::make_unique<MockLocalTPContext>(devices, weights);
         *
         * auto orchestrator = RankOrchestrator::createForTest(
         *     model_ctx, std::move(runners), std::move(tp_ctx), config);
         * @endcode
         */
        static std::unique_ptr<RankOrchestrator> createForTest(
            std::shared_ptr<IModelContext> model_ctx,
            std::vector<std::unique_ptr<IInferenceRunner>> device_runners,
            std::unique_ptr<ILocalTPContext> tp_ctx,
            const Config &config);

        static std::unique_ptr<RankOrchestrator> createForTestWithPipelineStages(
            std::shared_ptr<IModelContext> model_ctx,
            std::vector<std::unique_ptr<IInferenceRunner>> pp_stage_runners,
            const Config &config);

        // =====================================================================
        // Constructors
        // =====================================================================

        /**
         * @brief Construct with model context and configuration
         *
         * Creates device runners and TP context based on configuration.
         * If a pre-existing TP context is provided, uses it directly (TP mode).
         * Otherwise, auto-detects mode from config and creates TP context if needed.
         *
         * @param model_ctx Model context with weights and metadata
         * @param config Multi-device configuration
         * @param tp_ctx Optional pre-constructed LOCAL TP context (ownership transferred)
         * @param precreated_pp_stage_tp_contexts Optional stage-indexed pre-constructed
         *        LOCAL TP contexts for multi-GPU LOCAL PP stages (ownership transferred per stage)
         */
        RankOrchestrator(
            std::shared_ptr<IModelContext> model_ctx,
            const Config &config,
            std::unique_ptr<ILocalTPContext> tp_ctx = nullptr,
            std::unordered_map<int, std::unique_ptr<ILocalTPContext>> *precreated_pp_stage_tp_contexts = nullptr);

        /** @brief Retire composed PP parents before their borrowed participant owners. */
        ~RankOrchestrator() override;

        // Native callbacks and borrowed topology retain this owner's address.
        // Move unique_ptr ownership; replacing a live rank by member-wise moves
        // would retire transport before its original participant graphs.
        RankOrchestrator(const RankOrchestrator &) = delete;
        RankOrchestrator &operator=(const RankOrchestrator &) = delete;
        RankOrchestrator(RankOrchestrator &&) = delete;
        RankOrchestrator &operator=(RankOrchestrator &&) = delete;

        // =====================================================================
        // IInferenceRunner Interface (from IRankOrchestrator)
        // =====================================================================

        /**
         * @brief Run forward pass across all devices
         *
         * Distributes work to device runners and coordinates collective operations.
         *
         * @param tokens Input token IDs
         * @param seq_len Sequence length
         * @return true if forward pass succeeded on all devices
         */
        /** @copydoc IInferenceRunner::admitSparseQueryExecutionProgram */
        bool admitSparseQueryExecutionProgram(const DeviceGenerationAdmissionRequest &request) override;
        /** @copydoc IInferenceRunner::endSparseQueryExecutionProgram */
        void endSparseQueryExecutionProgram() noexcept override;

        bool forward(const int *tokens, int seq_len) override;
        bool forwardPrefill(const int *tokens, int seq_len) override;
        /** @copydoc IInferenceRunner::forwardRestoredPrefixMTPDecodeBridge */
        bool forwardRestoredPrefixMTPDecodeBridge(
            const RestoredPrefixMTPDecodeBridgeRequest &request) override;
        /** @copydoc IInferenceRunner::servingGraphPreparationKind */
        ServingGraphPreparationKind
        servingGraphPreparationKind() const noexcept override;
        /** @copydoc IInferenceRunner::gpuServingWindow */
        class IServingWindowDevice *gpuServingWindow() override;
        std::string servingRowsUnsupportedReason() const override;
        /** @copydoc IInferenceRunner::materializeServingGraphFamilyWithoutLaunch */
        bool materializeServingGraphFamilyWithoutLaunch(
            const ServingGraphFamilyMaterializationPlan &plan) override;
        /** @brief Forward the root-published sparse MoE generation to every child graph. */
        bool setMoEOverlayCollectiveRequestGeneration(
            uint64_t generation_id) override;
        /**
         * @brief Bind one shared ticket coordinator to every LocalTP child.
         *
         * Participant indices follow the immutable child-runner order used by
         * the worker pool. Pipeline-shaped rank graphs are rejected because a
         * single symmetric sparse transaction cannot describe sequential PP
         * stages.
         */
        bool setMoEOverlayInferenceTransactionCoordinator(
            std::shared_ptr<MoEOverlayInferenceTransactionCoordinator>
                coordinator,
            int continuation_participant_index) override;
        /** @copydoc IInferenceRunner::setMoEOverlayInferenceInterferenceProbe */
        bool setMoEOverlayInferenceInterferenceProbe(
            std::shared_ptr<MoEOverlayInferenceInterferenceProbe> probe) override;
        bool forwardGroupedMTPVerifierWithHostTokenIds(
            const std::vector<std::vector<int>> &token_batches) override;
        /**
         * @brief Run a LocalTP forward where every child consumes its own
         *        staged device-token row.
         *
         * prepareMTPVerifierInputTokensOnDevice*() returns a rank-owned bundle
         * of child token pointers.  This override fans the bundle out through
         * the TP worker pool so all collective participants enter the verifier
         * graph together.
         */
        bool forwardGroupedMTPVerifierWithDeviceTokenIds(
            const int *token_shadow,
            const void *token_ids_device,
            int seq_len) override;
        /** @copydoc IInferenceRunner::advanceMTPMainConditionFromDeviceResidentLogicalState */
        bool advanceMTPMainConditionFromDeviceResidentLogicalState(
            int32_t token_shadow,
            const DeviceResidentLogicalSequenceStateHandle &logical_state,
            MTPConditionForwardPurpose purpose,
            int request_index = 0) override;
        /** @copydoc IInferenceRunner::advanceOrdinaryMainConditionFromDeviceResidentLogicalState */
        bool advanceOrdinaryMainConditionFromDeviceResidentLogicalState(
            int32_t token_shadow,
            const DeviceResidentLogicalSequenceStateHandle &logical_state,
            int request_index = 0) override;
        /** @copydoc IInferenceRunner::advanceMTPMainConditionFromDeviceTargetSample */
        bool advanceMTPMainConditionFromDeviceTargetSample(
            int32_t token_shadow,
            int target_sample_slot,
            MTPConditionForwardPurpose purpose) override;
        bool forwardBatchWithDeviceTokenIds(
            const std::vector<std::vector<int>> &token_batches,
            const void *token_ids_device,
            int padded_seq_len) override;
        bool supportsPrefillChunkSchedule(int seq_len) const override;
        bool forwardPrefillChunkSchedule(
            const int *tokens,
            int seq_len,
            const PrefillChunkSchedulerPolicy &policy,
            int pad_token_id,
            bool allow_padded_execution) override;
        DeviceId primaryDeviceId() const override;
        std::shared_ptr<CpuRoutedExpertStorageCache> cpuExpertStorageCache() const noexcept override;

        /**
         * @brief Get combined logits from last forward pass
         *
         * Returns logits gathered from all devices via AllGather.
         *
         * @return Pointer to combined logits [vocab_size], or nullptr if unavailable
         */
        const float *logits() const override;

        /**
         * @brief Inspect physical capacity of the rank's main host logits output.
         * @return Allocated bytes, including invalidated retained output storage.
         *
         * This observation never materializes data or authorizes allocation.
         * Verifier and learned-predictor outputs have independent lifetimes.
         */
        size_t mainHostLogitsStorageBytes() const;
        bool forwardMTP(int32_t draft_condition_token) override;
        bool forwardMTPForDeviceSampling(int32_t draft_condition_token) override;
        /**
         * @brief True when every LocalTP participant can consume a previous
         *        MTP sidecar hidden row as the next draft input.
         *
         * Multi-depth MTP is valid only when all child runners can keep their
         * shifted MTP KV and sidecar hidden state in lockstep through the
         * graph-planned draft capacity.
         */
        bool supportsChainedMTPDrafts() const override;

        /**
         * @brief Run one chained MTP sidecar step on every LocalTP participant.
         *
         * The token and logical shifted-cache position are rank-wide scalar
         * decisions.  Every child receives the same values and must complete
         * before the rank reports success, preserving the vLLM-style
         * participant-symmetric graph sequence.
         */
        bool forwardMTPFromLastDraft(int32_t draft_condition_token, int position_id) override;
        bool forwardMTPFromLastDraftForDeviceSampling(
            int32_t draft_condition_token,
            int position_id) override;
        bool forwardMTPFromDeviceDraftAtLivePositionForDeviceSampling(
            int draft_sample_slot,
            int position_offset) override;
        bool forwardMTPFromDeviceTargetAtLivePositionForDeviceSampling(
            int target_sample_slot) override;
        bool forwardMTPFromDeviceResidentLogicalStateForDeviceSampling(
            const DeviceResidentLogicalSequenceStateHandle &logical_state,
            int request_index = 0) override;

        /**
         * @brief Advance every LocalTP child through one grouped condition row.
         *
         * Each participant consumes its own resident condition-token and
         * position rows, enters the same graph-captured main/shifted-MTP
         * collectives, samples its mirrored full-vocabulary head, and
         * republishes its child-local mailbox. The rank refreshes the aggregate
         * mailbox identity only after every child transition succeeds.
         */
        bool advanceMTPRequestBatchConditionOnDevice(
            const DeviceResidentLogicalSequenceStateHandle &logical_state,
            int request_batch,
            const SamplingParams &params,
            const uint64_t *stochastic_position_seeds = nullptr) override;

        /**
         * @brief Execute the first grouped MTP depth from child-resident state.
         *
         * A LocalTP rank owns only an aggregate identity handle; the actual
         * condition-token and position rows remain in one device mailbox per
         * participant. This method dispatches one true request-batched sidecar
         * to every child with that child's matching mailbox. Each mirrored head
         * samples and event-publishes its own destination slot; rank code neither
         * transports nor compares the proposal bytes. It never reads a condition,
         * position, logit row, or proposal token through host memory.
         *
         * @param logical_state Rank-owned aggregate mailbox identity returned by
         *        deviceResidentLogicalSequenceState().
         * @param request_batch Exact number of resident request rows to execute.
         * @param first_draft_slot Destination slot for request zero.
         * @param slot_stride Element stride between request destinations.
         * @return true only when every child grouped sidecar and participant-local
         *         draft publication completed successfully.
         */
        bool forwardMTPBatchFromDeviceResidentLogicalStateAndSampleGreedyToDeviceDraftSlots(
            const DeviceResidentLogicalSequenceStateHandle &logical_state,
            int request_batch,
            int first_draft_slot,
            int slot_stride) override;

        /**
         * @brief Execute a chained grouped MTP depth entirely from device slots.
         *
         * Each child consumes the previous request-major draft column from its
         * own device arena and adds @p position_offset to its resident position
         * row. After one grouped sidecar per participant, every mirrored head
         * publishes its own destination slot on its exact producer stream. The
         * source and destination matrices remain device-owned for the complete
         * chain.
         *
         * @param logical_state Current rank-owned aggregate mailbox identity.
         * @param request_batch Exact number of request rows in the grouped call.
         * @param first_condition_slot Previous-depth slot for request zero.
         * @param condition_slot_stride Stride between previous-depth requests.
         * @param position_offset Sidecar depth added to resident base positions.
         * @param first_draft_slot New-depth slot for request zero.
         * @param draft_slot_stride Stride between new-depth requests.
         * @return true only when all grouped child calls and local slot publications pass.
         */
        bool forwardMTPBatchFromDeviceDraftSlotsAndSampleGreedyToDeviceDraftSlots(
            const DeviceResidentLogicalSequenceStateHandle &logical_state,
            int request_batch,
            int first_condition_slot,
            int condition_slot_stride,
            int position_offset,
            int first_draft_slot,
            int draft_slot_stride) override;

        /**
         * @brief Return a rank-owned aggregate of child resident logical-state
         *        mailboxes after grouped compact publication.
         *
         * The returned handle is an identity token for RankOrchestrator; callers
         * must pass it back to rank-level resident-state methods rather than
         * dereferencing its device-row pointers directly.  Rank then dispatches
         * the matching child-owned mailbox handle to every LocalTP participant.
        */
        DeviceResidentLogicalSequenceStateHandle
        deviceResidentLogicalSequenceState() const override;

        /**
         * @brief Observe compact next-condition results from the primary child.
         *
         * A multi-device rank exposes an opaque aggregate mailbox handle because
         * its device pointers belong to separate participant-local mailboxes.
         * The primary mirrored-head participant is the authoritative owner of
         * response tokens. This method first proves that @p logical_state still
         * names the current aggregate, then delegates the explicit result-boundary
         * D2H copy to that participant with its corresponding child handle.
         *
         * No observed host value is adopted into rank or child execution state.
         * Device execution continues to consume the participant-local mailboxes
         * and their producer events directly.
         *
         * @param logical_state Current rank-owned aggregate mailbox identity.
         * @param request_count Number of leading request rows to observe.
         * @param out_tokens Host result destination.
         * @return true only when the aggregate and primary child mailbox are
         *         current and the compact result copy completes successfully.
         */
        bool observeDeviceResidentNextConditionTokens(
            const DeviceResidentLogicalSequenceStateHandle &logical_state,
            int request_count,
            int32_t *out_tokens) override;

        bool commitMTPShiftedRowsFromLastForward(
            const int32_t *tokens,
            int token_count,
            int already_appended_tokens) override;
        bool commitMTPShiftedRowsFromPartialForward(
            const int32_t *tokens,
            int token_count,
            int already_appended_tokens,
            int main_forward_token_count,
            bool allow_speculative_discard = false,
            int position_offset_override = -1,
            int already_appended_shifted_kv_tokens = -1) override;
        bool commitMTPShiftedRowFromCurrentTerminalHidden(
            int32_t token,
            int already_appended_tokens,
            bool allow_speculative_discard = false,
            int position_offset_override = -1) override;
        bool commitMTPShiftedRowFromCheckpointTerminalHidden(
            const PrefixStateSnapshot &checkpoint,
            int32_t token,
            int already_appended_tokens,
            bool allow_speculative_discard = false,
            int position_offset_override = -1) override;
        bool commitMTPShiftedRowsFromCheckpointAndPartialForward(
            const PrefixStateSnapshot &checkpoint,
            const int32_t *tokens,
            int token_count,
            int main_forward_token_count,
            bool allow_speculative_discard = false,
            int position_offset_override = -1) override;
        /** @copydetails IInferenceRunner::commitMTPInitialShiftedRowFromDeviceOutcome */
        bool commitMTPInitialShiftedRowFromDeviceOutcome(
            const PrefixStateSnapshot &checkpoint,
            const DeviceSpeculativeOutcomeHandle &outcome,
            int request_index,
            bool allow_speculative_discard = false) override;
        bool commitMTPShiftedRowFromDeviceTargetSample(
            int target_sample_slot,
            int already_appended_tokens,
            bool allow_speculative_discard = false) override;
        bool commitMTPShiftedRowFromDeviceResidentLogicalState(
            const DeviceResidentLogicalSequenceStateHandle &logical_state,
            int request_index,
            int already_appended_tokens,
            bool allow_speculative_discard = false) override;
        bool commitMTPShiftedRowsFromDeviceOutcome(
            const DeviceSpeculativeOutcomeHandle &outcome,
            int request_index,
            int already_appended_tokens,
            int max_state_commit_rows,
            int main_forward_token_count,
            bool allow_speculative_discard = false) override;
        bool flushPendingMTPWork() override;
        bool ensureMTPCheckpointTerminalHidden() override;
        const float *mtpLogits() const override;
        bool setComputeAllPositionLogits(bool enabled) override;
        bool setComputeRowIndexedAllPositionLogits(bool enabled, int row_count) override;
        bool setMTPSpecVerifierInputPlan(
            const MTPSpecDecodeVerifierInputPlan &plan) override;
        void clearMTPSpecVerifierInputPlan() override;
        bool supportsLogicalMTPVerifierBaseCheckpoint() const override;
        /**
         * @brief True when every active LocalTP participant can publish accepted
         *        verifier state from the current MTP target verifier graph.
         *
         * Rank-level publication is an all-participant contract.  The rank must
         * not advertise this capability unless each child runner can restore its
         * own KV/recurrent/terminal-hidden slice from the same speculative step.
         */
        bool supportsMTPSpecStatePublication() const override;
        MTPVerifierRowCapability mtpVerifierRowCapability() const override;

        /**
         * @brief Publish accepted MTP verifier state on every LocalTP child.
         *
         * The same logical step plan is coordinated through the shared
         * common-prefix contract before fan-out.  Today LocalTP receives one
         * accepted-count decision from the rank-level verifier; this hook keeps
         * the publication path symmetric so future per-participant plans can be
         * clamped at the same boundary instead of growing a special case.
         */
        bool publishAcceptedMTPSpecState(
            const MTPSpecStepPlan &plan,
            std::string *error = nullptr) override;
        /**
         * @brief Publish accepted MTP verifier state for a request batch on
         *        every LocalTP or LocalPP participant.
         *
         * The batch form is the canonical vLLM-style publication contract.  A
         * rank-level runner must clamp every request to a common accepted
         * prefix across the topology before any child mutates live KV,
         * recurrent state, or terminal hidden buffers.
         */
        bool publishAcceptedMTPSpecStateBatch(
            const MTPSpecStepPlanBatch &plans,
            std::string *error = nullptr) override;
        /**
         * @brief Publish a grouped decode-equivalent MTP transaction on every
         *        LocalTP or LocalPP participant.
         *
         * The rank first clamps accepted counts through the same common-prefix
         * coordination used by direct batch publication.  It then calls each
         * child runner's grouped decode-equivalent publisher, not the ordinary
         * direct publisher, so LocalTP can use grouped verifier rows without
         * accidentally advertising the stronger all-position contract.
         *
         * @param plans Host-visible accepted-row plan for every logical request.
         * @param error Optional destination for the first participant failure.
         * @return true when every participant published the common accepted
         *         prefix and no child observed a divergent publication plan.
         */
        bool publishGroupedDecodeEquivalentMTPSpecStateBatch(
            const MTPSpecStepPlanBatch &plans,
            std::string *error = nullptr) override;
        /**
         * @brief True when LocalTP has child-resident verifier publication.
         *
         * Multi-child GPU LocalTP only advertises this when every child owns a
         * mirrored full-vocabulary MTP verifier head and can publish the compact
         * outcome it produced itself.  Rank-owned compact metadata uploads are not
         * a production path.
         */
        bool supportsDeviceResidentMTPSpecStatePublication() const override;
        /**
         * @brief Publish LocalTP accepted state from child-resident outcomes.
         *
         * The outcome handle must have been produced by
         * verifyGreedyAllPositionBatchOutcomeOnDeviceResident() on this same
         * RankOrchestrator instance or by the stochastic resident request-batch
         * verifier.  Publication feeds every child the exact handle produced by
         * that child; it must not expand the outcome into host step plans, upload
         * rank compact metadata, or call serial row replay.
         */
        bool publishAcceptedMTPSpecStateBatchFromDeviceOutcome(
            const DeviceSpeculativePublicationRequest &request,
            std::string *error = nullptr) override;
        const float *getAllPositionLogits() const override;
        std::string mtpDecodeUnsupportedReason() const override;
        bool supportsMTPSidecarLogitsStreamHandoff() const override;
        bool supportsMTPDeviceDraftTokenInput() const override;
        bool supportsMTPSidecarPreservesMainState() const override;
        bool supportsMTPShiftedRowReuseFromSidecar() const override;
        /** @return True only when every terminal child graph publishes a complete vocabulary. */
        bool publishesFullVocabularyMTPLogits() const override;
        bool supportsGreedyAllPositionBatchOutcomeOnDevice() const override;
        bool applyPenaltiesOnDevice(
            const LogitPenaltyBatch &penalties,
            int vocab_size) override;
        bool applyPenaltiesToMTPLogitsOnDevice(
            const LogitPenaltyBatch &penalties,
            int vocab_size) override;
        bool applyPenaltiesToAllPositionLogitsOnDeviceRow(
            int row,
            const LogitPenaltyBatch &penalties,
            int vocab_size) override;
        bool applyDeviceOwnedMTPPenaltiesToLogitRows(
            DeviceLogitsSource source,
            int row_count,
            const MTPRequestPenaltyPolicy &penalty_policy) override;
        bool applyDeviceOwnedMTPBranchPenaltiesToLogits(
            int prior_draft_count,
            const MTPRequestPenaltyPolicy &penalty_policy) override;
        bool supportsRowLocalAllPositionPenaltyApplication() const override;
        /**
         * @brief Publish compact prefill samples on every LocalTP participant.
         *
         * Mirrored LocalTP MTP heads produce one full-vocabulary terminal row
         * per logical request on every GPU participant. Each child samples its
         * own row batch and initializes its child-local resident logical-state
         * mailbox. The rank adopts only the immutable mailbox identities after
         * every child succeeds; no token shadow or comparison crosses the host.
         * Participant agreement is authenticated by the complete generation
         * parent and its terminal ledgers.
         *
         * @param request_count Number of compact terminal rows per child.
         * @param params Shared sampling policy for the request batch.
         * @param stochastic_position_seeds Immutable per-request seeds. Draws
         *        remain device-generated from each child's resident positions.
         * @return true when every child published a matching-lifecycle mailbox.
         */
        bool publishMainLogitsBatchSamplesToDeviceResidentState(
            int request_count,
            const SamplingParams &params,
            const uint64_t *stochastic_position_seeds = nullptr) override;
        int sampleGreedyFromMTPLogitsOnDevice() override;
        float lastMTPDraftConfidenceQ() const override
        {
            if (const IInferenceRunner *pp_sidecar = finalPPSidecarRunner())
                return pp_sidecar->lastMTPDraftConfidenceQ();
            if (device_runners_.size() == 1 && device_runners_[0])
                return device_runners_[0]->lastMTPDraftConfidenceQ();
            return 1.0f;
        }
        bool sampleGreedyFromMTPLogitsToDeviceDraftSlot(
            int draft_sample_slot,
            int32_t *out_token) override;
        bool sampleGreedyFromMainLogitsToDeviceTargetSlot(
            int target_sample_slot,
            int32_t *out_token) override;
        int sampleGreedyFromAllPositionLogitsOnDevice(int row) override;
        bool sampleGreedyFromAllPositionLogitsOnDeviceRows(
            int start_row,
            int row_count,
            int32_t *out_tokens) override;
        bool verifyGreedyAllPositionBatchOutcomeOnDevice(
            const int32_t *draft_tokens,
            int draft_token_count,
            const int32_t *stop_tokens,
            int stop_token_count,
            DeviceSpeculativeVerifyBatchOutcome *out) override;
        bool verifyGreedyAllPositionBatchOutcomeOnDeviceResident(
            const int32_t *draft_tokens,
            int draft_token_count,
            const int32_t *stop_tokens,
            int stop_token_count,
            DeviceSpeculativeOutcomeHandle *out_handle) override;
        bool configureMTPRequestStopTokens(
            const std::vector<int32_t> &stop_tokens) override;
        /**
         * @brief Admit complete prompt membership after prefill or prefix restore.
         * @param unique_tokens Sorted unique prompt tokens, excluding generated output.
         * @param request_index Request-owned histogram row; zero for scalar generation.
         * @return Whether every continuation owner published its initialized history.
         */
        bool initializePromptRepetitionHistory(
            std::span<const int32_t> unique_tokens, int request_index = 0) override;

        /** @brief Stage prompt-embedding rows on every participant (each owns its bank). */
        bool stagePromptEmbeddingRows(std::shared_ptr<const PromptEmbeddingRows> rows) override;

        bool configureMTPRequestPenaltyPolicy(
            const MTPRequestPenaltyPolicy &policy) override;
        bool prepareGreedyAllPositionBatchOutcomeGraph(
            int verifier_token_count,
            const int32_t *stop_tokens,
            int stop_token_count,
            const MTPRequestPenaltyPolicy &penalty_policy =
                MTPRequestPenaltyPolicy{}) override;
        bool verifyGreedyAllPositionRequestBatchOutcomesOnDeviceResident(
            const DeviceGreedyBatchOutcomeRequest *requests,
            int request_count,
            DeviceSpeculativeOutcomeHandle *out_handle) override;
        /**
         * @brief Materialize a rank-owned compact verifier handle for response
         *        bookkeeping.
         *
         * This is a compatibility bridge.  It copies from small rank-owned
         * compact arrays, not from row replay, and the publication path consumes
         * the same compact summary before this bridge is needed for response
         * tokens.
         */
        bool copyDeviceSpeculativeOutcomesToHostForDiagnostics(
            const DeviceSpeculativeOutcomeHandle &handle,
            DeviceSpeculativeVerifyBatchOutcome *outcomes) override;
        bool supportsDeviceStochasticMTPVerification() const override;
        bool buildStochasticDistributionOnDevice(
            DeviceLogitsSource source,
            int row,
            DeviceDistributionBuffer buffer,
            int slot,
            const SamplingParams &params,
            int vocab_size) override;
        bool buildStochasticDistributionsOnDevice(
            DeviceLogitsSource source,
            int first_row,
            DeviceDistributionBuffer buffer,
            int first_slot,
            int row_count,
            const SamplingParams &params,
            int vocab_size) override;
        bool buildCapturedStochasticVerifierTargetDistributions(
            int row_count,
            const SamplingParams &params,
            const MTPRequestPenaltyPolicy &penalty_policy,
            int vocab_size) override;
        bool buildStochasticProcessedLogitRowsOnDevice(
            DeviceLogitsSource source,
            int first_row,
            DeviceDistributionBuffer buffer,
            int first_slot,
            int row_count,
            const SamplingParams &params,
            int vocab_size) override;
        int sampleStochasticDraftProposalOnDevice(
            DeviceLogitsSource source,
            int row,
            int slot,
            const SamplingParams &params,
            int vocab_size,
            float threshold) override;
        bool publishCapturedMTPDraftToken(
            int row,
            int slot,
            const MTPRequestPenaltyPolicy &penalty_policy) override;
        bool sampleStochasticDraftProposalOnDeviceDeferred(
            DeviceLogitsSource source,
            int row,
            int slot,
            const SamplingParams &params,
            int vocab_size,
            float threshold) override;
        int sampleStochasticDistributionOnDevice(
            DeviceDistributionBuffer buffer,
            int slot,
            float threshold) override;
        bool sampleStochasticDistributionOnDeviceDeferred(
            DeviceDistributionBuffer buffer,
            int slot,
            float threshold) override;
        bool stageStochasticDraftTokensForDeviceVerification(
            const int32_t *draft_tokens,
            int draft_token_count,
            int first_draft_slot = 0) override;
        bool stageStochasticTargetTokenForDeviceSampling(
            int32_t target_token,
            int target_sample_slot = 0) override;
        /** @copydoc IInferenceRunner::publishMTPDirectTokenHistory */
        bool publishMTPDirectTokenHistory(int target_sample_slot,
            MTPDirectTokenHistoryDisposition disposition) override;
        /** @copydoc IInferenceRunner::publishForcedDeviceResidentConditionToken */
        bool publishForcedDeviceResidentConditionToken(
            int32_t token,
            int target_sample_slot = 0) override;
        bool publishDeviceResidentConditionTokenToTargetSampleSlot(
            const DeviceResidentLogicalSequenceStateHandle &logical_state,
            int request_index,
            int target_sample_slot = 0) override;
        const void *prepareMTPVerifierInputTokensOnDevice(
            int32_t first_token,
            int first_draft_slot,
            int draft_token_count,
            int total_verifier_input_tokens) override;
        const void *prepareMTPVerifierInputTokenBatchOnDevice(
            const DeviceMTPVerifierInputBatchRequest *requests,
            int request_count,
            int logical_padded_seq_len) override;
        const void *prepareMTPVerifierInputTokensOnDeviceFromHostRow(
            const int32_t *verifier_tokens,
            int total_verifier_input_tokens,
            int draft_token_count) override;
        const void *prepareMTPVerifierInputTokensOnDeviceFromDeviceFirstToken(
            int first_target_sample_slot,
            int first_draft_slot,
            int draft_token_count,
            int total_verifier_input_tokens) override;
        bool verifyStochasticDistributionsOnDevice(
            int target_slot,
            int draft_slot,
            int draft_token,
            float accept_threshold,
            float residual_threshold,
            DeviceSpeculativeVerifyResult *out) override;
        bool verifyStochasticDistributionsBatchOnDevice(
            int first_target_slot,
            int first_draft_slot,
            const int32_t *draft_tokens,
            const float *accept_thresholds,
            const float *residual_thresholds,
            int row_count,
            DeviceSpeculativeVerifyResult *out) override;
        bool verifyStochasticDistributionsBatchOutcomeOnDevice(
            int first_target_slot,
            int first_draft_slot,
            const int32_t *draft_tokens,
            const float *accept_thresholds,
            const float *residual_thresholds,
            int row_count,
            int32_t first_token,
            const int32_t *stop_tokens,
            int stop_token_count,
            int bonus_target_slot,
            float bonus_threshold,
            DeviceSpeculativeVerifyBatchOutcome *out,
            uint64_t inverse_sample_seed = 0,
            int inverse_sample_first_logical_position = 0,
            bool use_vllm_probability_rejection = false) override;
        bool verifyStochasticDistributionsBatchOutcomeOnDeviceFirstToken(
            int first_target_slot,
            int first_draft_slot,
            const int32_t *draft_tokens,
            const float *accept_thresholds,
            const float *residual_thresholds,
            int row_count,
            int first_target_sample_slot,
            const int32_t *stop_tokens,
            int stop_token_count,
            int bonus_target_slot,
            float bonus_threshold,
            DeviceSpeculativeVerifyBatchOutcome *out,
            uint64_t inverse_sample_seed = 0,
            int inverse_sample_first_logical_position = 0,
            bool use_vllm_probability_rejection = false) override;
        bool verifyStochasticDistributionsRequestBatchOutcomesOnDeviceResident(
            const DeviceStochasticBatchOutcomeRequest *requests,
            int request_count,
            DeviceSpeculativeOutcomeHandle *out_handle) override;
        bool beginDeviceResidentGeneration(
            const DeviceGenerationAdmissionRequest &request) override;
        /**
         * @brief Reduce participant MTP loop policies into one rank policy.
         *
         * A rank uses native conditional execution only when every participant
         * can execute the requested topology natively. If any valid ROCm or
         * heterogeneous participant requires hosted transaction scheduling,
         * the complete rank uses that policy so collective-bearing transaction
         * graphs remain launched in lockstep. Any unsupported participant makes
         * the rank policy unsupported.
         *
         * @param topology Fixed-depth or dynamic device-selected loop shape.
         * @return One policy shared by every rank-local participant.
         */
        DeviceGenerationExecutionPolicy deviceGenerationExecutionPolicy(
            DeviceGenerationLoopTopology topology) const noexcept override;
        bool materializeDeviceResidentGeneration(
            int request_count,
            int draft_depth,
            DeviceGenerationLoopTopology topology,
            DeviceGenerationSamplingMode sampling_mode) override;
        bool prepareDeviceResidentGenerationContinuation(DeviceGenerationSamplingMode sampling_mode) override;
        bool launchDeviceResidentGeneration() override;
        bool observeDeviceGenerationDispatchTicket(
            sampling_math::DeviceGenerationDispatchTicket *out_ticket)
            override;
        bool submitHostScheduledDeviceGenerationAdvance(
            const sampling_math::DeviceGenerationDispatchTicket &ticket)
            override;
        bool finishDeviceResidentGeneration(
            DeviceGenerationTerminalResult *out_result) override;
        void setMTPAllPositionVerifierSyncDeferralEnabled(bool enabled) override;
        void setMTPMainDecodeSyncDeferralEnabled(bool enabled) override;
        void setCPUOrdinaryGreedyShadowArgmaxEnabled(bool enabled) override;
        bool mainLogitsComplete() const override;

        /**
         * @brief GPU-side greedy sampling for decode
         *
         * Runs argmax on each device's local logits, D2H only the result pair (8 bytes per device).
         * Avoids D2H-ing the entire combined logits tensor (~600 KB for 152K vocab).
         *
         * @return Token ID (>= 0) if on-device sampling succeeded, -1 if not supported
         */
        int sampleGreedyOnDevice() override;

        /**
         * @brief GPU-side sampling with top-k/top-p support
         *
         * For greedy, uses per-device argmax. For non-greedy, runs GPU top-k
         * per device, then host-side merge + softmax + top-p + sample.
         */
        int sampleOnDevice(const SamplingParams &params) override;
        int sampleOnDeviceAtLogicalPosition(
            const SamplingParams &params,
            int logical_position) override;
        bool requiresMPICoordinatedDecodeSampling(const SamplingParams &params) const override;

        /**
         * @brief Enable GPU-side decode sampling (skip D2H gatherLogits for seq_len=1)
         *
         * When enabled, forwardTP() skips gatherLogits for decode tokens.
         * Caller MUST use sampleGreedyOnDevice() instead of logits() for decode.
         */
        void setSkipLogitsGatherDecode(bool skip) override;

        /**
         * @brief Skip logits gather after prefill (seq_len > 1)
         *
         * In the standard generation flow, prefill logits are never consumed —
         * the first generated token comes from a decode step. Skipping the
         * D2H gather eliminates massive PCIe traffic for multi-token forwards.
         */
        void setSkipLogitsGatherPrefill(bool skip) override;

        /** Wait for every participant's exact latest-transaction terminal event. */
        bool waitForLastInferenceCompletionForBenchmark() override;

        void setSuppressTimeline(bool suppress) override;
        void setAccumulatePrefill(bool accumulate) override;
        void flushStageTimeline() override;

        /**
         * @brief Batched forward pass
         *
         * @param token_batches Vector of token sequences
         * @return true if forward pass succeeded
         */
        bool forward_batch(const std::vector<std::vector<int>> &token_batches) override;

        /**
         * @brief Get logits for a specific sequence in batch
         *
         * @param seq_idx Sequence index in batch
         * @return Pointer to logits [padded_seq_len, vocab_size], or nullptr
         */
        const float *getLogits(int seq_idx = 0) const override;

        /**
         * @brief Get current batch size
         */
        int batch_size() const override;

        /**
         * @brief Get padded sequence length for current batch
         */
        int padded_seq_len() const override;

        /**
         * @brief Get sequence lengths for current batch
         */
        const std::vector<int> &sequence_lengths() const override;

        /**
         * @brief Get vocabulary size
         */
        int vocab_size() const override;

        /**
         * @brief Get current parallelism mode (PP, TP, or TP_PP)
         *
         * Returns the effective mode after AUTO resolution.
         * Useful for testing and diagnostics.
         */
        ParallelismMode effectiveMode() const { return mode_; }

        /**
         * @brief Reset request-scoped live inference state on every participant.
         *
         * This is the multi-device request boundary corresponding to
         * IInferenceRunner::resetInferenceState(). It must clear KV/GDN,
         * logical positions, MTP sidecars/handoffs, and request-local metadata
         * across all child runners in lockstep while preserving child graph
         * topology, prepared weights, workspaces, and device contexts.
         */
        void resetInferenceState(const InferenceStateResetRequest &request) override;
        void clear_cache() override;
        /** @copydoc IInferenceRunner::purgePrefixCache */
        bool purgePrefixCache() override;
        /** @copydoc IInferenceRunner::collectPrefixCacheShutdown */
        void collectPrefixCacheShutdown(PrefixCacheShutdown &shutdown) const override;
        /** @copydoc IInferenceRunner::prefixCacheTelemetrySources */
        PrefixCacheTelemetrySources prefixCacheTelemetrySources() const override;
        bool maybeApplyDecodeBoundaryMaintenance(
            uint64_t committed_tokens) override;

        /**
         * @brief Resolve one scheduling policy across the LocalTP domain.
         * @return The shared child policy, or `Unsupported` on disagreement.
         */
        DeviceMoERebalanceMaintenanceExecutionPolicy
        deviceMoERebalanceMaintenanceExecutionPolicy()
            const noexcept override;

        /** @brief Resolve one immutable hosted cadence across all participants. */
        DeviceMoERebalanceHostedObservationSchedule
        deviceMoERebalanceHostedObservationSchedule()
            const noexcept override;

        /** @return Original owned auxiliary endpoints, absent for ordinary/single-domain ranks. */
        std::shared_ptr<MoEOverlayParticipantGraphRunner> rankLocalExpertEndpoints() const noexcept
        {
            return rank_local_expert_endpoints_;
        }
        /** @brief Concatenate exact controller runtime bindings from all children. */
        std::vector<MoEOverlayDeviceControllerRuntimeBinding>
        moeOverlayDeviceControllerRuntimeBindings() const override;

        /** @copydoc IInferenceRunner::installMoEOverlayTransferProgressEpoch */
        bool installMoEOverlayTransferProgressEpoch(
            std::shared_ptr<MappedTransferProgressEpoch> epoch) override;

        /**
         * @brief Validate a graph-embedded known-non-due boundary on every participant.
         *
         * No participant launch is legal here: ordinary HIP decode already
         * owns cadence in its complete graph and MTP owns its accepted-state
         * transaction. The rank checks each participant's immutable topology
         * without a worker-pool rendezvous, event, or D2H.
         */
        bool submitHostScheduledDeviceMoERebalanceKnownNonDueBoundary()
            override;

        /**
         * @brief Observe and compare every participant ticket before launch.
         * @param out_ticket Non-null destination for the authoritative decision.
         * @return true only when all participants published the same decision.
         */
        bool observeDeviceMoERebalanceDispatchTicket(
            DeviceMoERebalanceDispatchTicket *out_ticket) override;

        /**
         * @brief Concurrently submit a previously retained rank decision.
         * @param ticket Authoritative ticket returned by the observation phase.
         * @return true only when every participant accepted its local ticket.
         */
        bool submitHostScheduledDeviceMoERebalanceMaintenance(
            const DeviceMoERebalanceDispatchTicket &ticket) override;
        void drainCompletedDecodeBoundaryMaintenanceDiagnostics() override;

        /**
         * @brief Get current position in cache
         */
        int get_position() const override;

        /** @brief DeepSeek-V4 speculation over every member of the local tensor-parallel domain. */
        [[nodiscard]] bool hasPreparedDSparkCUDAProgram() const noexcept override;
        [[nodiscard]] bool hasAdmittedDSparkCUDARequest() const noexcept override;
        [[nodiscard]] int committedDSparkCUDAFrontier() const override { return get_position(); }
        void admitDSparkCUDARequest(deepseek4::DSparkCUDAGenerationRequest request) override;
        [[nodiscard]] deepseek4::DSparkCUDAWindowResult decodeDSparkCUDAWindow(DecodeStepBudget budget) override;

        /**
         * @brief Get execution path type
         */
        ExecutionPath executionPath() const override;

        /**
         * @brief Get architecture name
         */
        const char *architecture() const override;
        uint64_t moePlacementEpoch() const override;
        uint64_t moeRuntimeMovementEpoch() const override;

        /** @copydoc IInferenceRunner::prefixMovementStages */
        MoEOptimizationStages<PrefixMovementEpochObservation>
        prefixMovementStages() const override;
        /** @copydoc IInferenceRunner::moeOptimizationStatus */
        MoEOptimizationStatus moeOptimizationStatus() const override;
        /** @copydoc IInferenceRunner::moeOptimizationMovementLedger */
        MoEOptimizationMovementLedger moeOptimizationMovementLedger() const override;

        /**
         * @brief Aggregate per-runner runtime state for prefix-cache/MTP probes.
         * @param capture_policy Exact diagnostic ranges, forwarded unchanged to participants.
         * @return Immutable combined cache and terminal-state evidence.
         */
        PrefixRuntimeStateSnapshot prefixStateProbe(
            const PrefixProbeCapturePolicy &capture_policy = PrefixProbeCapturePolicy::fromEnvironment()) const override;

        PrefixLookupResult lookupPrefix(const std::vector<int32_t> &tokens) override;
        /** @copydoc IInferenceRunner::prefixRestoreMetadata */
        PrefixRestoreMetadata prefixRestoreMetadata(const PrefixLookupResult &hit) const override;
        /** @copydoc IInferenceRunner::preparePrefixHarvest */
        bool preparePrefixHarvest(
            const PrefixLookupResult &admission,
            const std::vector<int32_t> &tokens,
            const PrefixHarvestSchedule &schedule) override;
        bool populatePrefix(const PrefixLookupResult &hit, int seq_idx = 0) override;
        /** @copydoc IInferenceRunner::harvestPrefix */
        bool harvestPrefix(
            const PrefixLookupResult &admission,
            const std::vector<int32_t> &tokens,
            int prompt_token_count) override;
        bool restorePrefixTerminalState(const PrefixLookupResult &hit) override;
        PrefixStateSnapshot captureLivePrefixState(int seq_idx = 0) const override;
        PrefixStateSnapshot captureLivePrefixCheckpoint(
            const PrefixCheckpointCaptureRequest &request) const override;
        bool restoreLivePrefixState(const PrefixStateSnapshot &snapshot, int seq_idx = 0) override;
        bool truncateLivePrefixState(int cached_tokens, int seq_idx = 0) override;

        // =====================================================================
        // Hidden State API (for Pipeline Parallelism nesting)
        // =====================================================================

        /**
         * @brief Get final hidden state from last forward pass
         *
         * In TP mode: Delegates to primary device runner (device_runners_[0])
         * In PP/TP_PP mode: Delegates to last stage runner (has final hidden state)
         *
         * @return Pointer to hidden state tensor, or nullptr if unavailable
         */
        TensorBase *getHiddenState() override;
        const TensorBase *getHiddenState() const override;

        /**
         * @brief Set initial hidden state for forward pass
         *
         * In TP mode: Sets on ALL device runners (all need same input)
         * In PP/TP_PP mode: Sets on first stage runner (stage 0 receives input)
         *
         * @param hidden_state Tensor containing hidden state [seq_len, d_model]
         */
        void setHiddenState(TensorBase *hidden_state) override;

        /**
         * @brief Check if this orchestrator has hidden state set for next forward
         *
         * @return true if setHiddenState was called and not yet consumed/cleared
         */
        bool hasHiddenStateInput() const override;

        /**
         * @brief Clear hidden state input (reset to normal embedding mode)
         *
         * In TP mode: Clears on all device runners
         * In PP/TP_PP mode: Clears on first stage runner
         */
        void clearHiddenStateInput() override;

        // =====================================================================
        // Snapshot API (from IInferenceRunner)
        // =====================================================================

        /**
         * @brief Enable snapshot capture on all device runners
         *
         * @param output_dir Directory for snapshot output
         */
        void enableSnapshotCapture(const std::string &output_dir = "") override;
        void setSnapshotCaptureFilter(const std::vector<std::string> &keys) override;

        /**
         * @brief Disable snapshot capture on all device runners
         */
        void disableSnapshotCapture() override;

        /**
         * @brief Clear snapshots on all device runners
         */
        void clearSnapshots() override;

        /**
         * @brief Get snapshot from primary device runner
         *
         * @param key Snapshot identifier
         * @param out_size Output size in bytes
         * @return Pointer to snapshot data, or nullptr if not found
         */
        const float *getSnapshot(const std::string &key, size_t &out_size) const override;

        /**
         * @brief Get snapshot with 2D shape metadata
         *
         * Delegates to device runners/PP stages, preserving shape info.
         */
        SnapshotInfo getSnapshotWithShape(const std::string &key) const override;

        /**
         * @brief Get all snapshot keys from primary device runner
         */
        std::vector<std::string> getSnapshotKeys() const override;

        /**
         * @brief Get tensor-parallel aware snapshot for a stage
         *
         * Retrieves snapshots from ALL device runners and combines them
         * according to the stage's sharding mode.
         *
         * @param key Snapshot identifier (e.g., "layer0_ATTENTION_CONTEXT")
         * @return TPSnapshot with per-device data and combined view
         */
        TPSnapshot getTPSnapshot(const std::string &key) const;

        /**
         * @brief Compare bounded device-owned MTP state across LocalTP children.
         *
         * This diagnostic is called only after a replicated snapshot has
         * already failed exact participant combination and only when the
         * explicit graph-reuse diagnostic switch is enabled. Each child
         * exports compact error-path digests through its exact stream; the
         * returned text identifies every mismatching lifecycle boundary.
         * Correctness never depends on these host-visible hashes.
         *
         * @return Empty text when diagnostics are disabled, otherwise a
         *         participant-by-participant mismatch description.
         */
        std::string describeFailedMirroredMTPState() const;

        /**
         * @brief Get all snapshot keys with their sharding modes
         *
         * @return Vector of (key, sharding_mode) pairs
         */
        std::vector<std::pair<std::string, SnapshotShardingMode>> getSnapshotKeysWithSharding() const;

        // =====================================================================
        // Profiling API (from IInferenceRunner)
        // =====================================================================

        /**
         * @brief Get aggregated executor statistics
         *
         * Returns combined stats from all device runners.
         *
         * @return Pointer to aggregated stats, or nullptr if unavailable
         */
        const GraphExecutorStats *executorStats() const override;

        /**
         * @brief Reset statistics on all device runners
         */
        void resetExecutorStats() override;

        // =====================================================================
        // Orchestration API (from IInferenceRunner)
        // =====================================================================

        /**
         * @brief Check if a PlacementPlan is configured
         */
        bool hasPlacementPlan() const override;

        /**
         * @brief Get the PlacementPlan (from primary device runner)
         */
        const PlacementPlan &getPlacementPlan() const override;

        // =====================================================================
        // IRankOrchestrator Interface
        // =====================================================================

        /**
         * @brief Get number of devices in LOCAL TP
         *
         * @return Device count (>= 1)
         */
        int device_count() const override;

        /**
         * @brief Get inference runner for a specific device
         *
         * @param device_idx 0-based device index
         * @return Pointer to device's inference runner
         * @throws std::out_of_range if device_idx >= device_count()
         */
        IInferenceRunner *deviceRunner(int device_idx) override;

        /**
         * @brief Get inference runner for a specific device (const)
         *
         * @param device_idx 0-based device index
         * @return Const pointer to device's inference runner
         * @throws std::out_of_range if device_idx >= device_count()
         */
        const IInferenceRunner *deviceRunner(int device_idx) const override;

        /**
         * @brief Get LOCAL TP context
         *
         * @return Pointer to TP context (may be nullptr for single device)
         */
        ILocalTPContext *localTPContext() override;

        /**
         * @brief Get LOCAL TP context (const)
         *
         * @return Const pointer to TP context
         */
        const ILocalTPContext *localTPContext() const override;

        /**
         * @brief Check if all devices are ready
         *
         * @return true if all device runners are initialized and ready
         */
        bool allDevicesReady() const override;

        /**
         * @brief Synchronize all devices
         *
         * Ensures all pending operations have completed.
         */
        void synchronizeDevices() override;

        MoERebalanceController *moeRebalanceController() const;
        std::vector<MoERebalanceController *> moeRebalanceControllers() const override;
        MoERebalanceController *moeRebalanceControllerForDomain(
            const std::string &domain_id) const override;
        MoEOverlayAuthorityExecutionKind
        moeOverlayAuthorityExecution() const override;
        /** @copydoc IInferenceRunner::requireMoEPipelineRuntimeOwnership */
        void requireMoEPipelineRuntimeOwnership(MoEPipelineOwnershipValidation frontier) const override;
        bool deviceResidentMoEOverlayMaintenanceReady() const override;

        struct MoEExpertMaskSnapshot
        {
            std::string domain_id;
            std::vector<std::vector<std::vector<bool>>> masks_by_participant;
            std::optional<std::vector<std::vector<std::vector<bool>>>> transfer_masks_by_participant;

            bool empty() const
            {
                return masks_by_participant.empty();
            }

            const std::vector<std::vector<std::vector<bool>>> *transferMasks() const
            {
                return transfer_masks_by_participant.has_value()
                           ? &transfer_masks_by_participant.value()
                           : nullptr;
            }
        };

        struct PreparedMoEExpertMaskUpdate
        {
            std::string domain_id;
            std::vector<std::vector<std::vector<bool>>> masks_by_participant;
            std::vector<ReceivedWeightsMap> received_by_device;
            std::vector<bool> gpu_direct_prepare_ok_by_device;

            bool empty() const
            {
                return masks_by_participant.empty();
            }
        };

        /**
         * Snapshot active and transfer masks from a controller on the caller thread.
         *
         * Async prepare must not read controller state while decode continues to
         * update runtime histograms, so callers freeze the masks first and pass
         * the snapshot to prepareMoEExpertMaskTransfersForAllDevices().
         */
        MoEExpertMaskSnapshot snapshotMoEExpertMasksForAllDevices(
            const MoERebalanceController &controller,
            const ExpertReplicaSet *replica_arrivals = nullptr,
            const MoELayeredExpertOwnership *previous_ownership = nullptr) const;

        /**
         * Prepare local expert arrivals for a future mask publication.
         *
         * This snapshots the publish masks and gathers/stages received weights.
         * Same-backend GPU arrivals are staged into transfer slots only; active
         * GEMM tables and masks are mutated later by publishPreparedMoEExpertMasksForAllDevices().
         */
        PreparedMoEExpertMaskUpdate prepareMoEExpertMaskTransfersForAllDevices(
            const std::vector<std::vector<std::vector<bool>>> &masks_by_participant,
            const std::string &domain_id = {},
            const std::vector<std::vector<std::vector<bool>>> *transfer_masks_by_participant = nullptr);

        /// Publish a previously-prepared mask update. This is the only phase
        /// that should mutate active MoE masks once async staging is enabled.
        bool publishPreparedMoEExpertMasksForAllDevices(
            const PreparedMoEExpertMaskUpdate &prepared);
        void clearPendingGpuDirectExpertTransfersForAllDevices();
        bool applyMoEExpertMasksForAllDevices(
            const MoERebalanceController &controller,
            const ExpertReplicaSet *replica_arrivals = nullptr,
            const MoELayeredExpertOwnership *previous_ownership = nullptr);
        bool applyMoEExpertMasksForAllDevices(
            const std::vector<std::vector<std::vector<bool>>> &masks_by_participant,
            const std::string &domain_id = {},
            const std::vector<std::vector<std::vector<bool>>> *transfer_masks_by_participant = nullptr);
        void setExpertReplicaSetForAllDevices(const ExpertReplicaSet &replicas);

    private:
        /** @brief Original source invocation retained across all TP participant launches and terminal closes. */
        friend struct test::RankRetainedStorageRetirementReplayAccess;
        /**
         * @brief Snapshot distinct original model-published source owners, independently of child success.
         * @param consumers Canonical ModelContext entries, locked by the caller during enumeration.
         * @param belongs Predicate authenticating the original parent or an actual returned child.
         * @return Each selected non-null participant once, in canonical publication order.
         * @note Failed constructors can publish sources without returning a DGO. Their model entries
         * still own retirement obligations; a successful-child roster is not a publication ledger.
         */
        template<class Consumers, class Belongs>
        static auto originalPublishedStorageParticipants(const Consumers& consumers, Belongs belongs)
        {
            using Owner = decltype(consumers.begin()->second.participants);
            std::vector<Owner> originals;
            for (const auto& [device, consumer] : consumers) {
                const auto& original = consumer.participants;
                if (original && belongs(device, original) &&
                    std::find(originals.begin(), originals.end(), original) == originals.end())
                    originals.push_back(original);
            }
            return originals;
        }
        /**
         * @brief Retire every original participant and its group, preserving the first failure.
         * @param participants Original participant owners, in authored order.
         * @param retire Terminal-only operation on one original owner; it must retain native failure guards.
         * @param finish Original CPU/adopted-right cleanup, attempted even when a participant fails.
         * @param afterProof Channel admission retirement, called only after all required native proofs succeed.
         * @throws The first missing-proof exception, otherwise the first retired-service failure, after every owner is attempted.
         * @note This does not authorize data clearing after missing native completion proof.
         */
        template<class Participants,class Retire,class Finish,class AfterProof>
        static void retireOriginalStorageParticipants(const Participants& participants,Retire retire,Finish finish,AfterProof afterProof) {
            std::exception_ptr semantic, unproven;
            const auto observe = [&](auto &&operation) {
                try { operation(); }
                catch (const RetiredStorageRequestFailure &) {
                    if (!semantic) semantic = std::current_exception();
                }
                catch (...) {
                    if (!unproven) unproven = std::current_exception();
                }
            };
            for (const auto &participant : participants)
                observe([&] { retire(participant); });
            observe(finish);
            // Channel retirement is not CPU cleanup: it is permitted only
            // after every required original native endpoint is proven retired.
            if (!unproven) observe(afterProof);
            // A later missing native proof outranks any earlier service failure.
            if (unproven) std::rethrow_exception(unproven);
            if (semantic) std::rethrow_exception(semantic);
        }
        /**
         * @brief Prove original source producers before releasing mapped storage waits on a failed host attempt.
         * @param participants Actual original source/reader DGO owners.
         * @param cancel Same original request CPU/reader/native failure signal, never a storage-release guess.
         * @param prove Producer-only original native terminal publication; no follower terminal wait.
         * @param cancelStorage Exact original StorageOwners cancellation, permitted only after every source proof.
         * @throws First unproven terminal/cancellation failure after attempting every source producer.
         */
        template<class Participants,class Cancel,class Prove,class CancelStorage>
        static void failOriginalSourceAttempt(const Participants& participants,Cancel cancel,Prove prove,CancelStorage cancelStorage) {
            std::exception_ptr cancellation_failure;
            try { cancel(); } catch (...) { cancellation_failure=std::current_exception(); }
            retireOriginalStorageParticipants(participants,prove,[]{},[&] {
                // Every original producer is now physically proven. Attempt
                // exact storage cancellation even if the earlier failure
                // signal reported an ownership error, then retain its first
                // exception. Neither cancellation phase may manufacture the
                // typed semantic "already retired" classification.
                try { cancelStorage(); }
                catch (...) { if (!cancellation_failure) cancellation_failure=std::current_exception(); }
                if (cancellation_failure) {
                    try { std::rethrow_exception(cancellation_failure); }
                    catch (const std::exception& failure) {
                        std::throw_with_nested(std::runtime_error(std::string("Original source cancellation phase failed: ")+failure.what()));
                    }
                    catch (...) {
                        std::throw_with_nested(std::runtime_error("Original source cancellation phase failed with a non-standard exception"));
                    }
                }
            });
        }
        /** @brief Close a failed host attempt off all original participant workers before outer publisher abort drains owners. */
        void failRetainedSourceAttempt(const char* operation) noexcept;
        /** @brief Withdraw collected source-specific TP failure captures before final channel teardown or source rearm. */
        void retireRetainedSourceFailureCallback();
        /**
         * @brief Consume every original constructor result before propagating failure.
         * @param futures Exactly the submitted construction jobs; no replacement jobs.
         * @param retain Nonthrowing transfer into the original pre-reserved child owner.
         * @param abort Signal the original cohort before waiting for another result.
         * @param first Original async-launch failure, if submission was partial.
         * @return First original exception after all submitted jobs were consumed.
         * This helper owns no protocol state and grants no native completion proof.
         */
        template<class Futures, class Retain, class Abort>
        static std::exception_ptr collectOriginalParticipantConstructors(
            Futures& futures, Retain retain, Abort abort, std::exception_ptr first = {})
        {
            using Result = decltype(futures.front().get());
            static_assert(std::is_nothrow_invocable_v<Retain, Result>);
            const auto signal = [&] {
                try { abort(); }
                catch (...) { if (!first) first = std::current_exception(); }
            };
            if (first) signal();
            for (auto& future : futures) {
                try {
                    auto result = future.get();
                    if (result.failure) {
                        if (!first) first = result.failure;
                        signal();
                    }
                    retain(std::move(result));
                } catch (...) {
                    if (!first) first = std::current_exception();
                    signal();
                }
            }
            return first;
        }
        struct RetainedSourceAdmission;
        std::unique_ptr<RetainedSourceAdmission> retained_source_admission_;
        /** @brief Arm every original source channel before any TP participant can launch. */
        void prepareRetainedSourceAdmission();
        /**
         * @brief Await every original native/adopted right before classifying failed service retirement.
         * @param prior_unproven Original cancellation-identity failure; preserve it after attempting all peers.
         * @throws RetiredStorageRequestFailure Only after all native proofs; any missing proof remains fatal.
         */
        void awaitRetainedSourceAdmission(std::exception_ptr prior_unproven = {});

        /** @return The sole TP publication root; PP stages retain independent namespaces. */
        const IInferenceRunner *moeOptimizationOwner() const;
        /**
         * @brief Construct the sole participant pool using its original execution ownership.
         * @param participants Original selected child-owner vector, including PP stages.
         * @return GPU-control partition placement for flat homogeneous GPU ranks;
         *         CPU/mixed/nested pipeline compute retains inherited placement.
         * @throws std::exception For missing child identities or failed cold construction.
         */
        [[nodiscard]] std::unique_ptr<TPWorkerPool> makeParticipantWorkerPool(
            const std::vector<std::unique_ptr<IInferenceRunner>> &participants) const;
        // =====================================================================
        // Private Constructor (for createForTest)
        // =====================================================================

        /**
         * @brief Private constructor for factory method
         */
        RankOrchestrator(
            std::shared_ptr<IModelContext> model_ctx,
            std::vector<std::unique_ptr<IInferenceRunner>> device_runners,
            std::unique_ptr<ILocalTPContext> tp_ctx,
            const Config &config);

        // =====================================================================
        // Private Methods
        // =====================================================================

        /**
         * @brief Initialize device runners from configuration
         */
        void initializeDeviceRunners();

        /** @brief Retire all original child graph borrowers, then detach runtime
         * storage authorities before any child arena or collective context dies.
         * Also closes successfully constructed siblings after a constructor fails.
         */
        void retireChildTopologyBeforeSharedStorageDetach();

        /**
         * @brief Whether this rank owns the main forward logits boundary.
         *
         * Ordinary TP ranks own an LM head. A TP rank nested inside a PP stage
         * instead follows the stage's typed graph contract: non-terminal stages
         * publish hidden activations and must never allocate, gather, or expose a
         * host logits aggregate. This predicate is the single authority used by
         * construction, forward completion, and the public logits accessor.
         *
         * @return true when the active rank topology includes the LM head.
         */
        bool ownsMainForwardLogits() const noexcept;

        /**
         * @brief Initialize device runners for PP mode
         *
         * Creates one DeviceGraphOrchestrator per PP stage (or one
         * RankOrchestrator per stage for TP+PP mode), adopting any
         * pre-constructed per-stage LOCAL TP context owned by the caller.
         */
        void initializePPDeviceRunners(
            std::unordered_map<int, std::unique_ptr<ILocalTPContext>> *precreated_pp_stage_tp_contexts = nullptr);

        /**
         * @brief Freeze the participant-local graph order for LocalPP.
         *
         * Every stage declares either a host-owned graph or a retained native
         * executable family. The resulting immutable plan becomes the sole
         * authority for setup cardinality, legal heterogeneous segmentation,
         * and complete transaction traversal.
         *
         * @throws std::runtime_error when a stage has no concrete graph owner.
         */
        void initializePPGraphExecutionPlan();

        /**
         * @brief Validate the frozen graph owners before a pipeline transaction.
         * @param operation Stable operation name for precise diagnostics.
         * @return True when identities remain unchanged and every required
         *         native executable family has been materialized.
         */
        [[nodiscard]] bool validatePPGraphTransactionReady(
            const char *operation) const noexcept;

        /**
         * @brief Publish evidence after an exact complete pipeline traversal.
         *
         * The typed execution plan validates completion first. PerfStats is
         * emitted only after that authority accepts the transition and is
         * therefore observation rather than runtime control state.
         *
         * @param phase Stable inference phase (`prefill` or `decode`).
         * @param completed_segments Segments completed by each transaction.
         * @param transaction_count Identical complete transactions represented.
         */
        void recordCompletedPPGraphTransactions(
            const char *phase,
            std::size_t completed_segments,
            std::size_t transaction_count = 1u) const;

        /**
         * @brief Initialize PP context for inter-stage transfers
         *
         * Creates HierarchicalPPContext with appropriate stage types
         * (single device or TP domain) based on configuration.
         */
        void initializePPContext();

        /**
         * @brief Fan a typed host-token batch entrypoint out to all participants.
         *
         * The member-function pointer is the semantic policy: callers choose
         * ordinary batch inference or grouped-MTP verification explicitly. The
         * shared implementation keeps participant launch, exception handling,
         * and aggregate batch-state publication identical between the roles.
         *
         * @param token_batches Logical host token rows.
         * @param entrypoint Exact child-runner API to invoke.
         * @param operation Stable operation name used in fatal diagnostics.
         * @return true when every participant succeeds.
         */
        bool forwardHostTokenBatchAcrossDevices(
            const std::vector<std::vector<int>> &token_batches,
            bool (IInferenceRunner::*entrypoint)(
                const std::vector<std::vector<int>> &),
            const char *operation);

        /**
         * @brief Execute forward pass in TP mode (parallel)
         *
         * All devices execute the same layers in parallel with sharded weights.
         * AllReduce after row-parallel ops, AllGather for logits.
         *
         * @param tokens Input token IDs
         * @param seq_len Sequence length
         * @return true if forward pass succeeded on all devices
         */
        /** @brief Rank-local dispatch policy for one symmetric main forward. */
        enum class MainForwardDispatch : uint8_t
        {
            Automatic = 0, ///< Invoke each child's ordinary forward entry point.
            Prefill, ///< Invoke each child's explicit prefill entry point.
            RestoredPrefixMTPDecodeBridge, ///< Invoke each child's typed bridge entry point.
        };

        bool forwardTP(
            const int *tokens,
            int seq_len,
            MainForwardDispatch dispatch = MainForwardDispatch::Automatic,
            int restored_prefix_tokens = 0,
            const PrefillChunkSchedulerPolicy *chunk_schedule_policy = nullptr,
            int chunk_schedule_pad_token_id = 0,
            bool chunk_schedule_allow_padded_execution = false);

        /**
         * @brief Execute forward pass in PP mode (sequential)
         *
         * Stages execute sequentially with hidden state transfers between stages.
         * Each stage processes a subset of layers.
         *
         * @param tokens Input token IDs
         * @param seq_len Sequence length
         * @return true if forward pass succeeded
         */
        bool forwardPP(
            const int *tokens,
            int seq_len,
            MainForwardDispatch dispatch = MainForwardDispatch::Automatic,
            int restored_prefix_tokens = 0);

        /**
         * @brief Execute one root-planned bucket schedule across PP stages.
         *
         * Each physical chunk traverses every stage before the next chunk is
         * admitted. This preserves pipeline KV cursors and transfers the full
         * padded activation bucket while advancing logical state only by live
         * rows. Nested TP stages retain their own concurrent child dispatch.
         *
         * @param tokens Complete live-token range owned by this schedule.
         * @param seq_len Number of live tokens in @p tokens.
         * @param policy Root-authored bucket and logical-position policy.
         * @param pad_token_id Padding token captured by the retained family.
         * @param allow_padded_execution Whether GPU stages may execute padding.
         * @return True after every chunk crosses every stage exactly once.
         */
        bool forwardPPPrefillChunkSchedule(
            const int *tokens,
            int seq_len,
            const PrefillChunkSchedulerPolicy &policy,
            int pad_token_id,
            bool allow_padded_execution);

        /**
         * @brief Worker join timeout for TP runner operations.
         *
         * Collective timeouts are enforced inside LocalTP/NCCL/RCCL rendezvous
         * calls. Worker joins wait for the per-device runner operation to finish
         * so snapshot-heavy parity/debug forwards are not mistaken for a stuck
         * single collective.
         */
        int effectiveTPWorkerJoinTimeoutMs() const;

        /**
         * @brief Return the PP stage that owns MTP sidecar execution.
         *
         * In pipeline-parallel decode the normal verifier/replay path still
         * runs through every PP stage via forwardPP().  The Qwen3.6 MTP
         * sidecar, however, consumes the terminal hidden row and produces
         * sidecar logits, so it belongs to the final PP stage: the same stage
         * that owns output norm and the LM head.  Keeping this helper explicit
         * avoids accidentally treating PP stages like TP participants.
         */
        IInferenceRunner *finalPPSidecarRunner();

        /**
         * @brief Const overload of finalPPSidecarRunner().
         */
        const IInferenceRunner *finalPPSidecarRunner() const;

        /**
         * @brief Refresh rank-owned public sequence metadata from the primary child runner.
         *
         * DeviceGraphOrchestrator instances own the real KV, recurrent, short-conv,
         * terminal-hidden, and logits payloads.  RankOrchestrator still exposes
         * aggregate `position`, `padded_seq_len`, and `sequence_lengths` through
         * the same IInferenceRunner API, and debug/replay code reads those values
         * when comparing committed MTP state against serial replay.
         *
         * MTP spec-state publication is unusual because a verifier graph may first
         * advance rank-level bookkeeping for all verifier rows, then each child
         * runner publishes only the accepted prefix.  After publication succeeds,
         * the rank wrapper must adopt the child-visible accepted boundary so a
         * rejected correction token remains pending instead of looking as though
         * the rank already consumed it.
         */
        void refreshAggregateSequenceStateFromPrimaryRunnerAfterPublication();

        /**
         * @brief Aggregate stats from all device runners
         */
        void aggregateStats() const;

        /**
         * @brief Apply runtime-specific TP snapshot sharding overrides.
         *
         * Static schemas describe architectural defaults, but some snapshot
         * lifetimes depend on the concrete model dimensions and TP degree.  GQA
         * K/V streams are the important example: when n_kv_heads is smaller
         * than the TP degree, every participant owns the complete K/V view
         * rather than a column slice.  This helper keeps K/V projection, RoPE,
         * append-source, cache, and effective-attention snapshots under one
         * first-class runtime owner instead of scattering ad hoc overrides.
         */
        void applyRuntimeSnapshotShardingOverrides();

        /**
         * @brief Return whether this LocalTP rank owns replicated MTP dense graphs.
         *
         * The retained MTP sidecar policy is independent of the main model's
         * tensor-parallel layout.  When the policy replicates the predictor,
         * dense and shared-expert checkpoints contain one complete tensor on
         * every participant and must not be concatenated or reduced by the
         * diagnostic collector.
         */
        bool replicatedMTPSidecarSnapshotsActive() const noexcept;

        /**
         * @brief Identify MTP checkpoints whose authority remains outside the
         *        replicated dense/shared predictor block.
         * @param stage_type Schema-facing checkpoint stage type.
         * @return True for embedding, terminal-head, or ExpertOverlay partial
         *         publications that retain their ordinary schema sharding.
         */
        static bool mtpSnapshotRetainsIndependentSharding(
            const std::string &stage_type);

        SnapshotShardingMode resolveSnapshotShardingMode(const std::string &key) const;
        /**
         * @brief Check the typed main Decode phase and declared replicated dense placement.
         * @return True only within the existing admitted decode-row envelope.
         */
        bool phaseSplitReplicatedDecodeSnapshotsActive() const;
        /**
         * @brief Check whether ordinary Decode binds a complete embedding per participant.
         *
         * Fully replicated dense decode and the embedding-only mirrored policy
         * both use full-vocabulary lookup weights. Their complete rows must be
         * checked as replicas instead of summed as vocabulary-shard partials.
         * The caller separately excludes MTP depths and condition namespaces.
         *
         * @return True only for the actual Decode phase, admitted row envelope,
         *         and an explicit dense TP full-vocabulary embedding placement.
         */
        bool phaseSplitReplicatedDecodeEmbeddingSnapshotsActive() const;
        /** @brief Identify existing dense/shared row-output semantics replicated in decode. */
        static bool isPhaseSplitReplicatedDecodeSnapshotKey(const std::string &key);
        /**
         * @brief Identify exact FA/GDN dense-intermediate semantics replicated by ordinary decode.
         * @param key Main semantic snapshot key; callers exclude depth and condition scopes.
         * @return True for the declared attention block, excluding vocabulary/routed experts.
         */
        static bool isPhaseSplitReplicatedAttentionSnapshotKey(const std::string &key);

        /**
         * @brief Replay rank-level logits gather policy into gatherers/children.
         *
         * The skip flags are part of the rank runner contract: callers that use
         * GPU-side sampling expect every nested runner to avoid publishing
         * full logits to host during decode.  Keep this centralized so late
         * gatherer construction and nested TP/PP runners inherit the same
         * policy.
         */
        void applyLogitsGatherSkipFlags();

        /**
         * @brief Resolve the backend used by rank-owned GPU logits operations.
         *
         * Production ranks have no injected resolver and therefore use the
         * process-wide BackendManager.  The createForTest() constructor installs
         * a resolver that deliberately returns nullptr, allowing unit tests to
         * exercise CUDA/ROCm-shaped placement metadata without initializing a
         * physical GPU runtime.
         *
         * @param device GPU device that owns the logits payload.
         * @return Backend for the device, or nullptr when backend access is
         *         intentionally unavailable.
         */
        IBackend *resolveLogitsBackend(DeviceId device) const;

        /**
         * @brief Forward same-domain LocalTP child runtime histograms into the
         *        selected rebalance controller.
         *
         * Each DeviceGraphOrchestrator owns its runtime MoE table and registers
         * histogram sync callbacks against its local controller.  Rank-level
         * rebalancing, however, runs through a single selected controller per
         * domain.  This bridge keeps that selected controller's host view
         * representative of every LocalTP participant.
         */
        void wireLocalTPMoERuntimeHistogramSyncs();

        // =====================================================================
        // Member Variables
        // =====================================================================

        /// Model context (shared across device runners)
        std::shared_ptr<IModelContext> model_ctx_;

        /// PP activation transfer contract (built during initializePPDeviceRunners)
        std::unique_ptr<PPActivationContract> pp_activation_contract_;

        /**
         * @brief Immutable LocalPP graph and transfer-boundary lifecycle.
         *
         * Child runners retain their participant-local graph executables. This
         * rank-owned plan joins those owners into one ordered transaction
         * without creating a nested multi-device graph.
         */
        std::unique_ptr<PipelineGraphExecutionPlan>
            pp_graph_execution_plan_;

        /**
         * @brief LOCAL TP context for collective operations (TP mode).
         *
         * This member must remain declared before `device_runners_` and
         * `tp_worker_pool_`. Reverse member destruction then joins worker
         * threads and destroys native graph owners before LocalTPContext may
         * abort NCCL/RCCL communicators after a fatal cancellation.
         */
        std::unique_ptr<ILocalTPContext> tp_ctx_;
        std::shared_ptr<const class Qwen4ExpReplicatedPLECohort> replicated_ple_cohort_; ///< Source/cohort metadata; actual Rank request and child authorities remain unchanged.
        /** @return Actual full-main DGO child order for immutable local rollback provenance. */
        std::vector<const IInferenceRunner *> replicatedPLEPrefixOwners() const;

        /// LOCAL PP context for inter-stage transfers (PP mode)
        std::unique_ptr<ILocalPPContext> pp_ctx_;

        /** Native pipeline collective/edges outlive every participant graph.
         * The rank destructor first retires the separately composed parents while
         * their borrowed DGO events/streams are alive. Reverse member destruction
         * then releases participant graphs before this remaining transport owner.
         * Only the tail owns generation; followers own their layer state. */
        std::unique_ptr<PipelineDeviceGeneration> pp_device_generation_;

        /// Effective parallelism mode (resolved from config)
        ParallelismMode mode_ = ParallelismMode::TP;

        /**
         * @brief Per-device inference runners and native collective-graph owners.
         *
         * In TP mode there is one runner per device; in PP mode there is one
         * runner per stage. These members are destroyed before `tp_ctx_`, which
         * is the mandatory NCCL/RCCL graph-reference release order.
         */
        std::vector<std::unique_ptr<IInferenceRunner>> device_runners_;
        /** The window of a serving session over all devices. It holds captures of device_runners_, so it goes before them. */
        std::unique_ptr<class IServingWindowDevice> gpu_serving_group_;
        /** Original same-rank expert parent family; never inserted into the TP cohort. */
        std::shared_ptr<MoEOverlayParticipantGraphRunner> rank_local_expert_endpoints_;

        /// PP stage runners (when stages are TP domains, these are RankOrchestrator)
        /// Only used in TP+PP mode - in pure PP mode, device_runners_ holds stage runners
        std::vector<std::unique_ptr<IInferenceRunner>> pp_stage_runners_;

        /** Explicit policy/topology installed by the latest graph materialization. */
        std::optional<DeviceGenerationExecutionPolicy>
            materialized_device_generation_execution_policy_;
        std::optional<DeviceGenerationLoopTopology>
            materialized_device_generation_loop_topology_;
        /** Per-participant authenticated tickets retained between observe/submit. */
        std::vector<sampling_math::DeviceGenerationDispatchTicket>
            rank_hosted_device_generation_tickets_;
        /** Reusable worker-result scratch avoiding per-step heap allocs on hosted fan-outs. */
        std::vector<TPWorkerPool::WorkerResult> hosted_worker_results_scratch_;
        /**
         * @brief Rank-owned admission state for the first hosted transaction.
         *
         * An ordinary continuation whose leading token was already emitted
         * begins with a real sparse decode graph, unlike a fresh prefill whose
         * first hosted operation is only a scalar sample.  The rank must open
         * that one shared ExpertOverlay sequence before its symmetric children
         * enter the retained graph.  Encoding the transition explicitly keeps
         * participant scheduling order from becoming lifecycle authority.
         */
        enum class HostedInitialGraphSequence : std::uint8_t
        {
            Inactive = 0, ///< No resident-generation request is admitted.
            NotRequired, ///< Initial operation has no rank-wide sparse graph.
            Required, ///< Hosted ordinary continuation awaits sequence admission.
            Admitted, ///< The rank opened the initial depth-zero sequence.
        };
        HostedInitialGraphSequence hosted_initial_graph_sequence_ =
            HostedInitialGraphSequence::Inactive;
        /**
         * Allocation-free participant tickets for ordinary HIP MoE cadence.
         *
         * The device controller ABI supports at most eight participants. A
         * fixed array keeps the per-token hosted scheduler from allocating and
         * retains each participant's lifecycle identity between observe/submit.
         */
        std::array<DeviceMoERebalanceDispatchTicket, 8>
            rank_hosted_device_moe_rebalance_tickets_{};
        size_t rank_hosted_device_moe_rebalance_ticket_count_ = 0;
        /** Immutable hosted cadence retained for the current request. */
        DeviceMoERebalanceHostedObservationSchedule
            rank_hosted_device_moe_rebalance_observation_schedule_{};
        /** Exact logical-round countdown derived from immutable policy/tickets. */
        uint32_t
            rank_hosted_device_moe_rounds_until_observation_ = 0;
        bool rank_hosted_device_moe_observation_schedule_initialized_ = false;
        int admitted_device_generation_max_new_tokens_ = 0;

        /// Per-child prefix hits captured during the last rank-level lookup.
        std::vector<PrefixLookupResult> last_device_prefix_hits_;
        std::vector<PrefixLookupResult> last_pp_prefix_hits_;

        /// Configuration
        Config config_;

        /// Logits buffer management and D2H gather operations (extracted helper)
        std::unique_ptr<LogitsGatherer> logits_gatherer_;
        mutable std::unique_ptr<LogitsGatherer> mtp_logits_gatherer_;
        mutable std::unique_ptr<LogitsGatherer> all_position_logits_gatherer_;
        IBackend *(*logits_backend_resolver_)(DeviceId) = nullptr;
        bool skip_logits_gather_decode_ = false;
        bool skip_logits_gather_prefill_ = false;

        /**
         * @brief Typed phase for the most recently started main forward.
         *
         * This is optional until the first forward begins. Resident and target
         * main-condition advances publish Decode only after every participant
         * completes; staging a pending token does not advance it. It is never
         * inferred by logits() from tensor shape, so a one-token prefill cannot
         * silently inherit decode's host-observation policy.
         */
        std::optional<LogitsForwardPhase> last_logits_forward_phase_;

        /**
         * Rank-local wall interval sampled only when asynchronous economy
         * calibration arms it. The scope surrounds every local device, so an
         * MPI follower observes the same semantic transaction as the root.
         */
        std::shared_ptr<MoEOverlayInferenceInterferenceProbe>
            moe_overlay_interference_probe_;
        /**
         * Rank-wide heterogeneous transaction authority, retained so probe
         * binding is order-independent during setup. It remains policy-free:
         * only each complete prefill graph group's timing interval is owned
         * here, while the economy controller consumes the evidence elsewhere.
         */
        std::shared_ptr<MoEOverlayInferenceTransactionCoordinator>
            moe_overlay_inference_transaction_coordinator_;
        /** True when chunk scopes, rather than the outer schedule, own prefill timing. */
        bool moe_overlay_coordinator_owns_prefill_probe_ = false;

        /// Aggregated executor stats (mutable for lazy computation)
        mutable std::unique_ptr<GraphExecutorStats> aggregated_stats_;

        /// Current position in KV cache
        int current_position_ = 0;
        /**
         * @brief Run @p work for every member at once and return after the last one retired.
         * @param operation Name for diagnostics.
         * @param work Called with the member index and its continuation on that member's worker.
         * @throws The first member failure; a member that never returns aborts the process.
         */
        void runSpeculativeMembers(const char *operation,
            const std::function<void(std::size_t, ISpeculativeCUDAContinuation &)> &work);

        /// Current batch size
        int current_batch_size_ = 1;

        /// Padded sequence length for current batch
        int current_padded_seq_len_ = 0;

        /// Compact all-position verifier rows requested by the current MTP path.
        /// A value of zero means gather every row from current_padded_seq_len_.
        int current_all_position_logit_rows_ = 0;

        /// Sequence lengths for current batch
        std::vector<int> current_sequence_lengths_;

        /// Flag indicating if stats need re-aggregation
        mutable bool stats_dirty_ = true;
        bool host_resident_released_ = false; ///< Whether the first-prefill host-release boundary was published

        /// Stage type → sharding mode map from the model's schema factory.
        /// Initialized at construction from SchemaFactoryRegistry::getStageShardingConfig().
        /// Replaces hardcoded getStageShardingMode() lookups for snapshot reassembly.
        StageShardingConfig stage_sharding_map_;

        /// Hidden state input for PP nesting (when this orchestrator is a PP stage)
        /// Set via setHiddenState(), cleared after forward or via clearHiddenStateInput()
        TensorBase *hidden_state_input_ = nullptr;

        /// Persistent worker pool for TP device forwarding.
        /// Eliminates per-decode thread creation/destruction overhead (~100-150µs).
        /// Lazy-initialized on first TP forward call.
        std::unique_ptr<TPWorkerPool> tp_worker_pool_;
        bool tp_first_forward_completed_ = false;

        /**
         * @brief Permit this rank to initialize or synchronize physical GPU backends.
         *
         * Production constructors leave this enabled. `createForTest()` injects
         * mock child runners that may advertise CUDA/ROCm-shaped device IDs to
         * exercise placement policy, but unit tests must never initialize those
         * physical backends. The private test constructor therefore disables
         * backend pinning and explicit rank-wide synchronization.
         */
        bool external_device_backend_access_enabled_ = true;
        /**
         * @brief Scoped switch that routes rank fan-out to grouped child APIs.
         *
         * publishAcceptedMTPSpecStateBatch() owns the common-prefix clamping and
         * parallel worker-pool dispatch code.  Reusing it avoids a second
         * publication state machine, but this flag makes the child calls use
         * publishGroupedDecodeEquivalentMTPSpecStateBatch() while the grouped
         * wrapper is active.
         */
        bool grouped_decode_equivalent_spec_publication_scope_ = false;

        /**
         * @brief Allocate rank-owned MTP scratch from the configured depth.
         *
         * The rank reducer is used by CPU LocalTP and by response diagnostics.
         * Its storage must therefore follow the same configured graph capacity
         * as the child runners instead of imposing a second compile-time depth
         * limit. This helper is called once by every constructor after
         * `config_` has been copied.
         */
        void initializeRankMTPScratch();

        /**
         * @brief Rank-local compact verifier scratch for diagnostics.
         *
         * GPU LocalTP production MTP uses child-owned mirrored verifier outcomes.
         * These buffers remain available for response materialization in rank-level
         * diagnostic reducers and CPU-local coordination paths; they must not be
         * uploaded into GPU child runners for live-state publication.
         */
        int rank_max_draft_depth_ = 1;
        int rank_max_verifier_rows_ = 2;
        int rank_compact_output_token_stride_ = 2;
        std::vector<int32_t> rank_compact_output_tokens_;
        std::array<int, sampling_math::kSpeculativeBatchMetaCount>
            rank_compact_output_meta_{};
        enum class RankCompactOutcomeKind : uint8_t
        {
            None,
            Greedy,
            Stochastic,
            MirroredGreedy,
            MirroredStochastic
        };
        RankCompactOutcomeKind rank_compact_outcome_kind_ =
            RankCompactOutcomeKind::None;
        std::vector<int32_t> rank_compact_last_draft_tokens_;
        std::vector<int32_t> rank_compact_last_stop_tokens_;
        std::vector<const void *> rank_mtp_verifier_child_token_inputs_;
        int rank_mtp_verifier_child_token_count_ = 0;

        /**
         * @brief LocalTP stochastic distribution slot capacity.
         *
         * The grouped MTP verifier needs one slot per speculative comparison
         * row plus one bonus/first-token slot for each configured request. The
         * capacity is computed from `MTPRuntimeConfig`; it is deliberately not
         * a semantic maximum for speculative depth.
         */
        int rank_stochastic_slot_capacity_ = 2;

        /**
         * @brief Rank-owned compact stochastic target tables for LocalTP.
         *
         * Multi-child LocalTP cannot ask one child to build a full-vocab
         * stochastic distribution because every child owns only one LM-head
         * shard.  RankOrchestrator therefore gathers only each shard's top-k
         * candidates, merges those small candidate lists, and stores the final
         * compact tables here for the later verifier reducer. These vectors are
         * small: at most `(configured verifier rows * request capacity) * 256`
         * entries.
         */
        std::vector<int> rank_stochastic_target_token_ids_;
        std::vector<float> rank_stochastic_target_probs_;
        std::vector<int> rank_stochastic_target_top_k_;
        std::vector<int32_t> rank_stochastic_target_sample_tokens_;
        std::vector<int32_t> rank_stochastic_draft_sample_tokens_;
        /**
         * @brief Slots whose target distribution lives on mirrored child zero.
         *
         * A mirrored full-vocabulary main head needs no rank-owned candidate
         * merge. Child zero builds the compact distribution, and the subsequent
         * sample operation broadcasts only the selected target slot through the
         * LocalTP collective. This bitset joins those two API calls without
         * introducing a host logits or token shadow.
         */
        std::vector<bool> rank_mirrored_target_distribution_ready_;
        std::vector<int32_t> rank_stochastic_staged_draft_tokens_;

        /**
         * @brief Build one rank-owned stochastic distribution from TP shards.
         *
         * @param source Which logits surface to read from each child runner.
         * @param row Logical row within that surface.
         * @param buffer Target or draft compact table namespace.
         * @param slot Compact distribution slot to write.
         * @param params Sampling parameters; `top_k` must be in [1, 256].
         * @param vocab_size Full vocabulary size across all shards.
         * @return true when the rank compact table was populated.
         */
        bool buildRankStochasticDistributionFromLocalTP(
            DeviceLogitsSource source,
            int row,
            DeviceDistributionBuffer buffer,
            int slot,
            const SamplingParams &params,
            int vocab_size);

        /**
         * @brief Build several contiguous target rows from TP shard logits.
         *
         * This is the LocalTP counterpart to backend batched target-table
         * construction.  It consumes one local-logits view per child and reuses
         * it for every requested row so graph-produced all-position logits are
         * ordered behind the same producer streams.
         */
        bool buildRankStochasticTargetDistributionsFromLocalTPRows(
            DeviceLogitsSource source,
            int first_row,
            int first_slot,
            int row_count,
            const SamplingParams &params,
            int vocab_size);

        /**
         * @brief Sample a rank-owned compact distribution with a caller draw.
         *
         * The sampled token is recorded in the rank target/draft sample slot so
         * later device-token verifier input composition can resolve deferred
         * sentinels without reading full logits or replaying verifier rows.
         */
        bool sampleRankStochasticDistribution(
            DeviceDistributionBuffer buffer,
            int slot,
            float threshold,
            int32_t *out_token);

        /**
         * @brief Resolve a LocalTP greedy MTP-head sample into a child draft slot.
         *
         * The MTP sidecar LM head is vocab-sharded under LocalTP, so no child can
         * independently choose the full-vocab greedy draft token.  The rank
         * consumes each child's compact local-logits metadata, performs the same
         * cross-shard argmax used by immediate greedy sampling, and then stages
         * the single winning global token into every child draft slot.  This is
         * the grouped verifier production path: it avoids a full-logit host
         * gather, avoids row replay, and preserves the device-slot contract used
         * by greedy and stochastic verifier input materialization.
         */
        bool sampleRankGreedyMTPLogitsToLocalTPDraftSlot(
            int draft_sample_slot,
            int32_t *out_token);

        /**
         * @brief Resolve a LocalTP greedy main-logits sample into a child target slot.
         *
         * Greedy MTP first-token deferral uses the same child-owned target-token
         * arena as stochastic verification.  In LocalTP no child owns full logits,
         * so the rank performs the economical cross-shard argmax from each
         * child's local logits metadata, records the compact winning token, and
         * fans that one token into every child device target slot.  This keeps the
         * verifier path grouped and device-slot based without falling back to a
         * full-logit host gather.
         */
        bool sampleRankGreedyMainLogitsToLocalTPTargetSlot(
            int target_sample_slot,
            int32_t *out_token);

        /**
         * @brief Close non-primary replicated main-logits producer handoffs.
         *
         * Replicated dense decode and mirrored MTP-head execution intentionally
         * sample only participant zero. Participants one through N still produced
         * the same full-vocabulary row and therefore own one-shot graph-stream
         * publications. This helper retires those unused publications after the
         * primary decision without launching duplicate samplers or synchronizing
         * any stream.
         *
         * @param boundary Stable diagnostic label for the rank-level consumer.
         * @return true when every non-primary publication is closed.
         */
        bool consumeUnusedReplicatedMainLogitsPublications(
            const char *boundary);

        /**
         * @brief Install one rank-resolved target token into every child slot.
         *
         * The LocalTP rank reducer owns the compact full-vocab sample decision,
         * but each child graph owns the device buffer consumed by sidecar and
         * verifier token-row materialization.  This helper fans the small token
         * upload through the child runner API so production verifier setup can
         * use child device-slot plans instead of row-wide host staging.
         */
        bool stageRankStochasticTargetTokenForLocalTP(int slot, int32_t token);

        /**
         * @brief Install rank-resolved draft tokens into every child slot.
         *
         * Draft proposals are sampled once at rank scope from TP-sharded MTP
         * logits.  Every participant then receives the same compact token in
         * its runner-owned draft slot, preserving the participant-symmetric
         * sidecar sequence while avoiding full-logit gather or verifier row
         * replay.
         */
        bool stageRankStochasticDraftTokensForLocalTP(
            const int32_t *tokens,
            int token_count,
            int first_slot);

        /**
         * @brief Broadcast one primary main-target slot to every child.
         *
         * This remains only for a main LM head that is not independently mirrored
         * on every participant. MTP draft heads use participant-local sampling
         * and never enter this collective. The rank broadcasts child zero's one
         * `INT32` target slot through NCCL/RCCL, then records the collective
         * stream as the exact producer on every child.
         *
         * @param slot Slot index within that namespace.
         */
        bool broadcastPrimaryLocalTPMainTargetSlotToChildren(int slot);

        /**
         * @brief Dispatch one grouped resident MTP operation to every LocalTP child.
         *
         * This is the common ownership and publication boundary for first-depth
         * and chained request batching. It validates that @p logical_state names
         * the current rank aggregate and that every retained child mailbox has
         * the exact same request shape and device owner. The supplied operation
         * is invoked once per participant, never once per request row. Once
         * every child succeeds, its exact local producer event remains the
         * publication edge for each strided proposal slot.
         *
         * @param logical_state Current rank aggregate mailbox identity.
         * @param request_batch Exact grouped request count.
         * @param first_draft_slot Destination slot for request zero.
         * @param draft_slot_stride Element stride between request outputs.
         * @param operation_name Stable diagnostic name for failures/timeouts.
         * @param source_name Perfstats label describing the device input source.
         * @param child_operation One true grouped child operation.
         * @return true when every child publishes its local grouped outputs.
         */
        bool dispatchMirroredLocalTPResidentMTPRequestBatch(
            const DeviceResidentLogicalSequenceStateHandle &logical_state,
            int request_batch,
            int first_draft_slot,
            int draft_slot_stride,
            const char *operation_name,
            const char *source_name,
            const std::function<bool(
                IInferenceRunner &,
                const DeviceResidentLogicalSequenceStateHandle &)> &child_operation);

        /** @brief Distinguish a pending input from an operation that replaces main logits. */
        enum class LocalTPConditionEffect
        {
            PublishInput,
            ForwardMainRow,
        };

        /**
         * @brief Dispatch one scalar main-condition transition to every TP child.
         *
         * The callback receives the participant-local runner and index so callers
         * can select that child's target slot or resident mailbox. The helper owns
         * worker-pool entry, profiler context propagation, timeout handling, and
         * exception propagation; it never serializes participants or request state.
         * A main-row advance invalidates old host output before any participant
         * mutates it, then gathers one row only when host decode observation was
         * explicitly enabled. Input-only publication preserves the preceding row.
         * @param operation_name Diagnostic identity, never a policy selector.
         * @param effect Typed distinction between input publication and model execution.
         * @param child_operation Concurrent participant operation with its local index.
         * @return True after every participant and any requested result publication complete.
         */
        bool dispatchLocalTPMTPMainCondition(
            const char *operation_name,
            LocalTPConditionEffect effect,
            const std::function<bool(IInferenceRunner &, size_t)> &child_operation);

        /**
         * @brief Ask every child to materialize a verifier row from device slots.
         *
         * Entry zero may be a host scalar or a child target sample slot; draft
         * entries always come from staged child draft sample slots.  The return
         * value is the same rank-owned child-pointer bundle consumed by
         * forwardGroupedMTPVerifierWithDeviceTokenIds().
         */
        const void *prepareRankVerifierTokenSlotsForLocalTP(
            bool first_token_from_device,
            int32_t first_token,
            int first_target_sample_slot,
            int first_draft_slot,
            int draft_token_count,
            int total_verifier_input_tokens);

        /**
         * @brief Compose and stage the verifier token row for every TP child.
         *
         * LocalTP stochastic sampling resolves full-vocab tokens at the rank
         * level.  Child graphs still need a device-resident token row for the
         * verifier forward, so RankOrchestrator builds the tiny logical row and
         * asks each child to stage it with its existing host-row staging API.
         */
        const void *stageRankVerifierTokenRowForLocalTP(
            const int32_t *tokens,
            int total_verifier_input_tokens,
            int draft_token_count);

        /**
         * @brief Resolve deferred LocalTP greedy outcome tokens from rank slots.
         *
         * Device-resident greedy MTP can intentionally pass compact shadow
         * sentinels through OrchestrationRunner while the actual first token and
         * draft tokens live in rank-owned target/draft sample slots.  The
         * rank-level outcome reducer must summarize the real tokens that the
         * verifier graph consumed, not the negative shadows.  This helper maps a
         * negative first entry to target slot zero and negative draft entries to
         * the corresponding draft slots, returning a compact host row suitable
         * for SamplingMath metadata generation and publication bookkeeping.
         */
        bool resolveRankGreedyOutcomeTokensForLocalTP(
            const int32_t *draft_tokens,
            int draft_token_count,
            std::vector<int32_t> *out_tokens) const;

        /**
         * @brief Run greedy verifier reduction on mirrored LocalTP children.
         *
         * Every child owns a replicated MTP verifier head and therefore has the
         * local state needed to publish accepted rows. Every child runs the same
         * deterministic terminal reducer against mirrored inputs and publishes a
         * complete local mailbox. Child zero is retained only as the host-response
         * owner; live-state publication consumes each child-local mailbox.
         */
        bool verifyGreedyMirroredLocalTPBatchOutcomeOnDeviceResident(
            const int32_t *draft_tokens,
            int draft_token_count,
            const int32_t *stop_tokens,
            int stop_token_count,
            DeviceSpeculativeOutcomeHandle *out_handle);

        /**
         * @brief Run stochastic verifier reduction on mirrored children.
         *
         * Stochastic MTP must be batch-invariant across the LocalTP group. Every
         * participant consumes mirrored logits, sample slots, and RNG controls,
         * then publishes a complete local mailbox. Publication consumes those
         * child-local outcomes directly; no tiny rank control collective is
         * permitted.
         */
        bool verifyStochasticMirroredLocalTPRequestBatchOutcomesOnDeviceResident(
            const DeviceStochasticBatchOutcomeRequest *requests,
            int request_count,
            DeviceSpeculativeOutcomeHandle *out_handle);

        /**
         * @brief Validate complete participant-local mirrored outcomes.
         *
         * This checks shape, device ownership, readiness, and the declarative
         * participant-local completion bit for every child. It never inspects or
         * transports mailbox bytes. Byte identity is proved by grouped verifier
         * integration sweeps; production has no corrective fallback collective.
         *
         * @param child_outcomes Per-child resident compact outcome handles.
         * @param context_name Short diagnostic name attached to perfstats/errors.
         * @return true when every child owns a complete local compact outcome.
         */
        bool validateMirroredLocalTPChildOutcomesComplete(
            const std::vector<DeviceSpeculativeOutcomeHandle> &child_outcomes,
            const char *context_name);

        /** @brief The owning pipeline retires borrowed complete one-shot domain forwards. */
        friend class PipelineDeviceGeneration;
        /** @brief Device-free fixture drives this same private completion and its real logits gatherer. */
        friend struct test::RankPipelineHostPublicationTestAccess;
        /**
         * @brief Publish optional current host logits and retire one completed local domain row.
         * @details Called only by the enclosing pipeline after independent device
         * terminal validation, exact-stream output publication and mailbox retirement.
         * An enabled tail observation consumes those existing child publications;
         * hidden or device-only domains perform no host gather. Public geometry
         * advances only after the optional observation succeeds; device KV remains
         * the execution authority.
         * @throws std::logic_error For an invalid domain or missing retained observation owner.
         * @throws std::runtime_error When the original current-row gather fails.
         */
        void retirePipelineForwardOnlyDomain();

        /**
         * @brief Invalidate the rank token that aggregates child logical mailboxes.
         *
         * The aggregate contains no tensor payload; it is an ownership proof for
         * one current mailbox on every LocalTP participant. Any child lifecycle
         * boundary therefore invalidates the aggregate as a whole. Advancing the
         * rank epoch also makes already-issued aggregate handles fail closed.
         *
         * @param lifecycle Name of the rank lifecycle boundary.
         * @param reason Specific invalidation reason for diagnostics.
         * @param participant Child index that exposed stale state, or -1 when
         *        the whole rank crossed an explicit boundary.
         */
        void invalidateRankResidentLogicalStateAggregate(
            const char *lifecycle,
            const char *reason,
            int participant = -1) const;

        /**
         * @brief Adopt one current device logical-state mailbox from every child.
         *
         * Mirrored LocalTP execution keeps the real position, sequence-length,
         * condition-token, and publication rows in child-owned device memory. The
         * rank handle is therefore only a typed ownership token: it proves that a
         * complete, shape-compatible set of child mailboxes exists and lets later
         * rank methods select the corresponding child handle without copying any
         * payload through host memory.
         *
         * This helper is the single lifecycle boundary used after both initial
         * request-batched prefill sampling and accepted-state publication. It
         * replaces the aggregate atomically on success and invalidates any older
         * rank handle on failure, so callers cannot accidentally continue through
         * stale child state.
         *
         * @param expected_request_count Exact logical request count every child
         *        mailbox must cover.
         * @param lifecycle Name of the producer boundary for diagnostics and
         *        perfstats tags.
         * @param error Optional detailed failure destination.
         * @return true when all child handles are valid, device-owned by their
         *         matching runners, and cover the same expected request batch.
         */
        bool adoptMirroredLocalTPResidentLogicalStateMailboxes(
            int expected_request_count,
            const char *lifecycle,
            std::string *error = nullptr);

        /**
         * @brief Validate the one current mirrored compact verifier outcome.
         *
         * Every post-verifier consumer must use this method instead of rebuilding
         * a partial pointer/flag check.  The validator proves that @p outcome is
         * the exact primary child handle retained by the latest mirrored LocalTP
         * reduction and that the complete participant handle set is still live.
         * This gives shifted-KV commit, state publication, response materialization,
         * and future consumers one ownership definition and one diagnostic format.
         *
         * @param outcome Candidate primary-child compact outcome handle.
         * @param operation Stable consumer name included in diagnostics.
         * @param error Optional destination for a complete failed-invariant report.
         * @return true only for the current, complete mirrored verifier outcome.
         */
        bool validateCurrentMirroredLocalTPOutcome(
            const DeviceSpeculativeOutcomeHandle &outcome,
            const char *operation,
            std::string *error = nullptr) const;

        /**
         * @brief Publish child-resident outcomes from mirrored LocalTP verification.
         *
         * The request outcome must be the primary child handle returned by the
         * most recent mirrored greedy or stochastic verifier reduction. Rank
         * orchestration retains the complete handle set and passes each participant
         * its own locally produced handle. No outcome transport or corrective
         * collective exists in this publication path.
         */
        bool publishMirroredLocalTPDeviceResidentMTPSpecStateBatch(
            const DeviceSpeculativePublicationRequest &request,
            std::string *error);

        /**
         * @brief Return a previously sampled rank draft token slot.
         */
        int32_t rankStochasticDraftSampleToken(int slot) const;

        /**
         * @brief Return a previously sampled rank target token slot.
         */
        int32_t rankStochasticTargetSampleToken(int slot) const;
        mutable std::vector<DeviceResidentLogicalSequenceStateHandle>
            rank_resident_child_logical_state_handles_;
        mutable std::array<int32_t, 1> rank_resident_logical_state_marker_{};
        mutable int rank_resident_logical_state_stream_token_ = 0;
        mutable int rank_resident_logical_state_ready_event_token_ = 0;
        mutable uint64_t rank_resident_logical_state_epoch_ = 1;
        std::vector<DeviceSpeculativeOutcomeHandle>
            rank_mirrored_child_outcomes_;
        DeviceSpeculativeOutcomeHandle rank_mirrored_primary_outcome_;
        bool rank_mirrored_child_outcomes_valid_ = false;
        int rank_compact_outcome_stream_token_ = 0;
        int rank_compact_outcome_ready_event_token_ = 0;
        bool rank_compact_outcome_valid_ = false;

        /// Guard against registering duplicate sibling histogram callbacks.
        bool local_tp_moe_histogram_syncs_wired_ = false;

        // =====================================================================
        // TP Decode Profiling
        //
        // Lightweight wall-clock accumulation of the orchestrator-level decode
        // lifecycle. Measured at the forwardTP() level — above all per-device
        // GPU work — revealing dispatch/collect/gather overhead invisible to
        // per-device StageTimeline. Explicit executor diagnostics remain gated
        // on LLAMINAR_EXECUTOR_PROFILING=1.
        // Printed by flushStageTimeline() at benchmark end.
        // =====================================================================
        struct TPDecodeStats
        {
            double total_wall_ms = 0;     ///< Total forwardTP wall time (decode only)
            double total_dispatch_ms = 0; ///< Time to dispatch workers (condition_variable notify)
            double total_wait_ms = 0;     ///< Time blocked on collectAll (waiting for slowest device)
            double total_gather_ms = 0;   ///< Time in gatherLogits
            size_t iterations = 0;        ///< Number of decode steps

            void record(double wall_ms, double dispatch_ms, double wait_ms, double gather_ms)
            {
                total_wall_ms += wall_ms;
                total_dispatch_ms += dispatch_ms;
                total_wait_ms += wait_ms;
                total_gather_ms += gather_ms;
                iterations++;
            }

            void reset()
            {
                total_wall_ms = 0;
                total_dispatch_ms = 0;
                total_wait_ms = 0;
                total_gather_ms = 0;
                iterations = 0;
            }
        };

        TPDecodeStats tp_decode_stats_;
    };

} // namespace llaminar2

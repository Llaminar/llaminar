/**
 * @file InferenceRunnerFactory.h
 * @brief Factory for creating IInferenceRunner implementations
 * @author David Sanftenberg
 * @date December 2025
 *
 * @deprecated This factory is now an INTERNAL implementation detail.
 *             Use IOrchestrationRunnerFactory for new code.
 *
 * This file provides factory functions for creating inference runners.
 * The factory handles:
 * - Building GraphConfig from GGUF model metadata
 * - Configuring tensor parallelism (GLOBAL via MPI or LOCAL via ILocalTPContext)
 * - Loading and wiring up model weights
 * - Initializing DeviceGraphOrchestrator with proper state
 *
 * MIGRATION GUIDE:
 * ================
 * Old API (deprecated):
 *   #include "execution/factory/InferenceRunnerFactory.h"
 *   auto runner = createInferenceRunner(model_ctx, mpi_ctx, device, config);
 *   runner->forward(tokens.data(), seq_len);
 *
 * New API (recommended):
 *   #include "execution/runner/IOrchestrationRunnerFactory.h"
 *   auto factory = createOrchestrationRunnerFactory();
 *   auto runner = factory->createSimple(model_path, "cuda:0");
 *   runner->prefill(tokens);
 *   auto result = runner->decodeStep();
 *
 * For tests, use TestOrchestrationHelper:
 *   #include "utils/TestOrchestrationHelper.h"
 *   auto runner = TestOrchestrationHelper::createSimple(model_path, DeviceId::cuda(0));
 *
 * Two TP modes are supported:
 *
 * 1. GLOBAL TP (MPI-based): Multiple MPI ranks, each with one device
 *    - Configured via mpi_ctx with world_size > 1
 *    - Collectives via MPI with host staging
 *    - Use: mpirun -np 2 llaminar2 --tp 2 --tp-scope global
 *
 * 2. LOCAL TP (single-rank): One MPI rank with multiple devices
 *    - Configured via ILocalTPContext in InferenceRunnerConfig
 *    - Collectives via NCCL/RCCL/HOST
 *    - Use: llaminar2 serve -m model.gguf --tp-scope rank_local --tp-devices cuda:0,cuda:1
 *
 * @code
 * // GLOBAL TP: via MPI world_size
 * auto runner = createInferenceRunner(model_ctx, mpi_ctx, device, config);
 *
 * // LOCAL TP: via ILocalTPContext
 * auto tp_ctx = createLocalTPContext({DeviceId::cuda(0), DeviceId::cuda(1)}, ...);
 * InferenceRunnerConfig config;
 * config.tp_ctx = tp_ctx.get();
 * auto runner = createInferenceRunner(model_ctx, nullptr, DeviceId::cuda(0), config);
 * @endcode
 * CPU serial storage declarations survive admission and runtime projection.
 */

#pragma once
#include "TestableInferenceRunnerOverrides.h"

#include "../local_execution/orchestrators/IInferenceRunner.h"
#include "../../loaders/ModelContext.h"
#include "../../loaders/PreparedWeightAdmission.h"
#include "../../interfaces/IModelContext.h"
#include "../config/RuntimeConfig.h"
#include "../moe/MoEOverlayCpuPreparationGate.h"
#include "../moe/MoERoutedExpertStartupSeedingConfig.h"
#include "../local_execution/orchestrators/RankOrchestrator.h"
#include "../../backends/DeviceId.h"
#include "../../utils/MPIContext.h"
#include "../mpi_orchestration/PlacementPlan.h"
#include "../mpi_orchestration/RankExecutionPlan.h"
#include "FactoryPPStageConfig.h"
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace llaminar2
{
    class IGlobalTPContext;
    namespace deepseek4 { class DSparkCPUColdExecutionRequirements; }

    class RetainedHostServiceDeclarations;

    // Forward declarations to avoid pulling in full headers
    class DeviceGraphOrchestrator;
    class ITPContext;
    class ILocalTPContext;
    class IRankOrchestrator;
    class DecodeExpertHistogram;
    class MoEOverlayResidencyAuthority;
    class MoEOverlayParticipantResidencyRegistry;
    class PreparedWeightStore;
    class MoEExpertOverlayRuntimePlan;
    class MoEOverlayNodeLocalRouteExchange;
    class MoEOverlayRankBatchTransportRegistry;
    class MoEOverlayNodeLocalDeviceControllerFabric;
    class ReusableExecutionWorkspaceRegistry;
    struct GraphConfig;
    struct MoEExpertOverlayExecutionPlan;
    struct MoERoutedExpertPlacementPlan;
    struct MoERoutedExpertModelMetadata;

    using DomainTPContextMap = std::map<std::string, std::shared_ptr<ITPContext>>;

    // Note: FactoryPPStageConfig is now defined in FactoryPPStageConfig.h
    // to avoid circular dependencies with RankOrchestrator.h

    /**
     * @brief Configuration for inference runner creation
     */
    struct InferenceRunnerConfig
    {
        int max_seq_len = 4096;
        int activation_seq_len = 0;
        /** Serving-only CPU state, replacing rather than duplicating the ring cache. */
        std::shared_ptr<const struct PagedKVInstancePlan> packed_cpu_serving_kv;
        /** Serving session on one GPU, with pages instead of a ring cache. */
        std::shared_ptr<const struct GPUServingGeometry> gpu_serving;
        /** Original admitted paired CPU plan for the concrete single-participant factory. */
        std::shared_ptr<const deepseek4::DSparkCPUColdExecutionRequirements> dspark_cpu;
        /** Original admitted paired CUDA plan for the concrete single-participant factory. */
        std::shared_ptr<const deepseek4::DeepSeekV4DSparkCUDAColdRequirements> dspark_cuda;
        /// Exact frozen CPU endpoint/worker root declarations retained with admission.
        std::vector<std::shared_ptr<const CPUSerialExpertStorageAdmission>> cpu_serial_expert_storage;
        /// Immutable admitted participant programs, copied into both factory paths.
        std::shared_ptr<const std::vector<qwen4exp::QwenSparseAttentionParticipantProgram>>
            attention_participants;
        /** Authored ordinary output demand, frozen before factory materialization. */
        OrdinaryTerminalProjectionCapacity ordinary_terminal_projection;
        int batch_size = 1;

        // Explicit graph path selection (only graph path is supported)
        bool force_graph = false;

        // Activation precision
        ActivationPrecision activation_precision = ActivationPrecision::FP32;
        deepseek4::CountedRoutedArithmetic deepseek_v4_routed_prefill_arithmetic = deepseek4::kDefaultCountedRoutedArithmetic;

        // Fused attention backend selection
        // - JIT: AVX-512 VNNI optimized (default)
        // - REFERENCE: Pure C++ implementation for testing
        // - TILED: Cache-blocked implementation
        // - Q16_INTEGER: Pure Q16 integer-domain kernel (experimental)
        FusedAttentionBackend fused_attention_backend = FusedAttentionBackend::JIT;

        // Fixed scales for Q16_1 KV cache quantization (K and V separate)
        // K has large post-RoPE outliers; V values are much smaller.
        float kv_cache_scale_k = 256.0f; ///< K scale (FP32 range ±scale_k)
        float kv_cache_scale_v = 32.0f;  ///< V scale (FP32 range ±scale_v)

        // Explicit KV cache precision control.
        // AUTO preserves legacy behavior (derived from activation precision mode).
        KVCachePrecision kv_cache_precision = KVCachePrecision::AUTO;

        /// Optional explicit transport precision for TP allreduces.
        std::string tp_allreduce_precision_override;

        /// Prefix-state cache feature gates and storage limits.
        PrefixCacheRuntimeConfig prefix_cache;
        ImmutableRowTablePolicy ngram_table_policy; ///< One rank-owned native PLE table policy.
        ImmutableLookupSchedule ngram_lookup_schedule=ImmutableLookupSchedule::ConsumerScheduled; ///< Same pre-admission phase policy.
        std::shared_ptr<const ResolvedImmutableRowTablePlacement> ngram_table_placement;
        /** Rank-local immutable pre-quota declarations only; never a live owner or wire pointer. */
        std::shared_ptr<const RetainedHostServiceDeclarations> retained_host_services;
        std::shared_ptr<const class Qwen4ExpReplicatedPLECohort> ngram_replicated_ple_cohort; ///< Borrowed actual Rank source/cohort declaration. ///< Exact PMA-selected rank placement.
        LMHeadShadowScreenPolicy lm_head_shadow_screen_policy = LMHeadShadowScreenPolicy::Standard1Pass;
        /// Explicit Issue #76 SSD-backed routed-expert storage tier policy (default resident).
        MoERoutedExpertStoragePolicy moe_expert_storage_policy;
        /// Planner-admitted CPU SSD routed-expert cache geometries (exact per-owner PMA budgets & NUMA placement).
        std::vector<AdmittedCpuRoutedExpertStorageGeometry> cpu_expert_storage_geometries;
        /// Optional pre-created PMA-admitted CPU SSD-backed routed-expert cache shared across graphs.
        std::shared_ptr<class CpuRoutedExpertStorageCache> cpu_expert_storage_cache;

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

        /// Optional Track 72B multi-domain startup seeding policy.
        std::optional<MoERoutedExpertStartupSeedingConfig> moe_startup_seeding;

        // Orchestration: computed PlacementPlan for layer device assignment
        // When set, the inference runner will use this plan to determine which
        // device executes each layer. If not set, defaults to single-device execution.
        std::optional<PlacementPlan> placement_plan;

        // =====================================================================
        // Tensor Parallelism (Polymorphic — LOCAL or GLOBAL)
        // =====================================================================
        // When tp_ctx is set, the factory configures TP mode:
        //   - LOCAL TP (isLocal()=true): Weight sharding via device list + weights
        //   - GLOBAL TP (isLocal()=false): Weight sharding via MPI rank assignment
        //   - Collectives via ITPContext polymorphism (TPAllreduceStage)
        //
        // In a nested PP+TP topology, each PP stage runner gets its own tp_ctx.
        //
        // Lifetime: Caller owns the ITPContext and must keep it alive
        // for the duration of the IInferenceRunner's lifetime.
        // =====================================================================
        ITPContext *tp_ctx = nullptr;

        /// Device index within the TP context (0 to degree-1).
        /// Determines which portion of sharded weights this runner loads.
        /// For LOCAL TP: index into ILocalTPContext::devices().
        /// For GLOBAL TP: rank within the global TP domain.
        int tp_device_index = 0;

        /// Optional exact pre-validated TP assignment (e.g. DeepSeek-V4 whole-group Global TP).
        std::shared_ptr<const TensorParallelConfig> retained_tp_assignment;

        /// PP stage config for nested TP-in-PP runners.
        /// When set, the factory uses partial weight loading (only embedding/lm_head
        /// as indicated by the PP stage config) and sets pp_layer_offset on the graph.
        std::optional<FactoryPPStageConfig> pp_stage_config;

        /// Optional MPI hostfile path for hostfile-aware node detection.
        /// Launch provenance; physical node IDs come from MPI shared-memory membership.
        /// instead of relying purely on first-appearance ordering from MPI_Allgather.
        std::string hostfile;

        /// Optional stage-local prepared store. When supplied, concrete factory
        /// paths install this store before materializing/preparing weights.
        std::shared_ptr<PreparedWeightStore> prepared_weight_store;

        /**
         * @brief Whether graph setup creates or adopts its complete weight set.
         *
         * Certified reuse is installed only by the production model-context
         * lifecycle after exact plan validation. Factories then exclude
         * loader-backed routed-expert sources and require the sealed prepared
         * registry instead; a missing entry is fatal and never triggers a
         * source-loading fallback.
         */
        PreparedWeightAdmission prepared_weight_admission =
            PreparedWeightAdmission::AllocateCompleteSet;

        /**
         * Model-lifetime backing blocks shared only across exclusive prepared-
         * context runner generations. Graph topology remains runner-owned.
         */
        std::shared_ptr<ReusableExecutionWorkspaceRegistry>
            reusable_execution_workspaces;

        /// Optional same-layer MoE expert overlay plan propagated into GraphConfig.
        std::shared_ptr<MoERoutedExpertPlacementPlan> moe_routed_expert_plan;

        /**
         * @brief Shared live residency authority for every participant graph.
         *
         * The production orchestration runner creates this once after model-aware
         * placement is frozen. Child device and pipeline runners must retain this
         * exact instance; constructing an authority per graph would permit two
         * different owner epochs to coexist inside one sparse collective.
         */
        std::shared_ptr<MoEOverlayResidencyAuthority>
            moe_expert_overlay_residency_authority;

        /**
         * @brief Process-local epoch-indexed prepared banks for overlay endpoints.
         *
         * This is created beside the global residency authority and retained by
         * every cached graph.  Dispatch selects a global owner-map epoch while
         * local expert stages resolve the matching immutable prepared bank here.
         */
        std::shared_ptr<MoEOverlayParticipantResidencyRegistry>
            moe_expert_overlay_participant_residency;
        /** Original CPU expert-domain context; participant-local graph edges borrow, never recreate it. */
        std::shared_ptr<IGlobalTPContext> moe_expert_overlay_cpu_joint_context;

        /**
         * @brief Shared histogram lifetime consumed by the residency authority.
         *
         * GraphConfig carries a non-owning pointer for allocation-free route
         * recording, while this shared owner keeps the two-bank histogram alive
         * through every cached graph and background migration wave.
         */
        std::shared_ptr<DecodeExpertHistogram>
            moe_expert_overlay_decode_histogram;

        /**
         * @brief Construction-only join for a colocated CPU expert bank.
         *
         * The continuation-root child publishes after its exact frozen CPU
         * slices are prepared. Other GPU children may prepare their own
         * weights concurrently, but must join this publication before graph
         * stages read the shared CPU registry. No request path uses the gate.
         */
        std::optional<MoEOverlayCpuPreparationParticipation>
            moe_overlay_cpu_preparation;

        /// Optional MPI context used by MoE overlay domain-worker commands.
        std::shared_ptr<IMPIContext> moe_expert_overlay_mpi_ctx;

        /** Pre-rendezvoused node-local activation channels for graph capture. */
        std::shared_ptr<MoEOverlayRankBatchTransportRegistry>
            moe_rank_batch_transport_registry;

        /**
         * @brief Mapped device-controller pages shared by all local GPU graphs.
         *
         * This binding is present only for a node-local all-GPU topology that
         * needs inter-group control. Homogeneous one-group LocalTP continues
         * to use its native device collective and leaves this null.
         */
        std::shared_ptr<MoEOverlayNodeLocalDeviceControllerFabric>
            moe_device_controller_fabric;

        /** Shared sparse continuation-route fabric for sibling device graphs. */
        std::shared_ptr<MoEOverlayNodeLocalRouteExchange>
            moe_node_local_route_exchange;

        /** Phase-aware continuation-local route policy chosen by the parent. */
        MoEOverlayNodeLocalRouteTransportPolicy
            moe_node_local_route_transport_policy{};

        /// Optional graph-level cancellation hook. Queried before each stage,
        /// usually backed by a TP collective abort flag.
        std::function<bool()> cancellation_requested;

        /// Optional stage failure hook. Invoked as soon as a graph stage fails,
        /// before the device runner unwinds back to RankOrchestrator.
        std::function<void(const std::string &, const std::string &)> stage_failure_callback;

        /**
         * @brief Canonical factory: build InferenceRunnerConfig from a RankExecutionPlan
         *
         * Copies runtime fields (max_seq_len, activation_precision, etc.) from
         * plan.runtime which was pre-parsed in ExecutionPlanBuilder.
         *
         * @param plan The rank execution plan
         * @return Populated config
         */
        static InferenceRunnerConfig fromPlan(const RankExecutionPlan &plan)
        {
            return fromRuntime(plan.runtime);
        }

        /**
         * @brief Project the canonical runtime policy into one device runner.
         * @param runtime Already normalized policy, including graph admission.
         * @return Policy without topology or resource ownership; those are bound
         *         by the stage/participant construction authority afterwards.
         */
        static InferenceRunnerConfig fromRuntime(const RuntimeConfig &runtime)
        {
            InferenceRunnerConfig config;
            config.max_seq_len = runtime.max_seq_len;
            config.activation_seq_len = runtime.resident_graph_rows;
            config.attention_participants = runtime.attention_participants;
            config.cpu_serial_expert_storage = runtime.cpu_serial_expert_storage;
            config.ordinary_terminal_projection = runtime.ordinary_terminal_projection;
            config.batch_size = runtime.batch_size;
            config.activation_precision = runtime.activation_precision;
            config.deepseek_v4_routed_prefill_arithmetic = runtime.deepseek_v4_routed_prefill_arithmetic;
            config.kv_cache_precision = runtime.kv_cache_precision;
            config.tp_allreduce_precision_override =
                runtime.tp_allreduce_precision_override;
            config.fused_attention_backend = runtime.fused_attention_backend;
            config.kv_cache_scale_k = runtime.kv_cache_scale_k;
            config.kv_cache_scale_v = runtime.kv_cache_scale_v;
            config.routed_expert_compute_policy = runtime.routed_expert_compute_policy;
            config.routed_expert_owner_order =
                runtime.routed_expert_owner_order;
            config.moe_hot_expert_cache = runtime.moe_hot_expert_cache;
            config.moe_routed_prefill = runtime.moe_routed_prefill;
            config.moe_rebalance = runtime.moe_rebalance;
            config.prefix_cache = runtime.prefix_cache;
            config.ngram_table_policy = runtime.ngram_table_policy;
            config.ngram_lookup_schedule = runtime.ngram_lookup_schedule;
            config.ngram_table_placement = runtime.ngram_table_placement;
            config.retained_host_services = runtime.retained_host_services;
            config.lm_head_shadow_screen_policy = runtime.lm_head_shadow_screen_policy;
            config.moe_expert_storage_policy = runtime.moe_expert_storage_policy;
            config.cpu_expert_storage_geometries = runtime.cpu_expert_storage_geometries;
            config.retained_tp_assignment = runtime.retained_local_tp_assignment;
            config.mtp = runtime.mtp;
            return config;
        }
    };

    /**
     * @brief Factory function to create DeviceGraphOrchestrator inference runner
     *
     * @param model_ctx Model context with weights
     * @param mpi_ctx MPI context (nullptr for single-rank)
     * @param device Target device
     * @param config Runner configuration
     * @return Unique pointer to IInferenceRunner, or nullptr on failure
     */
    std::unique_ptr<IInferenceRunner> createInferenceRunner(
        std::shared_ptr<ModelContext> model_ctx,
        std::shared_ptr<IMPIContext> mpi_ctx,
        DeviceId device,
        const InferenceRunnerConfig &config = {});

    /**
     * @brief Factory function to create DeviceGraphOrchestrator with injected dependencies
     *
     * This factory function enables unit testing by accepting interface types
     * instead of concrete implementations. Use MockModelContext, MockMPITopology,
     * etc. for isolated testing without GGUF files or MPI runtime.
     *
     * @param model_ctx Model context interface (can be MockModelContext)
     * @param device Target device
     * @param config Runner configuration
     * @param test_overrides Explicit model-light allocation admission after final graph resolution;
     *        rejected for concrete ModelContext and required to return a non-null issuer.
     * @return Unique pointer to IInferenceRunner, or nullptr on failure
     *
     * @code
     * // Unit test example
     * auto mock_ctx = MockModelContextBuilder()
     *     .usePreset(ModelPreset::QWEN2_05B)
     *     .build();
     * auto runner = createTestableInferenceRunner(mock_ctx, DeviceId::cpu());
     * runner->forward(tokens.data(), seq_len);
     * @endcode
     */
    std::unique_ptr<IInferenceRunner> createTestableInferenceRunner(
        std::shared_ptr<IModelContext> model_ctx,
        DeviceId device,
        const InferenceRunnerConfig &config = {},
        const TestableInferenceRunnerOverrides &test_overrides = {});

    /**
     * @brief Freeze one tiered-overlay plan for the graph family that will run.
     *
     * Placement geometry is runtime-policy dependent for models whose GGUF
     * stores a routed-MoE NextN block after the ordinary decoder layers.  A
     * non-MTP runner must not allocate or wait for that inactive bank, while an
     * MTP runner must include it so sidecar graph construction can publish the
     * same residency epoch as the main graph.
     *
     * @param model_ctx Loaded model and tensor-inventory authority.
     * @param config Exact runner policy, including whether MTP is enabled.
     * @return The immutable runtime-active plan, or null when no plan was supplied.
     * @throws std::invalid_argument when model geometry, explicit placement,
     *         or the requested MTP sidecar cannot form a complete plan.
     */
    std::shared_ptr<MoERoutedExpertPlacementPlan> resolveMoERoutedExpertPlacementPlanForModel(
        IModelContext &model_ctx,
        const InferenceRunnerConfig &config);

    /**
     * @brief Resolve routed-expert geometry for one runtime graph family.
     *
     * Only the owned main decoder interval is included. Routed-MoE NextN source
     * layers belong exclusively to the terminal stage when @p mtp retains graph
     * capacity, including MTP-off controls that retain the same graph family.
     *
     * @param model_ctx Loaded model metadata authority.
     * @param mtp Exact MTP graph policy for the runner being constructed.
     * @param pp_stage Optional authenticated main-layer scope; absent means the full model.
     * @return Exact runtime-active layer/expert/hidden/intermediate geometry.
     * @throws std::invalid_argument when enabled MTP metadata is incomplete or
     *         routed sidecar layer identities are not contiguous after the main graph.
     */
    MoERoutedExpertModelMetadata resolveMoERoutedExpertModelMetadataForModel(
        IModelContext &model_ctx,
        const MTPRuntimeConfig &mtp,
        const std::optional<FactoryPPStageConfig> &pp_stage = std::nullopt);

    /**
     * @brief Bind static expert ranges or the retained original fragment family before loading.
     * @param graph_config Participant graph after dense TP and overlay configuration.
     * @param config Original runner policy and pipeline-stage scope.
     * @param device Actual execution device of this graph.
     * @return True when the existing source and collective authorities agree;
     *         false with a diagnostic for an incomplete or incompatible binding.
     *
     * This cold factory step performs no allocation, weight load or collective.
     * Fragment membership comes from the original prepared map, never a newly
     * reconstructed whole-expert range.
     */
    bool configureStaticMoEExpertRange(GraphConfig &graph_config,
        const InferenceRunnerConfig &config, DeviceId device);

    bool applyMoEExpertOverlayConfigToGraphForTesting(
        IModelContext &model_ctx,
        const InferenceRunnerConfig &config,
        const std::shared_ptr<IMPIContext> &runner_mpi_ctx,
        GraphConfig &graph_config,
        DomainTPContextMap &owned_domain_tp_contexts,
        const std::string &log_prefix = "[InferenceRunnerTest]");

    DeviceId resolveMoEExpertOverlayExecutionDeviceForGraph(
        GraphConfig &graph_config,
        const std::shared_ptr<IMPIContext> &runner_mpi_ctx,
        DeviceId requested_device,
        const std::string &log_prefix = "[InferenceRunner]");

    /**
     * @brief Reject any multi-participant MoE graph without its sole RCU owner.
     *
     * Orchestration normalizes every supported multi-device routed-expert
     * topology into ExpertOverlay before factory graph construction. This
     * boundary prevents an incomplete caller from silently recreating the
     * retired per-domain controller path.
     *
     * @param graph_config Fully resolved graph configuration.
     * @param local_tp_ctx Optional rank-local participant topology.
     * @param tp_ctx Optional generic/global participant topology.
     * @throws std::logic_error for missing, inconsistent, or unnormalized
     *         durable residency ownership.
     */
    void validateMoEDurableResidencyAuthorityForGraph(
        const GraphConfig &graph_config,
        const ILocalTPContext *local_tp_ctx,
        const ITPContext *tp_ctx);


    /**
     * @brief Factory function to create a Pipeline Parallelism stage runner
     *
     * Creates an inference runner that executes only a subset of transformer layers,
     * suitable for Pipeline Parallelism deployments. The stage receives activations
     * from the previous stage and produces activations for the next stage.
     *
     * @param stage_ctx Model context with weights (may contain only this stage's weights)
     * @param device Target device for this stage
     * @param pp_config Pipeline parallelism stage configuration
     * @param config General runner configuration
     * @return Unique pointer to IInferenceRunner, or nullptr on failure
     *
     * @note Implementation is provided in a future commit. This is a forward declaration.
     *
     * @code
     * // Example: Create stage 0 of a 2-stage PP setup
     * FactoryPPStageConfig pp_config{
     *     .first_layer = 0,
     *     .last_layer = 12,
     *     .has_embedding = true,
     *     .has_lm_head = false
     * };
     * auto stage_runner = createPPStageRunner(model_ctx, DeviceId::cuda(0), pp_config);
     * @endcode
     */
    std::unique_ptr<IInferenceRunner> createPPStageRunner(
        std::shared_ptr<ModelContext> model_ctx,
        DeviceId device,
        const FactoryPPStageConfig &pp_config,
        const InferenceRunnerConfig &config = {});

    /**
     * @brief Factory function to create RankOrchestrator for LOCAL TP
     *
     * Creates a RankOrchestrator that coordinates multiple devices within
     * a single MPI rank. Use this when LOCAL TP is configured via --tp-scope rank_local.
     *
     * @param model_ctx Model context with weights
     * @param tp_ctx Pre-constructed LOCAL TP context (ownership transferred)
     * @param config Multi-device configuration
     * @return Unique pointer to IRankOrchestrator (extends IInferenceRunner)
     *
     * @code
     * // Create LOCAL TP context
     * auto tp_ctx = createLocalTPContext(
     *     {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)},
     *     {0.5f, 0.5f},
     *     CollectiveBackendType::NCCL);
     *
     * // Create multi-device config
     * RankOrchestrator::Config config;
     * config.devices = tp_ctx->devices();
     * config.weights = tp_ctx->weights();
     * config.backend = CollectiveBackendType::NCCL;
     *
     * // Create orchestrator (returns IInferenceRunner-compatible)
     * auto runner = createRankOrchestrator(model_ctx, std::move(tp_ctx), config);
     * @endcode
     */
    std::unique_ptr<IRankOrchestrator> createRankOrchestrator(
        std::shared_ptr<IModelContext> model_ctx,
        std::unique_ptr<ILocalTPContext> tp_ctx,
        const RankOrchestrator::Config &config);

    /**
     * @brief Factory function to create RankOrchestrator with testable dependencies
     *
     * For unit testing: allows injecting mock device runners and TP context.
     *
     * @param model_ctx Model context (can be MockModelContext)
     * @param device_runners Pre-constructed per-device runners (ownership transferred)
     * @param tp_ctx Pre-constructed LOCAL TP context (can be mock)
     * @param config Multi-device configuration
     * @return Unique pointer to IRankOrchestrator
     */
    std::unique_ptr<IRankOrchestrator> createTestableRankOrchestrator(
        std::shared_ptr<IModelContext> model_ctx,
        std::vector<std::unique_ptr<IInferenceRunner>> device_runners,
        std::unique_ptr<ILocalTPContext> tp_ctx,
        const RankOrchestrator::Config &config);

} // namespace llaminar2

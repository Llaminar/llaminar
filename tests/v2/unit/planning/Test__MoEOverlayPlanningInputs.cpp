/**
 * @file Test__MoEOverlayPlanningInputs.cpp
 * @brief Device-free proofs of shared plan/runtime migration-storage inputs.
 *
 * These tests invoke the production policy adapter, not a command-private
 * estimator. They cover CPU/CUDA/ROCm, one and multiple ranks, replica limits,
 * transfer concurrency, retained MTP capacity, capture/snapshot ownership and
 * invalid geometry without allocating model/device memory. Format-specific byte
 * arithmetic remains covered by the existing
 * all-codebook MoEOverlayCapacityResolver suite downstream of this adapter.
 */
#include "../../fixtures/planning/RecordedHostServicePlanning.h"
#include "planning/MoEOverlayPlanningInputs.h"
#include "planning/MoEOverlayMemoryPlanInputs.h"
#include "models/deepseek4/DeepSeekV4CUDAArrivalWork.h"
#include "models/deepseek4/DeepSeekV4ResidentAdmission.h"
#include "models/deepseek41/DeepSeekV41BufferLayout.h"
#include "execution/moe/MoEOverlayActivationChannelPlan.h"
#include "execution/moe/MoEOverlayHostedDispatchArena.h"
#include "execution/moe/MoEIntermediateShardStaticGraphAdmission.h"
#include "planning/WorkspaceMemoryEstimator.h"
#include "execution/local_execution/graph/GraphBuilderRegistry.h"
#include "execution/moe/MoEOverlayPhysicalResidencyFabric.h"
#include "config/OrchestrationConfig.h"
#include "../models/qwen4exp/Qwen4ExpSidecarFixture.h"
#include "../../utils/CPUExecutionTestGeometry.h"
#include "../../utils/Qwen4ExpPlanningGGUFFixture.h"
#include "loaders/ModelLoader.h"
#include "planning/PlanningModelMetadata.h"
#include "fixtures/planning/RecordedNgramOrdering.h"
#include "utils/SyntheticPlanningFixtureRegistration.h"
#include <gtest/gtest.h>
#include <limits>
#include <set>

namespace llaminar2
{
    namespace
    {
        /** @return Bound two-participant domain with an explicit authority. */
        MoERoutedExpertPlacementPlan topology(DeviceType backend, bool cross_rank = false)
        {
            MoERoutedExpertPlacementPlan plan;
            plan.enabled = true;
            plan.topology = RoutedExpertPlacementTopology::SingleDomain;
            plan.authority_execution = backend == DeviceType::CPU
                ? MoEOverlayAuthorityExecutionKind::HostResident
                : MoEOverlayAuthorityExecutionKind::DeviceResident;
            RoutedExpertDomain domain;
            domain.name = "opaque-domain";
            domain.scope = cross_rank ? ExecutionDomainScope::GLOBAL : ExecutionDomainScope::RANK_LOCAL;
            domain.backend = backend == DeviceType::CPU ? CollectiveBackendType::MPI
                : backend == DeviceType::CUDA ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL;
            domain.owner_rank = 0;
            if (cross_rank) domain.world_ranks = {0, 1};
            for (int index = 0; index < 2; ++index)
                domain.participants.push_back(GlobalDeviceAddress::fromLocalDeviceId(
                    DeviceId(backend, index), cross_rank && index ? "remote" : "local", index));
            domain.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
            plan.continuation_domain = domain.name;
            plan.base_model_domain = domain.name;
            plan.shared_expert_domain = domain.name;
            if (cross_rank)
                plan.continuation_domain_spec.setDensePolicy(DenseParallelPolicy::TensorParallel);
            plan.domains = {domain};
            plan.routed_tiers = {{.name = "not-a-temperature", .domain = domain.name, .priority = 37, .fallback = true}};
            return plan;
        }

        /** @brief Model-free, explicit owners for the same production BOM adapter. */
        struct MemoryInputsFixture
        {
            ModelMemoryProfile model;
            RankExecutionPlan rank;
            OrchestrationConfig config;
            ClusterInventory inventory;
            MoEExpertOverlayExecutionPlan execution;
            MoEOverlayCapacityAdmissionPolicy policy;
            MoEOverlayInferenceGraphFamilyIdentity family;
            std::vector<int> buckets{1, 8, 32, 64, 256};

            /** @brief Prepare a declared rank namespace and model/retained MTP geometry. */
            explicit MemoryInputsFixture(DeviceType backend, int world_size = 1)
            {
                test::ensureSyntheticPlanningFixtureArchitecturesRegistered();
                model.architecture = std::string(test::kTestSyntheticMoEArch);
                model.n_layers = 3;
                model.mtp_layer_count = 1;
                model.expert_count = 8;
                model.expert_used_count = 2;
                rank.rank = 0;
                rank.runtime.batch_size = 1;
                rank.runtime.moe_routed_prefill.overlay_segment_rows = 256;
                config.moe_rebalance.mode = MoERebalanceRuntimeMode::Dynamic;
                config.moe_routed_expert_plan = std::make_shared<MoERoutedExpertPlacementPlan>(
                    topology(backend, world_size > 1));
                inventory.world_size = world_size;
                inventory.ranks.resize(world_size);
                // Authored gathered node identity is distinct from world rank.
                // This fixture declares one physical host per rank.
                for (int index = 0; index < world_size; ++index) {
                    inventory.ranks[index].rank = index;
                    inventory.ranks[index].node_id = index;
                    inventory.ranks[index].local_rank = 0;
                }
                execution = resolveMoEExpertOverlayExecutionPlan(config.moe_routed_expert_plan,
                    {.current_world_rank = 0, .world_size = world_size});
                policy = resolveMoEOverlayCapacityAdmissionPolicy(
                    *config.moe_routed_expert_plan, config, world_size, 2, 8);
                family = {.graph_family_generation = 1, .main_layer_count = 2,
                    .mtp_source_layers = {}, .max_graph_rows = 256, .max_decode_rows = 1,
                    .max_request_count = 1, .max_mtp_draft_depth = 0};
            }

            /** @return Borrowed immutable setup facts, without reading global debug state. */
            MoEOverlayMemoryPlanInputRequest request() const
            {
                return {.model = model, .rank_plan = rank, .config = config,
                    .inventory = inventory, .execution = execution, .capacity_policy = policy,
                    .retained_mtp = rank.runtime.mtp, .graph_family = family,
                    .prefill = {.bucket_rows = buckets, .minimum_sequence_rows = 1, .maximum_cached_buckets = 16},
                    .gpu_weight_load = {.maximum_source_bytes = 1234},
                    .native_source_placement = CPUStoragePlacement::local()};
            }

            /**
             * @brief Project one explicit child while retaining full parent metadata.
             * @param first First owned global main layer.
             * @param last Exclusive owned main end; 64 owns the terminal head.
             * @param retain_mtp Whether this graph family retains the learned predictor.
             * @return Exact boundary passed to the same production memory adapter.
             */
            FactoryPPStageConfig stage(int first, int last, bool retain_mtp)
            {
                model.n_layers = 65;
                rank.first_layer = first;
                rank.last_layer = last - 1;
                rank.has_embedding = first == 0;
                rank.has_lm_head = last == 64;
                rank.runtime.mtp.enabled = retain_mtp;
                config.moe_routed_expert_plan->first_model_layer = first;
                family.first_model_layer = first;
                family.main_layer_count = last - first;
                family.mtp_source_layers = retain_mtp && rank.has_lm_head ? std::vector<int>{64} : std::vector<int>{};
                family.max_decode_rows = std::max(1, resolveMTPRetainedTargetQueryRows(rank.runtime.mtp));
                family.max_mtp_draft_depth = resolveMTPRetainedDraftCapacity(rank.runtime.mtp);
                policy = resolveMoEOverlayCapacityAdmissionPolicy(*config.moe_routed_expert_plan,
                    config, inventory.world_size, family.routedLayerCapacity(), model.expert_count);
                return {.first_layer = first, .last_layer = last,
                    .has_embedding = rank.has_embedding, .has_lm_head = rank.has_lm_head};
            }
        };
    }

    /** @test A single live row cannot borrow another request family's serial directory. */
    TEST(MoEOverlayMemoryPlanInputs, HostedDispatchRequiresSealedOrdinaryAuthority)
    {
        const MTPRuntimeConfig no_predictor{};
        const auto admitted_family = deepseek4::OrdinaryResidentRequest::from(1, no_predictor);
        ASSERT_TRUE(admitted_family);
        for (const int held : {0, 2, 3, 8})
            EXPECT_FALSE(deepseek4::OrdinaryResidentRequest::from(held, no_predictor));
        auto predictor = no_predictor;
        predictor.enabled = true;
        EXPECT_FALSE(deepseek4::OrdinaryResidentRequest::from(1, predictor));
        predictor.enabled = false;
        predictor.graph_capacity_draft_tokens = 1;
        EXPECT_FALSE(deepseek4::OrdinaryResidentRequest::from(1, predictor));
        ForwardInput fwd{};
        fwd.batch_size = 1;
        fwd.execution_role = ForwardExecutionRole::MainInference;
        fwd.graph_submission_intent = ForwardGraphSubmissionIntent::Execute;
        EXPECT_TRUE(admitted_family->admits(fwd));
        fwd.batch_size = 2;
        EXPECT_FALSE(admitted_family->admits(fwd));
        fwd.batch_size = 1;
        fwd.graph_submission_intent = ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch;
        EXPECT_TRUE(admitted_family->admits(fwd));
        fwd.execution_role = ForwardExecutionRole::MTPCondition;
        EXPECT_FALSE(admitted_family->admits(fwd));
        fwd.execution_role = ForwardExecutionRole::MainInference;
        fwd.graph_submission_intent = ForwardGraphSubmissionIntent::WorkspaceDeclaration;
        EXPECT_FALSE(admitted_family->admits(fwd));

        auto plan = topology(DeviceType::CUDA);
        plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
        auto &continuation = plan.domains.front();
        continuation.scope = ExecutionDomainScope::SINGLE;
        continuation.participants.resize(1);
        auto host = continuation;
        host.name = "local-cpu";
        host.backend = CollectiveBackendType::MPI;
        host.participants = {GlobalDeviceAddress::cpu()};
        plan.domains.push_back(host);
        plan.routed_tiers.front().fallback = false;
        plan.routed_tiers.push_back({.name = "capacity", .domain = host.name, .priority = 38, .fallback = true});
        for (const auto authority : {MoEOverlayAuthorityExecutionKind::Unresolved,
                                     MoEOverlayAuthorityExecutionKind::DeviceResident})
        {
            plan.authority_execution = authority;
            EXPECT_FALSE(admitted_family->hostedTopology(plan, 0, 1, MoEExpertTransferMode::SparseTokenRows));
        }
        plan.authority_execution = resolveMoEOverlayAuthorityExecutionKind(plan);
        EXPECT_FALSE(admitted_family->hostedTopology(plan, 0, 1, MoEExpertTransferMode::DenseFullSequence));
        // A multi-rank world with a hosted CPU tier is the unsupported
        // TP-GPU-cohort + hosted-CPU composite: it must fail fast, not
        // silently run the CPU tier nowhere.
        EXPECT_THROW((void)admitted_family->hostedTopology(plan, 0, 2, MoEExpertTransferMode::SparseTokenRows),
            std::invalid_argument);
        const auto admitted = admitted_family->hostedTopology(plan, 0, 1, MoEExpertTransferMode::SparseTokenRows);
        ASSERT_TRUE(admitted.has_value());
        EXPECT_EQ(admitted->source, DeviceId::cuda(0));
        EXPECT_EQ(admitted->world_rank, 0);
        EXPECT_EQ(admitted->cpu_members, (std::vector<std::int32_t>{1}));
        EXPECT_FALSE(admitted_family->hostedTopology(plan, 1, 1, MoEExpertTransferMode::SparseTokenRows));
        plan.domains.front().routed_prefill_assignment_policy = RoutedExpertAssignmentPolicy::LeastLoadedResident;
        EXPECT_THROW((void)admitted_family->hostedTopology(plan, 0, 1, MoEExpertTransferMode::SparseTokenRows),
            std::invalid_argument);
        plan.domains.front().routed_prefill_assignment_policy = RoutedExpertAssignmentPolicy::StaticOwner;
        plan.first_model_layer = 0;
        plan.placements = {{.layer = 0, .routed_expert_tier = {0}}};
        plan.routed_tiers.back().resolved_live_experts_per_layer = {0};
        EXPECT_FALSE(admitted_family->hostedTopology(plan, 0, 1, MoEExpertTransferMode::SparseTokenRows));
        plan.placements.front().routed_expert_tier = {1};
        EXPECT_THROW((void)admitted_family->hostedTopology(plan, 0, 1, MoEExpertTransferMode::SparseTokenRows), std::logic_error);
    }

    /**
     * @test A tensor-parallel GPU cohort with hosted CPU experts fails fast.
     * @details The requested 2xCUDA+2xCPU composite is not admitted: the
     * hosted dispatch topology is the singleton-CUDA form, and any plan that
     * names CPU expert members but cannot resolve that form previously fell
     * through to pure LocalIntermediateShard with the CPU tier silently
     * ignored. That silent collapse is a fail-fast defect: every CPU-member
     * rejection below is now a hard invalid_argument naming the composite,
     * while GPU-only plans keep their original "hosted simply not applicable"
     * answer.
     */
    TEST(MoEOverlayMemoryPlanInputs, HostedTensorParallelCompositeFailsFast)
    {
        const MTPRuntimeConfig no_predictor{};
        const auto admitted_family = deepseek4::OrdinaryResidentRequest::from(1, no_predictor);
        ASSERT_TRUE(admitted_family);
        auto plan = topology(DeviceType::CUDA);
        plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
        auto &continuation = plan.domains.front();
        continuation.scope = ExecutionDomainScope::SINGLE;
        continuation.participants.resize(1);
        auto host = continuation;
        host.name = "local-cpu";
        host.backend = CollectiveBackendType::MPI;
        host.participants = {GlobalDeviceAddress::cpu()};
        plan.domains.push_back(host);
        plan.routed_tiers.front().fallback = false;
        plan.routed_tiers.push_back({.name = "capacity", .domain = host.name, .priority = 38, .fallback = true});
        plan.authority_execution = resolveMoEOverlayAuthorityExecutionKind(plan);

        // Control: the admitted singleton-CUDA continuation + CPU member form
        // still resolves (unchanged behavior for admitted topologies).
        ASSERT_TRUE(admitted_family->hostedTopology(plan, 0, 1, MoEExpertTransferMode::SparseTokenRows).has_value());

        // Instance (a): both cards on one node, one rank owns a 2-GPU
        // continuation (TP cohort) plus its socket's CPU experts.
        auto tp = plan;
        tp.domains.front().participants.push_back(
            GlobalDeviceAddress::fromLocalDeviceId(DeviceId(DeviceType::CUDA, 1), "local", 1));
        EXPECT_THROW((void)admitted_family->hostedTopology(tp, 0, 1, MoEExpertTransferMode::SparseTokenRows),
            std::invalid_argument);

        // Instance (b): one card per node, two ranks, a CPU member per rank.
        EXPECT_THROW((void)admitted_family->hostedTopology(plan, 0, 2, MoEExpertTransferMode::SparseTokenRows),
            std::invalid_argument);

        // Tensor-sharded expert ownership with a hosted CPU tier is the same
        // unimplemented composite and must not degrade to a sharded GPU graph.
        auto sharded = plan;
        sharded.domains.front().routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
        EXPECT_THROW((void)admitted_family->hostedTopology(sharded, 0, 1, MoEExpertTransferMode::SparseTokenRows),
            std::invalid_argument);

        // Controls: GPU-only tiered/resident plans (no CPU expert members) keep
        // the original "hosted is not applicable" answer for both singleton
        // and two-participant continuations.
        auto gpu_only = topology(DeviceType::CUDA);
        gpu_only.topology = RoutedExpertPlacementTopology::TieredOverlay;
        gpu_only.domains.front().scope = ExecutionDomainScope::SINGLE;
        gpu_only.domains.front().routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
        EXPECT_FALSE(admitted_family->hostedTopology(gpu_only, 0, 1, MoEExpertTransferMode::SparseTokenRows).has_value());
        auto gpu_tp = gpu_only;
        gpu_tp.domains.front().participants.resize(2);
        EXPECT_FALSE(admitted_family->hostedTopology(gpu_tp, 0, 1, MoEExpertTransferMode::SparseTokenRows).has_value());

        // Control: pure-CPU continuation + remote multi-rank CPU expert tier has no CUDA
        // ticket publisher and must return nullopt cleanly instead of throwing a CUDA composite error.
        auto cpu_overlay = topology(DeviceType::CPU);
        cpu_overlay.topology = RoutedExpertPlacementTopology::TieredOverlay;
        cpu_overlay.domains.front().scope = ExecutionDomainScope::SINGLE;
        cpu_overlay.domains.front().participants = {GlobalDeviceAddress::cpu(0, "host-0")};
        cpu_overlay.domains.front().world_ranks = {0};
        auto remote_cpu = cpu_overlay.domains.front();
        remote_cpu.name = "remote-cpu";
        remote_cpu.scope = ExecutionDomainScope::GLOBAL;
        remote_cpu.backend = CollectiveBackendType::MPI;
        remote_cpu.participants = {
            GlobalDeviceAddress::cpu(0, "host-1"),
            GlobalDeviceAddress::cpu(0, "host-2"),
            GlobalDeviceAddress::cpu(0, "host-3")};
        remote_cpu.world_ranks = {1, 2, 3};
        cpu_overlay.domains.push_back(remote_cpu);
        cpu_overlay.routed_tiers.front().fallback = false;
        cpu_overlay.routed_tiers.push_back({.name = "remote", .domain = remote_cpu.name, .priority = 10, .fallback = true});
        cpu_overlay.authority_execution = resolveMoEOverlayAuthorityExecutionKind(cpu_overlay);
        EXPECT_FALSE(admitted_family->hostedTopology(cpu_overlay, 0, 4, MoEExpertTransferMode::SparseTokenRows).has_value());
    }

    /**
     * @test Authored topology is accepted before native geometry, and missing/duplicate owners reject.
     * @details This calls the original shared admission boundary without SDK
     * objects, workers or fabricated compiled-backend capability. The fixture
     * declares its topology; production still requires actual gathered facts.
     */
    TEST(MoEOverlayMemoryPlanInputs, ObservedNodeIdentityPrecedesNativeGeometryAdmission)
    {
        for (const auto backend : {DeviceType::CPU,DeviceType::CUDA,DeviceType::ROCm})
        for (const int ranks : {1,2}) {
            SCOPED_TRACE(::testing::Message()<<deviceTypeToString(backend)<<'/'<<ranks);
            MemoryInputsFixture fixture(backend,ranks);
            const auto project=[&] {
                return MoEOverlayActivationChannelPlanner::originalNativeSlotGeometry(
                    *fixture.config.moe_routed_expert_plan,fixture.inventory,fixture.family);
            };
            EXPECT_NO_THROW((void)project());
            fixture.inventory.ranks.back().node_id=-1;
            EXPECT_THROW((void)project(),std::invalid_argument);
            fixture.inventory.ranks.back().node_id=ranks-1;
            if(ranks>1) {
                fixture.inventory.ranks.back().rank=0;
                EXPECT_THROW((void)project(),std::invalid_argument);
            }
        }
    }

    TEST(MoEOverlayPlanningInputs, StaticDoesNotPriceAnyMigrationStorageOnAnyBackend)
    {
        OrchestrationConfig config;
        config.moe_rebalance.mode = MoERebalanceRuntimeMode::Off;
        for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
            for (const int ranks : {1, 2, 3})
            {
                const auto policy = resolveMoEOverlayCapacityAdmissionPolicy(topology(backend), config, ranks, 41, 256);
                EXPECT_FALSE(policy.migrationEnabled());
                EXPECT_EQ(policy.shadow_slots_per_endpoint_layer, 0u);
                EXPECT_EQ(policy.staging_capacity_bytes, 0u);
                EXPECT_EQ(policy.device_transfer_directory_capacity.total_slots, 0u);
                EXPECT_FALSE(policy.device_rebalance_workspace_capacity);
                EXPECT_FALSE(policy.distributed_transport);
                EXPECT_EQ(policy.overlay_world_size, ranks);
            }
    }

    TEST(MoEOverlayPlanningInputs, NativeGpuPolicyKeepsExactModelAndWorkspaceIdentity)
    {
        OrchestrationConfig config;
        config.moe_rebalance.mode = MoERebalanceRuntimeMode::Dynamic;
        for (const auto backend : {DeviceType::CUDA, DeviceType::ROCm})
            for (const int layers : {1, 40, 41})
            {
                SCOPED_TRACE(::testing::Message() << deviceTypeToString(backend) << " layers=" << layers);
                const auto policy = resolveMoEOverlayCapacityAdmissionPolicy(topology(backend), config, 1, layers, 256);
                ASSERT_TRUE(policy.usesDeviceTransferDirectory());
                ASSERT_TRUE(policy.device_rebalance_workspace_capacity);
                const auto &workspace = *policy.device_rebalance_workspace_capacity;
                EXPECT_EQ(workspace.num_layers, layers);
                EXPECT_EQ(workspace.num_experts, 256u);
                EXPECT_EQ(workspace.participant_count, 2u);
                EXPECT_EQ(workspace.layer_window_count, layers > 1 ? layers - 1 : 1);
                EXPECT_EQ(workspace.local_transfer_slot_count, policy.device_transfer_directory_capacity.total_slots);
                EXPECT_EQ(workspace.phase, DeviceMoERebalanceStagePhase::PlanCopyApply);
                EXPECT_EQ(workspace.transfer_mode, DeviceMoERebalanceTransferMode::CompactTransferSlots);
                EXPECT_GT(policy.device_transfer_directory_capacity.active_slots, 0u);
                EXPECT_GT(policy.device_transfer_directory_capacity.staging_slots, 0u);
                EXPECT_EQ(policy.shadow_slots_per_endpoint_layer, 0u);
                EXPECT_EQ(policy.staging_capacity_bytes, 0u);
            }
    }

    TEST(MoEOverlayPlanningInputs, ArbitraryRankFabricPreservesIndependentConcurrencyInputs)
    {
        for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
            for (const unsigned slots : {1u, 2u, 8u})
                for (const unsigned cycles_per_layer : {1u, 3u, 16u})
                {
                    OrchestrationConfig config;
                    config.moe_rebalance.mode = MoERebalanceRuntimeMode::Dynamic;
                    config.moe_rebalance.migration_transfer_slots = slots;
                    config.moe_rebalance.migration_execution_streams = 2u;
                    config.moe_rebalance.dynamic_max_swaps_per_layer = cycles_per_layer;
                    const auto policy = resolveMoEOverlayCapacityAdmissionPolicy(topology(backend, true), config, 3, 41, 256);
                    ASSERT_TRUE(policy.usesPhysicalResidencyFabric());
                    EXPECT_EQ(policy.maximum_concurrent_cycles, slots);
                    EXPECT_EQ(policy.maximum_execution_streams, 2u);
                    EXPECT_EQ(policy.maximum_cycles_per_layer, cycles_per_layer);
                    EXPECT_EQ(policy.shadow_slots_per_endpoint_layer, std::min(slots, cycles_per_layer));
                    EXPECT_EQ(policy.staging_capacity_bytes, MoEOverlayCapacityAdmissionPolicy::kProductionStagingBytes);
                    EXPECT_TRUE(policy.distributed_transport);
                    EXPECT_EQ(policy.overlay_world_size, 3);
                    EXPECT_FALSE(policy.device_rebalance_workspace_capacity);
                    EXPECT_EQ(policy.device_transfer_directory_capacity.total_slots, 0u);
                }
    }

    TEST(MoEOverlayPlanningInputs, MixedGpuTierAndMultiplePrioritiesUseTheExistingFabricPolicy)
    {
        OrchestrationConfig config;
        config.moe_rebalance.mode = MoERebalanceRuntimeMode::Dynamic;
        auto plan = topology(DeviceType::CUDA);
        plan.domains[0].participants[1] = GlobalDeviceAddress::rocm(0);
        EXPECT_TRUE(resolveMoEOverlayCapacityAdmissionPolicy(plan, config, 1, 41, 256).usesPhysicalResidencyFabric());
        plan = topology(DeviceType::ROCm);
        plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
        auto other = plan.domains[0];
        other.name = "other";
        plan.domains.push_back(other);
        plan.routed_tiers.push_back({.name = "other-priority", .domain = other.name, .priority = 99});
        EXPECT_TRUE(resolveMoEOverlayCapacityAdmissionPolicy(plan, config, 1, 41, 256).usesPhysicalResidencyFabric());
    }

    TEST(MoEOverlayPlanningInputs, InvalidGeometryOrUnresolvedAuthorityCannotReachAdmission)
    {
        OrchestrationConfig config;
        config.moe_rebalance.mode = MoERebalanceRuntimeMode::Dynamic;
        auto plan = topology(DeviceType::CUDA);
        for (const int invalid : {-1, 0})
        {
            EXPECT_THROW((void)resolveMoEOverlayCapacityAdmissionPolicy(plan, config, invalid, 41, 256), std::invalid_argument);
            EXPECT_THROW((void)resolveMoEOverlayCapacityAdmissionPolicy(plan, config, 1, invalid, 256), std::invalid_argument);
            EXPECT_THROW((void)resolveMoEOverlayCapacityAdmissionPolicy(plan, config, 1, 41, invalid), std::invalid_argument);
        }
        plan.authority_execution = MoEOverlayAuthorityExecutionKind::Unresolved;
        EXPECT_THROW((void)resolveMoEOverlayCapacityAdmissionPolicy(plan, config, 1, 41, 256), std::invalid_argument);
    }

    TEST(MoEOverlayMemoryPlanInputs, NativeDeepSeekV4ShardOwnsNoCompactEndpoint)
    {
        using Path = GPUIntermediateShardGraphPath;
        auto plan = topology(DeviceType::CUDA);
        plan.domains.front().routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
        EXPECT_EQ(selectGPUIntermediateShardGraphPath(&plan, DeviceId::cuda(0), true, true, false),
                  Path::NativeShardWithoutCompactEndpoint);
        EXPECT_EQ(selectGPUIntermediateShardGraphPath(&plan, DeviceId::cuda(0), true, true, true), Path::NativeShard);
        EXPECT_EQ(selectGPUIntermediateShardGraphPath(&plan, DeviceId::cuda(0), false, true, false), Path::GenericEndpoint);
        EXPECT_EQ(selectGPUIntermediateShardGraphPath(&plan, DeviceId::cuda(0), true, false, false), Path::NativeShard);
        auto cpu = topology(DeviceType::CPU).domains.front();
        cpu.name = "host-endpoint";
        cpu.scope = ExecutionDomainScope::NODE_LOCAL;
        cpu.routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
        plan.domains.push_back(cpu);
        plan.routed_tiers.push_back({.name = "host", .domain = cpu.name});
        EXPECT_NE(selectGPUIntermediateShardGraphPath(&plan, DeviceId::cuda(0), true, true, false),
                  Path::NativeShardWithoutCompactEndpoint);
    }

    TEST(MoEOverlayMemoryPlanInputs, GenericRoutedProjectionQuoteFollowsGraphPath)
    {
        using Path = GPUIntermediateShardGraphPath;
        ModelMemoryProfile profile;
        profile.architecture = "deepseek4";
        profile.n_layers = 1;
        const TensorSizeInfo routed{.name = "blk.0.ffn_gate_exps.weight", .quant_type = "Q8_0",
            .elements = 128u * 128u, .K = 128, .layer_index = 0};
        const TensorSizeInfo ordinary{.name = "blk.0.ffn_gate_shexp.weight", .quant_type = "Q8_0",
            .elements = 128u * 128u, .K = 128, .layer_index = 0};
        auto plan = topology(DeviceType::CUDA);
        plan.domains.front().routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
        const auto check = [&](Path path, bool generic_routed) {
            SCOPED_TRACE(static_cast<int>(path));
            WorkspaceMemoryGeometry geometry{.device = DeviceId::cuda(0), .last_layer = 0,
                .routed_projection_workspace = routedProjectionWorkspaceOwnership(path)};
            EXPECT_EQ(WorkspaceMemoryEstimator::ownsGenericCUDAQuantizedProjectionSource(
                routed, profile, geometry), generic_routed);
            EXPECT_TRUE(WorkspaceMemoryEstimator::ownsGenericCUDAQuantizedProjectionSource(
                ordinary, profile, geometry));
        };
        check(selectGPUIntermediateShardGraphPath(&plan, DeviceId::cuda(0), true, true, false), false);
        check(selectGPUIntermediateShardGraphPath(&plan, DeviceId::cuda(0), true, true, true), true);
        check(selectGPUIntermediateShardGraphPath(&plan, DeviceId::cuda(0), false, true, false), true);
        check(selectGPUIntermediateShardGraphPath(&plan, DeviceId::cuda(0), true, false, false), true);
        auto cpu = topology(DeviceType::CPU).domains.front();
        cpu.name = "mapped-target";
        cpu.scope = ExecutionDomainScope::NODE_LOCAL;
        cpu.routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
        plan.authority_execution = MoEOverlayAuthorityExecutionKind::HostResident;
        plan.domains.push_back(cpu);
        plan.routed_tiers.push_back({.name = "host", .domain = cpu.name});
        const auto mapped = selectGPUIntermediateShardGraphPath(&plan, DeviceId::cuda(0), true, true, false);
        EXPECT_EQ(mapped, Path::MappedEndpoint);
        check(mapped, true);
    }

    TEST(MoEOverlayMemoryPlanInputs, BackendSymmetryPreservesExactOwnersAndLimits)
    {
        for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
        {
            MemoryInputsFixture fixture(backend);
            fixture.config.max_gpu_memory_mb = 789;
            fixture.config.max_cpu_memory_mb = 123;
            const auto result = buildMoEOverlayMemoryPlanInputs(fixture.request(), 8);
            const auto &input = result.local_capacity;
            EXPECT_EQ(input.model_profile, &fixture.model);
            EXPECT_EQ(input.rank_plan, &fixture.rank);
            EXPECT_EQ(input.overlay_plan, fixture.config.moe_routed_expert_plan.get());
            EXPECT_EQ(input.rank_inventory, &fixture.inventory.ranks[0]);
            EXPECT_EQ(input.cluster_inventory, &fixture.inventory);
            EXPECT_EQ(input.max_gpu_memory_bytes, 789u * 1024u * 1024u);
            EXPECT_EQ(input.max_cpu_memory_bytes, 123u * 1024u * 1024u);
            ASSERT_TRUE(input.gpu_weight_load);
            EXPECT_EQ(input.gpu_weight_load->maximum_source_bytes, 1234u);
            EXPECT_EQ(result.prefill_segment_rows, 8);
            EXPECT_EQ(input.resident_graph_rows, 8);
            EXPECT_EQ(input.activation_channel_row_capacity, 8);
            EXPECT_EQ(input.activation_graph_family_count, 1u);
            EXPECT_EQ(result.model_graph_identity_count, 5u); // Two buckets, two prefill reserves, serial decode.
            EXPECT_TRUE(input.captured_graph_plan.valid());
            EXPECT_EQ(input.host_demand_memory.has_value(), backend == DeviceType::CPU);
        }
    }

    TEST(MoEOverlayMemoryPlanInputs, RetainedDepthFifteenCannotBeTruncatedBySmallPrefill)
    {
        for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
        for (const auto mode : {MTPDepthPolicyMode::Fixed, MTPDepthPolicyMode::Dynamic})
        for (const bool active_mtp : {false, true})
        for (const int requests : {1, 4})
        {
            SCOPED_TRACE(::testing::Message() << deviceTypeToString(backend)
                << " active=" << active_mtp << " mode=" << static_cast<int>(mode)
                << " requests=" << requests);
            MemoryInputsFixture fixture(backend);
            fixture.rank.runtime.batch_size = requests;
            fixture.rank.runtime.mtp.enabled = active_mtp;
            fixture.rank.runtime.mtp.draft_tokens = mode == MTPDepthPolicyMode::Fixed ? 15 : 2;
            fixture.rank.runtime.mtp.graph_capacity_draft_tokens = 15;
            fixture.rank.runtime.mtp.max_request_batch = requests;
            fixture.rank.runtime.mtp.depth_policy.mode = mode;
            fixture.rank.runtime.mtp.depth_policy.max_depth = 15;
            fixture.family.mtp_source_layers = {2};
            fixture.family.max_decode_rows = resolveMTPRetainedTargetQueryRows(fixture.rank.runtime.mtp);
            fixture.family.max_request_count = requests;
            fixture.family.max_mtp_draft_depth = resolveMTPRetainedDraftCapacity(fixture.rank.runtime.mtp);
            fixture.policy = resolveMoEOverlayCapacityAdmissionPolicy(*fixture.config.moe_routed_expert_plan,
                fixture.config, fixture.inventory.world_size, fixture.family.routedLayerCapacity(), fixture.model.expert_count);
            const auto result = buildMoEOverlayMemoryPlanInputs(fixture.request(), 1);
            EXPECT_EQ(result.prefill_segment_rows, 1);
            EXPECT_EQ(result.local_capacity.resident_graph_rows, 16 * requests);
            EXPECT_EQ(result.local_capacity.activation_channel_row_capacity, fixture.family.max_decode_rows);
            EXPECT_EQ(result.local_capacity.activation_graph_family_count, 2u);
            if (result.local_capacity.host_demand_memory)
            {
                EXPECT_EQ(result.local_capacity.host_demand_memory->geometry().num_layers, 3);
                EXPECT_EQ(result.local_capacity.host_demand_memory->geometry().maximum_invocation_rows,
                          fixture.family.max_decode_rows);
            }
        }
    }

    TEST(MoEOverlayMemoryPlanInputs, ExplicitRetainedPolicyOwnsCapacityOverTheCurrentRequest)
    {
        MemoryInputsFixture fixture(DeviceType::CPU);
        MTPRuntimeConfig retained = fixture.rank.runtime.mtp;
        retained.graph_capacity_draft_tokens = 15;
        fixture.family.mtp_source_layers = {2};
        fixture.family.max_decode_rows = resolveMTPRetainedTargetQueryRows(retained);
        fixture.family.max_mtp_draft_depth = resolveMTPRetainedDraftCapacity(retained);
        const MoEOverlayMemoryPlanInputRequest request{
            .model = fixture.model, .rank_plan = fixture.rank, .config = fixture.config,
            .inventory = fixture.inventory, .execution = fixture.execution,
            .capacity_policy = fixture.policy, .retained_mtp = retained,
            .graph_family = fixture.family, .prefill = fixture.request().prefill};
        EXPECT_EQ(buildMoEOverlayMemoryPlanInputs(request, 1).local_capacity.resident_graph_rows, 16);
        // The current request is MTP-off; deriving capacity from it loses the
        // retained verifier family that a later request is entitled to reuse.
        EXPECT_THROW((void)buildMoEOverlayMemoryPlanInputs(fixture.request(), 1), std::invalid_argument);
    }

    TEST(MoEOverlayMemoryPlanInputs, HostDemandUsesFlattenedBatchAndDistributedPublication)
    {
        MemoryInputsFixture fixture(DeviceType::CPU, 3);
        fixture.rank.runtime.batch_size = 4;
        fixture.family.max_request_count = 4;
        const auto result = buildMoEOverlayMemoryPlanInputs(fixture.request(), 32);
        ASSERT_TRUE(result.local_capacity.host_demand_memory);
        const auto &demand = *result.local_capacity.host_demand_memory;
        EXPECT_EQ(demand.geometry().maximum_invocation_rows, 128);
        EXPECT_EQ(demand.geometry().publication, MoEOverlayDemandPublicationScope::Distributed);
        EXPECT_GT(demand.mailboxBytes(), 0u);
        EXPECT_EQ(demand.geometry().num_layers, 2); // No retained sidecar in this request.

        fixture.config.moe_rebalance.mode = MoERebalanceRuntimeMode::Off;
        EXPECT_FALSE(buildMoEOverlayMemoryPlanInputs(fixture.request(), 32).local_capacity.host_demand_memory);
    }

    /** @test Movable host authorities still require evidence; device owners forbid its mirror. */
    TEST(MoEOverlayMemoryPlanInputs, LocalCapacityDemandValidationPreservesMovableAuthority)
    {
        MemoryInputsFixture host(DeviceType::CPU, 2);
        host.rank.runtime.moe_rebalance.mode = MoERebalanceRuntimeMode::Dynamic;
        auto host_input = buildMoEOverlayMemoryPlanInputs(host.request(), 32).local_capacity;
        ASSERT_TRUE(host_input.host_demand_memory);
        const auto evidence = host_input.host_demand_memory;
        host_input.host_demand_memory.reset();
        try
        {
            (void)test::planWithRecordedHostServices(host_input);
            FAIL() << "Movable host capacity accepted missing routing evidence";
        }
        catch (const std::invalid_argument &error)
        {
            EXPECT_NE(std::string(error.what()).find("requires exactly its routing-evidence BOM"), std::string::npos);
        }

        for (const auto backend : {DeviceType::CUDA, DeviceType::ROCm})
        {
            MemoryInputsFixture device(backend);
            device.rank.runtime.moe_rebalance.mode = MoERebalanceRuntimeMode::Dynamic;
            auto input = buildMoEOverlayMemoryPlanInputs(device.request(), 32).local_capacity;
            ASSERT_FALSE(input.host_demand_memory);
            input.host_demand_memory = evidence;
            EXPECT_THROW((void)test::planWithRecordedHostServices(input), std::invalid_argument);
        }
    }

    /** @test CUDA admission refuses an installed builder lacking its arrival declaration. */
    TEST(MoEOverlayMemoryPlanInputs, CUDAArrivalAdmissionRequiresBuilderDeclaration)
    {
        MemoryInputsFixture fixture(DeviceType::CUDA);
        fixture.model.architecture = "overlay-arrival-declaration-negative-control";
        GraphBuilderRegistry::registerFactory(fixture.model.architecture,
            [](const GraphConfig &, std::shared_ptr<IMPIContext>) { return std::shared_ptr<IGraphBuilder>{}; });
        ASSERT_TRUE(GraphBuilderRegistry::isSupported(fixture.model.architecture));
        try
        {
            (void)buildMoEOverlayMemoryPlanInputs(fixture.request(), 64);
            FAIL() << "CUDA ExpertOverlay admission accepted a builder with no arrival declaration";
        }
        catch (const std::invalid_argument &error)
        {
            EXPECT_STREQ(error.what(), "CUDA ExpertOverlay graph builder 'overlay-arrival-declaration-negative-control' "
                "has no native arrival-site declaration for physical-memory admission");
        }
    }

    /**
     * @test Every installed routed-MoE builder declares its CUDA arrival sites.
     *
     * A builder registered without the declaration admits single-device
     * placements but rejects every CUDA ExpertOverlay plan at startup. The
     * classification below names every built-in architecture, so a new
     * registration must state whether it lowers routed MoE layers.
     */
    TEST(MoEOverlayMemoryPlanInputs, CUDAArrivalAdmissionCoversEveryRoutedMoEBuilder)
    {
        const std::set<std::string> routed_moe{"deepseek4", "deepseek41", "qwen4exp"};
        // Routed MoE fused inside resident persistent per-layer megakernels: no
        // ExpertOverlay arrival sites exist, so CUDA overlay admission must refuse it.
        const std::set<std::string> fused_resident_moe{"nemochonk"};
        for (const auto &architecture : GraphBuilderRegistry::supportedArchitectures())
        {
            if (architecture.rfind("overlay-arrival-declaration-", 0) == 0 ||
                architecture.rfind("test_synthetic_", 0) == 0)
                continue;
            EXPECT_TRUE(routed_moe.count(architecture) ||
                        fused_resident_moe.count(architecture))
                << "Unclassified graph builder '" << architecture << "'";
        }
        for (const auto &architecture : routed_moe)
        {
            SCOPED_TRACE(architecture);
            EXPECT_EQ(GraphBuilderRegistry::requireArrivalDeclaration(architecture),
                &DeviceMoEArrivalForwardDeclaration::declare);
            MemoryInputsFixture fixture(DeviceType::CUDA);
            fixture.model.architecture = architecture;
            EXPECT_NO_THROW((void)buildMoEOverlayMemoryPlanInputs(fixture.request(), 64));
        }
        for (const auto &architecture : fused_resident_moe)
        {
            SCOPED_TRACE(architecture);
            MemoryInputsFixture fixture(DeviceType::CUDA);
            fixture.model.architecture = architecture;
            EXPECT_THROW((void)buildMoEOverlayMemoryPlanInputs(fixture.request(), 64), std::invalid_argument);
        }
    }

    /** @test Native arrival increments require an actual base executable slot per owner. */
    TEST(MoEOverlayMemoryPlanInputs, CUDAArrivalCensusRequiresBaseExecutableSlots)
    {
        const auto device = DeviceId::cuda(0);
        auto inventory = CapturedGraphExecutableInventory::monolithic(2);
        const auto base = estimateCapturedGraphExecutableBytes(device, inventory);
        inventory.cuda_arrival_owners.add({CUDAArrivalOwnerRole::PrefixDecode, 1u, 1u});
        inventory.cuda_arrival_owners.add({CUDAArrivalOwnerRole::RestoredPrefixBridge, 1u, 1u});
        EXPECT_EQ(estimateCapturedGraphExecutableBytes(device, inventory) - base,
            2u * quoteCUDALiveLaunchReservationBytes(1u));
        inventory.cuda_arrival_owners.add({CUDAArrivalOwnerRole::PrefixRehydration, 1u, 1u});
        EXPECT_THROW((void)estimateCapturedGraphExecutableBytes(device, inventory), std::invalid_argument);
    }

    /** @test Native DeepSeek work handles count live definitions, not selectors, rows, or CPU cutpoints. */
    TEST(MoEOverlayMemoryPlanInputs, DeepSeekV4ResidentCUDAWorkHandleGeometry)
    {
        using namespace llaminar2::deepseek4;
        using Phase = CUDAArrivalPhase;
        using Attention = CUDAArrivalAttention;
        EXPECT_EQ(residentCUDAArrivalSites(Phase::CountedPrefill, 43u, 21u), 193u);
        EXPECT_EQ(residentCUDAArrivalSites(Phase::FixedDecodePosition, 43u, 21u), 43u);
        for (const auto phase : {Phase::CountedPrefill, Phase::FixedDecodePosition})
        {
            const auto one = ingressCUDAArrivalSites(phase) + postCUDAArrivalSites(phase);
            EXPECT_EQ(residentCUDAArrivalSites(phase, 1u, 0u),
                one + nativeAttentionCUDAArrivalSites(phase, Attention::WindowOrExhaustive));
            EXPECT_EQ(residentCUDAArrivalSites(phase, 1u, 1u),
                one + nativeAttentionCUDAArrivalSites(phase, Attention::Selected));
            EXPECT_THROW((void)residentCUDAArrivalSites(phase, 0u, 0u), std::invalid_argument);
            EXPECT_THROW((void)residentCUDAArrivalSites(phase, 3u, 4u), std::invalid_argument);
        }
        EXPECT_THROW((void)residentCUDAArrivalSites(Phase::CountedPrefill, std::numeric_limits<std::size_t>::max(), 1u),
            std::overflow_error);
        EXPECT_EQ(residentCUDAArrivalSites(Phase::FixedDecodePosition, 61u, 61u), 61u);
        EXPECT_EQ(residentCUDAArrivalSites(Phase::CountedPrefill, 257u, 19u), 1047u);
    }

    /** @test Prefix policy cannot change epoch-owned CUDA arrival or physical executable counts. */
    TEST(MoEOverlayMemoryPlanInputs, CUDAPrefixEnablementPreservesEpochOwnedArrivalBOM)
    {
        MemoryInputsFixture fixture(DeviceType::CUDA);
        fixture.rank.runtime.moe_routed_prefill.least_loaded_min_routed_rows = 16;
        auto &domain = fixture.config.moe_routed_expert_plan->domains.front();
        fixture.rank.runtime.prefix_cache.storage_mode = PrefixCacheStorageMode::Ram;
        using Role = CUDAArrivalOwnerRole;
        for (const auto assignment : {RoutedExpertAssignmentPolicy::StaticOwner,
                                      RoutedExpertAssignmentPolicy::LeastLoadedResident})
        {
            domain.routed_prefill_assignment_policy = assignment;
            fixture.execution = resolveMoEExpertOverlayExecutionPlan(fixture.config.moe_routed_expert_plan,
                {.current_world_rank = 0, .world_size = 1});
            fixture.rank.runtime.prefix_cache.enabled = false;
            const auto cold = buildMoEOverlayMemoryPlanInputs(fixture.request(), 64);
            fixture.rank.runtime.prefix_cache.enabled = true;
            const auto warm = buildMoEOverlayMemoryPlanInputs(fixture.request(), 64);
            const auto &inventory = warm.local_capacity.captured_graph_plan.resident_executables;
            const auto &control = cold.local_capacity.captured_graph_plan.resident_executables;
            EXPECT_EQ(inventory.residentExecutableCount(), control.residentExecutableCount());
            EXPECT_EQ(inventory.cuda_arrival_owners.reservationBytes(), control.cuda_arrival_owners.reservationBytes());
            std::size_t prefill_owners = 0;
            for (const auto &population : inventory.cuda_arrival_owners.populations())
            {
                EXPECT_NE(population.role, Role::PrefixDecode);
                EXPECT_NE(population.role, Role::PrefixRehydration);
                EXPECT_NE(population.role, Role::RestoredPrefixBridge);
                if (population.role == Role::Prefill)
                {
                    prefill_owners += population.owners;
                    EXPECT_EQ(population.sites_per_owner, 2u);
                }
            }
            EXPECT_EQ(prefill_owners, assignment == RoutedExpertAssignmentPolicy::StaticOwner ? 0u : 4u);
        }
    }

    /** @test DeepSeek-V4.1 keeps a graph with and one without the vocabulary head per bucket, and the card sizes every launch of both. */
    TEST(MoEOverlayMemoryPlanInputs, DeepSeekV41PricesBothGraphsOfABucketAndTheirLaunches)
    {
        MemoryInputsFixture fixture(DeviceType::CUDA);
        const auto common = buildMoEOverlayMemoryPlanInputs(fixture.request(), 8);
        fixture.model.architecture = "deepseek41";
        fixture.model.deepseek_v41.emplace().layers = 2;
        const auto result = buildMoEOverlayMemoryPlanInputs(fixture.request(), 8);
        EXPECT_EQ(result.model_graph_identity_count, common.model_graph_identity_count) << "the sources of packets stay the same";
        const auto &graphs = result.local_capacity.captured_graph_plan.resident_executables;
        EXPECT_EQ(graphs.model_graph_identity_count, common.local_capacity.captured_graph_plan.resident_executables.model_graph_identity_count + 2u) << "two buckets";
        ASSERT_EQ(graphs.cuda_arrival_owners.populations().size(), 2u);
        for (const auto &population : graphs.cuda_arrival_owners.populations())
        {
            EXPECT_EQ(population.role, CUDAArrivalOwnerRole::Prefill);
            EXPECT_EQ(population.owners, 2u);
            EXPECT_EQ(population.sites_per_owner, deepSeekV41ChunkLaunches(2));
        }
    }

    TEST(MoEOverlayMemoryPlanInputs, SnapshotVariantsRemainExecutableOwnersNotCompilationUnits)
    {
        MemoryInputsFixture fixture(DeviceType::CPU);
        auto request = fixture.request();
        request.snapshot_capacity = {.per_accelerator_bytes = 4096};
        request.model_graph_topology_variant_count = 2;
        const auto result = buildMoEOverlayMemoryPlanInputs(request, 64);
        EXPECT_EQ(result.local_capacity.graph_snapshot_memory, request.snapshot_capacity);
        EXPECT_EQ(result.local_capacity.captured_graph_plan.resident_executables.model_graph_topology_variant_count, 2u);
        EXPECT_EQ(result.local_capacity.captured_graph_plan.compilation.model_graph_identity_count,
                  result.model_graph_identity_count);
        request.snapshot_capacity = {};
        EXPECT_THROW((void)buildMoEOverlayMemoryPlanInputs(request, 64), std::invalid_argument);
    }

    TEST(MoEOverlayMemoryPlanInputs, IncompleteRankFamilyCacheOrCapacityFailsBeforeAdmission)
    {
        MemoryInputsFixture fixture(DeviceType::CUDA);
        EXPECT_THROW((void)buildMoEOverlayMemoryPlanInputs(fixture.request(), 0), std::invalid_argument);
        auto request = fixture.request();
        request.prefill.maximum_cached_buckets = 2;
        EXPECT_THROW((void)buildMoEOverlayMemoryPlanInputs(request, 8), std::invalid_argument);
        auto empty_ladder = fixture.request();
        empty_ladder.prefill.bucket_rows = {};
        EXPECT_THROW((void)buildMoEOverlayMemoryPlanInputs(empty_ladder, 8), std::invalid_argument);
        fixture.execution.current_rank.world_rank = 1;
        EXPECT_THROW((void)buildMoEOverlayMemoryPlanInputs(fixture.request(), 8), std::invalid_argument);
        fixture.execution.current_rank.world_rank = 0;
        fixture.family.max_decode_rows = 16;
        EXPECT_THROW((void)buildMoEOverlayMemoryPlanInputs(fixture.request(), 8), std::invalid_argument);
        fixture.family.max_decode_rows = 1;
        fixture.config.max_gpu_memory_mb = std::numeric_limits<std::size_t>::max();
        EXPECT_THROW((void)buildMoEOverlayMemoryPlanInputs(fixture.request(), 8), std::overflow_error);
    }

    /** @test Main capture frontiers exclude appended predictor blocks. */
    TEST(MoEOverlayMemoryPlanInputs, PipelineCaptureUsesOwnedMainLayers)
    {
        MemoryInputsFixture fixture(DeviceType::CPU);
        const auto result = buildMoEOverlayMemoryPlanInputs(fixture.request(), 8);
        EXPECT_EQ(result.local_capacity.captured_graph_plan.compilation.compilation_units_per_model_graph,
                  size_t(fixture.family.main_layer_count + 1));
        EXPECT_EQ(result.local_capacity.graph_family.routedLayerCapacity(), 2);
    }

    /** @test All backends retain global origins and compact row counts without truncating metadata. */
    TEST(MoEOverlayMemoryPlanInputs, PipelineScopePreservesOwnedMainAndRoutedSidecars)
    {
        for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
            for (const int first : {0, 32, 40})
                for (const bool retained : {false, true})
                    for (const auto mode : {MTPDepthPolicyMode::Fixed, MTPDepthPolicyMode::Dynamic})
                    {
                        SCOPED_TRACE(::testing::Message() << deviceTypeToString(backend) << '/' << first << '/' << retained << '/' << int(mode));
                        MemoryInputsFixture fixture(backend);
                        fixture.rank.runtime.mtp.depth_policy.mode = mode;
                        const auto scope = fixture.stage(first, first == 0 ? 32 : 64, retained);
                        auto request = fixture.request();
                        request.pipeline_stage = scope;
                        const auto result = buildMoEOverlayMemoryPlanInputs(request, 8);
                        const auto &input = result.local_capacity;
                        EXPECT_EQ(input.model_profile, &fixture.model);
                        EXPECT_EQ(input.model_profile->n_layers, 65);
                        EXPECT_EQ(input.graph_family.first_model_layer, first);
                        EXPECT_EQ(input.graph_family.main_layer_count, scope.layerCount());
                        EXPECT_EQ(input.graph_family.routedLayerCapacity(), scope.layerCount() + (retained && scope.has_lm_head ? 1 : 0));
                        EXPECT_EQ(input.graph_family.mtp_source_layers, fixture.family.mtp_source_layers);
                        EXPECT_EQ(input.captured_graph_plan.compilation.compilation_units_per_model_graph,
                            backend == DeviceType::CPU ? size_t(scope.layerCount() + 1) : 1u);
                        if (input.host_demand_memory)
                            EXPECT_EQ(input.host_demand_memory->geometry().num_layers, input.graph_family.routedLayerCapacity());
                    }
    }

    /** @test Foreign origins, missing boundaries and nonterminal predictors fail before admission. */
    TEST(MoEOverlayMemoryPlanInputs, PipelineScopeRejectsForeignOrIncompleteOwnership)
    {
        for (int mutation = 0; mutation < 15; ++mutation)
        {
            SCOPED_TRACE(mutation);
            MemoryInputsFixture fixture(DeviceType::ROCm);
            const auto scope = fixture.stage(32, 64, true);
            auto request = fixture.request();
            request.pipeline_stage = scope;
            switch (mutation)
            {
                case 0: request.pipeline_stage.reset(); break;
                case 1: request.pipeline_stage->first_layer = 31; break;
                case 2: request.pipeline_stage->last_layer = 63; break;
                case 3: request.pipeline_stage->has_embedding = true; break;
                case 4: request.pipeline_stage->has_lm_head = false; break;
                case 5: fixture.rank.first_layer = 0; break;
                case 6: fixture.rank.has_lm_head = false; break;
                case 7: fixture.family.first_model_layer = 0; break;
                case 8: fixture.config.moe_routed_expert_plan->first_model_layer = 0; break;
                case 9: fixture.family.mtp_source_layers = {65}; break;
                case 10: fixture.rank.next_rank = 1; break;
                case 11:
                    request.pipeline_stage = fixture.stage(0, 32, true);
                    fixture.family.mtp_source_layers = {64};
                    break;
                case 12:
                    request.pipeline_stage = fixture.stage(0, 32, false);
                    request.pipeline_stage.reset();
                    break;
                case 13: fixture.policy.device_rebalance_workspace_capacity->num_layers = 65; break;
                case 14: fixture.policy.device_rebalance_workspace_capacity->num_experts = 9; break;
            }
            EXPECT_THROW((void)buildMoEOverlayMemoryPlanInputs(request, 8), std::invalid_argument);
        }
    }
    /** @test Main-only block_count and inline block_count retain the same exact routed sidecar owners. */
    TEST(MoEOverlayMemoryPlanInputs, SourceCountContractPreservesSeparateAndInlinePredictors)
    {
        const test::Qwen4ExpSidecarFixture source;
        const auto separate = ModelMemoryProfile::fromGGUF(source.main, source.predictor,
            SharedPredictorMaterialization::Active);
        ASSERT_EQ(separate.mainLayerCount(), 48);
        ASSERT_EQ(separate.totalLayerCount(), 49);
        for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
            for (const bool separate_source : {false, true})
                for (const bool retained : {false, true})
                {
                    SCOPED_TRACE(::testing::Message() << int(backend) << '/' << separate_source << '/' << retained);
                    MemoryInputsFixture fixture(backend);
                    fixture.model.n_layers = separate_source ? 48 : 49;
                    fixture.model.mtp_layer_count = 1;
                    if (separate_source) fixture.model = separate;
                    fixture.rank.runtime.mtp.enabled = retained;
                    fixture.family.main_layer_count = 48;
                    fixture.family.mtp_source_layers = retained ? std::vector<int>{48} : std::vector<int>{};
                    fixture.family.max_decode_rows = std::max(1, resolveMTPRetainedTargetQueryRows(fixture.rank.runtime.mtp));
                    fixture.family.max_mtp_draft_depth = resolveMTPRetainedDraftCapacity(fixture.rank.runtime.mtp);
                    fixture.policy = resolveMoEOverlayCapacityAdmissionPolicy(*fixture.config.moe_routed_expert_plan,
                        fixture.config, 1, fixture.family.routedLayerCapacity(), fixture.model.expert_count);
                    const auto result = buildMoEOverlayMemoryPlanInputs(fixture.request(), 8);
                    EXPECT_EQ(result.local_capacity.model_profile, &fixture.model);
                    EXPECT_EQ(result.local_capacity.model_profile->n_layers, separate_source ? 48 : 49);
                    EXPECT_EQ(result.local_capacity.graph_family.main_layer_count, 48);
                    EXPECT_EQ(result.local_capacity.graph_family.routedLayerCapacity(), retained ? 49 : 48);
                    EXPECT_EQ(result.local_capacity.graph_family.mtp_source_layers, fixture.family.mtp_source_layers);
                    EXPECT_EQ(result.local_capacity.captured_graph_plan.compilation.compilation_units_per_model_graph,
                        backend == DeviceType::CPU ? 49u : 1u);
                }
    }

    /** @test An authored PP terminal scope owns source48; foreign main/source bounds still fail. */
    TEST(MoEOverlayMemoryPlanInputs, SeparatePredictorPipelineUsesCanonicalMainAndTotalBounds)
    {
        const test::Qwen4ExpSidecarFixture source;
        const auto separate = ModelMemoryProfile::fromGGUF(source.main, source.predictor,
            SharedPredictorMaterialization::Active);
        for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
            for (int mutation = -1; mutation < 7; ++mutation)
            {
                SCOPED_TRACE(::testing::Message() << int(backend) << '/' << mutation);
                MemoryInputsFixture fixture(backend);
                fixture.model = separate;
                fixture.rank.first_layer = 20;
                fixture.rank.last_layer = 47;
                fixture.rank.has_embedding = false;
                fixture.rank.has_lm_head = true;
                fixture.rank.runtime.mtp.enabled = true;
                fixture.config.moe_routed_expert_plan->first_model_layer = 20;
                fixture.family.first_model_layer = 20;
                fixture.family.main_layer_count = 28;
                fixture.family.mtp_source_layers = {48};
                fixture.family.max_decode_rows = resolveMTPRetainedTargetQueryRows(fixture.rank.runtime.mtp);
                fixture.family.max_mtp_draft_depth = resolveMTPRetainedDraftCapacity(fixture.rank.runtime.mtp);
                fixture.policy = resolveMoEOverlayCapacityAdmissionPolicy(*fixture.config.moe_routed_expert_plan,
                    fixture.config, 1, 29, fixture.model.expert_count);
                auto request = fixture.request();
                request.pipeline_stage = FactoryPPStageConfig{.first_layer = 20, .last_layer = 48,
                    .has_embedding = false, .has_lm_head = true};
                switch (mutation)
                {
                case 0: fixture.family.mtp_source_layers = {49}; break;
                case 1: request.pipeline_stage->last_layer = 47; break;
                case 2: fixture.rank.last_layer = 48; break;
                case 3: fixture.family.main_layer_count = 29; break;
                case 4: fixture.family.first_model_layer = 48; break;
                case 5: fixture.model.mtp_layer_count = -1; break;
                case 6: fixture.model.n_layers = std::numeric_limits<int>::max(); break;
                default: break;
                }
                if (mutation == -1)
                {
                    const auto result = buildMoEOverlayMemoryPlanInputs(request, 8);
                    EXPECT_EQ(result.local_capacity.graph_family.first_model_layer, 20);
                    EXPECT_EQ(result.local_capacity.graph_family.main_layer_count, 28);
                    EXPECT_EQ(result.local_capacity.graph_family.routedLayerCapacity(), 29);
                    EXPECT_EQ(result.local_capacity.graph_family.mtp_source_layers, (std::vector<int>{48}));
                }
                else if (mutation == 6)
                    EXPECT_THROW((void)buildMoEOverlayMemoryPlanInputs(request, 8), std::overflow_error);
                else
                    EXPECT_THROW((void)buildMoEOverlayMemoryPlanInputs(request, 8), std::invalid_argument);
            }
    }

    /** @test Fixed-owner admission has an explicit global zero-residency entry for source48. */
    TEST(MoEOverlayMemoryPlanInputs, SeparatePredictorFixedOwnersIncludeOriginalRoutedSourceIndex)
    {
        test::Qwen4ExpSidecarFixture source;
        // This bounded terminal fixture executes main47 plus predictor48. Add
        // the real main expert-parent geometry needed by the CPU workspace
        // probe, without expanding any native payload or unrelated layers.
        for (const char *role : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"})
        {
            const bool down = std::string_view(role) == "ffn_down_exps";
            GGUFTensorInfo tensor{.name = std::string("blk.47.") + role + ".weight",
                .dimensions = down ? std::vector<uint64_t>{640, 2560, 512}
                                   : std::vector<uint64_t>{2560, 640, 512},
                .type = GGUFTensorType::Q8_0};
            test::Qwen4ExpSidecarFixture::sealBytes(tensor);
            source.main.tensors.push_back(std::move(tensor));
        }
        MemoryInputsFixture fixture(DeviceType::CPU);
        fixture.model = ModelMemoryProfile::fromGGUF(source.main, source.predictor,
            SharedPredictorMaterialization::Active);
        fixture.rank.first_layer = fixture.rank.last_layer = 47;
        fixture.rank.has_embedding = false;
        fixture.rank.has_lm_head = true;
        fixture.rank.primary_device = GlobalDeviceAddress::cpu();
        fixture.rank.runtime.max_seq_len = 32;
        fixture.rank.runtime.prefix_cache.enabled = false;
        fixture.rank.runtime.mtp.enabled = true;
        auto &overlay = *fixture.config.moe_routed_expert_plan;
        overlay.first_model_layer = 47;
        overlay.domains.front().scope = ExecutionDomainScope::SINGLE;
        overlay.domains.front().participants = {GlobalDeviceAddress::cpu()};
        fixture.execution = resolveMoEExpertOverlayExecutionPlan(fixture.config.moe_routed_expert_plan,
            {.current_world_rank = 0, .world_size = 1});
        fixture.family.first_model_layer = 47;
        fixture.family.main_layer_count = 1;
        fixture.family.mtp_source_layers = {48};
        fixture.family.max_decode_rows = resolveMTPRetainedTargetQueryRows(fixture.rank.runtime.mtp);
        fixture.family.max_mtp_draft_depth = resolveMTPRetainedDraftCapacity(fixture.rank.runtime.mtp);
        fixture.policy = resolveMoEOverlayCapacityAdmissionPolicy(overlay, fixture.config, 1, 2, fixture.model.expert_count);
        auto &observed = fixture.inventory.ranks.front();
        observed.cpu_cores = observed.cpu_worker_threads = 8;
        observed.cpu_execution = test::kSyntheticCPUExecutionGeometry;
        observed.cpu.memory_bytes = observed.cpu.free_memory_bytes = observed.cpu_memory_bytes = 32ull << 30;
        auto request = fixture.request();
        request.pipeline_stage = FactoryPPStageConfig{.first_layer = 47, .last_layer = 48,
            .has_embedding = false, .has_lm_head = true};
        const auto inputs = buildMoEOverlayMemoryPlanInputs(request, 8);
        const auto fixed = test::planWithRecordedHostServices(inputs.local_capacity);
        ASSERT_EQ(fixed.device_inputs.size(), 1u);
        const auto &residency = fixed.device_inputs.front().weight_residency;
        // The fixed contribution excludes every routed expert while retaining
        // its source-indexed owner slot. The quota phase alone charges experts.
        EXPECT_EQ(residency.selectedRoutedExpertsForLayer(47), 0);
        EXPECT_EQ(residency.selectedRoutedExpertsForLayer(48), 0);
        EXPECT_THROW((void)residency.selectedRoutedExpertsForLayer(49), std::out_of_range);
        EXPECT_EQ(fixed.device_inputs.front().last_layer, 47);
        EXPECT_TRUE(fixed.device_inputs.front().mtp_enabled);
        EXPECT_FALSE(fixed.host_demand_memory);
    }

// Requires a compiled CUDA/ROCm backend family: its subject prices or
// constructs GPU-native objects that do not exist in a CPU-only build.
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
    /** @test Complete source-owned fixed BOMs retain production prefix RAM/disk and dense predictor KV. */
    TEST(MoEOverlayMemoryPlanInputs, CompleteQwenSourcePrefixEnabledFixedBOMWholeAndPipeline)
    {
        test::Qwen4ExpPlanningGGUFFixture file;
        ModelLoader loader;
        ASSERT_TRUE(loader.loadModel(file.path()));
        test::Qwen4ExpSidecarFixture source;
        for (const auto &tensor : loader.getModel().tensors)
            if (!source.main.findTensor(tensor.name)) source.main.tensors.push_back(tensor);
        const auto profile = ModelMemoryProfile::fromGGUF(source.main,source.predictor,
            SharedPredictorMaterialization::Active);
        ASSERT_EQ(profile.mainLayerCount(),48);
        ASSERT_EQ(profile.totalLayerCount(),49);
        ASSERT_EQ(profile.flashNextSparseLayerCount(48,48),0u);
        for (const auto backend : {DeviceType::CPU,DeviceType::CUDA,DeviceType::ROCm})
            for (const auto interval : {std::pair{0,47},std::pair{0,7},std::pair{8,19},std::pair{20,47},
                                       std::pair{0,0},std::pair{1,1},std::pair{2,47}})
                for (const auto storage : {ImmutableRowStoragePreference::RAM,ImmutableRowStoragePreference::MemoryMapped})
                    for (const auto mode : {MoERebalanceRuntimeMode::Off,MoERebalanceRuntimeMode::Dynamic})
                    {
                        SCOPED_TRACE(::testing::Message()<<int(backend)<<'/'<<interval.first<<'/'<<interval.second<<'/'<<int(storage)<<'/'<<int(mode));
                        MemoryInputsFixture f(backend);
                        f.model=profile;
                        f.rank.first_layer=interval.first;
                        f.rank.last_layer=interval.second;
                        f.rank.has_embedding=interval.first==0;
                        f.rank.has_lm_head=interval.second==47;
                        f.rank.primary_device=GlobalDeviceAddress::fromLocalDeviceId(DeviceId{backend,0});
                        f.buckets={1,8,32,64,256,512};
                        f.rank.runtime.batch_size=1;
                        f.rank.runtime.moe_routed_prefill.overlay_segment_rows=512;
                        f.rank.runtime.max_seq_len=4096;
                        f.rank.runtime.kv_cache_precision=KVCachePrecision::FP16;
                        f.rank.runtime.mtp.enabled=true;
                        f.rank.runtime.mtp.draft_tokens=1;
                        f.rank.runtime.mtp.graph_capacity_draft_tokens=1;
                        f.rank.runtime.mtp.max_request_batch=1;
                        f.rank.runtime.ngram_table_policy.storage=storage;
                        f.rank.runtime.moe_rebalance.mode=mode;
                        auto &prefix=f.rank.runtime.prefix_cache;
                        prefix.enabled=true;
                        prefix.storage_mode=PrefixCacheStorageMode::Tiered;
                        prefix.block_size=64;
                        prefix.ram_budget_bytes=256ull<<20;
                        prefix.device_budget_bytes=512ull<<20;
                        prefix.disk_budget_bytes=1ull<<30;
                        prefix.disk_dir="/tmp/qfn-prefix-bom-metadata-only";
                        auto &overlay=*f.config.moe_routed_expert_plan;
                        overlay.first_model_layer=interval.first;
                        overlay.authority_execution=MoEOverlayAuthorityExecutionKind::HostResident;
                        overlay.domains.front().scope=ExecutionDomainScope::SINGLE;
                        overlay.domains.front().participants={f.rank.primary_device};
                        if(backend!=DeviceType::CPU)
                        {
                            overlay.topology=RoutedExpertPlacementTopology::TieredOverlay;
                            auto host=overlay.domains.front();
                            host.name="host-capacity";
                            host.backend=CollectiveBackendType::MPI;
                            host.participants={GlobalDeviceAddress::cpu()};
                            overlay.domains.push_back(host);
                            overlay.routed_tiers.push_back({.name="host-owners",.domain=host.name,.priority=38,.fallback=true});
                            overlay.routed_tiers.front().fallback=false;
                        }
                        f.config.moe_rebalance.mode=mode;
                        f.execution=resolveMoEExpertOverlayExecutionPlan(f.config.moe_routed_expert_plan,
                            {.current_world_rank=0,.world_size=1});
                        f.family.max_graph_rows=512;
                        f.family.first_model_layer=interval.first;
                        f.family.main_layer_count=interval.second-interval.first+1;
                        f.family.mtp_source_layers=f.rank.has_lm_head?std::vector<int>{48}:std::vector<int>{};
                        f.family.max_decode_rows=resolveMTPRetainedTargetQueryRows(f.rank.runtime.mtp);
                        f.family.max_mtp_draft_depth=resolveMTPRetainedDraftCapacity(f.rank.runtime.mtp);
                        f.policy=resolveMoEOverlayCapacityAdmissionPolicy(overlay,f.config,1,
                            f.family.routedLayerCapacity(),profile.expert_count);
                        auto &observed=f.inventory.ranks.front();
                        observed.cpu_cores=observed.cpu_worker_threads=8;
                        observed.cpu_execution=test::kSyntheticCPUExecutionGeometry;
                        observed.cpu.memory_bytes=observed.cpu.free_memory_bytes=observed.cpu_memory_bytes=256ull<<30;
                        if(backend!=DeviceType::CPU) observed.gpus.push_back({.type=backend,.local_device_id=0,
                            .memory_bytes=256ull<<30,.free_memory_bytes=256ull<<30,.compute_units=60});
                        // The admitted lane BOM consumes the same original main and
                        // retained predictor tensor directories as this full-source fixture.
                        auto manifest = buildMoEOverlayLayerWeightManifestFromGGUF(source.main,
                            f.family.main_layer_count, profile.expert_count, interval.first);
                        if (f.rank.has_lm_head) {
                            auto predictor = buildMoEOverlayLayerWeightManifestFromGGUF(
                                source.predictor, 1, profile.expert_count, 48);
                            manifest.insert(manifest.end(), predictor.begin(), predictor.end());
                        }
                        auto request=f.request();
                        request.original_expert_manifest = manifest;
                        request.native_source_placement=loader.nativeWeightSourcePlacement();
                        request.gpu_weight_load={.policy=GPUWeightLoadMemoryPolicy{},
                            .maximum_source_bytes=maximumGGUFTensorPayloadBytes(source.main)};
                        if(interval!=std::pair{0,47}) request.pipeline_stage=FactoryPPStageConfig{
                            .first_layer=interval.first,.last_layer=interval.second+1,
                            .has_embedding=f.rank.has_embedding,.has_lm_head=f.rank.has_lm_head};
                        if (backend != DeviceType::CPU && interval == std::pair{0,0})
                            request.snapshot_capacity = {.per_accelerator_bytes = 8192,
                                .effective_kv = GraphSnapshotMemoryCapacity::EffectiveKV{}};
                        auto inputs=buildMoEOverlayMemoryPlanInputs(request,512);
                        inputs.local_capacity.native_ordering_events=test::recordedNgramOrdering(f.rank.primary_device.toLocalDeviceId());
                        if (backend != DeviceType::CPU && mode == MoERebalanceRuntimeMode::Dynamic) {
                            auto missing = inputs.local_capacity;
                            missing.original_expert_manifest = {};
                            EXPECT_THROW((void)test::planWithRecordedHostServices(missing), std::invalid_argument);
                        }
                        const auto fixed=test::planWithRecordedHostServices(inputs.local_capacity);
                        ASSERT_NE(fixed.physical_memory_admission,nullptr);
                        const auto exact=MemoryPlanner::plan(profile,fixed.device_inputs);
                        size_t host_tier=0,archive=0;
                        for(const auto &resource:fixed.physical_memory_admission->plan().resources())
                        {
                            const auto *bill=exact.physicalPlan().find({resource.resource().world_rank,resource.resource().device});
                            ASSERT_NE(bill,nullptr);
                            for(const auto owner:{PhysicalMemoryOwner::PrefixHostTier,PhysicalMemoryOwner::PrefixDeviceTier,
                                PhysicalMemoryOwner::PrefixArchiveStaging}) EXPECT_EQ(resource.bytes(owner),bill->bytes(owner));
                            host_tier+=resource.bytes(PhysicalMemoryOwner::PrefixHostTier);
                            archive+=resource.bytes(PhysicalMemoryOwner::PrefixArchiveStaging);
                        }
                        EXPECT_GT(host_tier,0u);
                        EXPECT_GT(archive,0u);
                        const auto continuation=std::find_if(fixed.device_inputs.begin(),fixed.device_inputs.end(),
                            [](const auto &input){return input.execution_role==DeviceExecutionMemoryRole::ContinuationGraph;});
                        ASSERT_NE(continuation,fixed.device_inputs.end());
                        if (request.snapshot_capacity.valid())
                        {
                            ASSERT_TRUE(continuation->graph_snapshot_memory.serving_arenas);
                            const auto &arenas = *continuation->graph_snapshot_memory.serving_arenas;
                            EXPECT_EQ(arenas.scalarMainOwners(), 2u * profile.sparseQueryProgramCount());
                            EXPECT_EQ(arenas.wideMainOwners(), 1u);
                            EXPECT_EQ(arenas.conditionMainOwners(), 1u);
                            ASSERT_TRUE(continuation->graph_snapshot_memory.effective_kv);
                            EXPECT_EQ(continuation->graph_snapshot_memory.effective_kv->retained_arena_count, arenas.allOwners());
                        }
                        EXPECT_TRUE(continuation->prefix_cache.enabled);
                        EXPECT_EQ(continuation->prefix_cache.storage_mode,PrefixCacheStorageMode::Tiered);
                        EXPECT_EQ(continuation->prefix_cache.disk_budget_bytes,1ull<<30);
                        if(f.rank.has_lm_head) EXPECT_EQ(continuation->weight_residency.selectedRoutedExpertsForLayer(48),0);
                    }
    }
#endif // defined(HAVE_CUDA) || defined(HAVE_ROCM)

    /** @test Device type and authored parent boundary own retained MTP graph counts. */
    TEST(MoEOverlayMemoryPlanInputs, GenerationDeclarationOwnsSharedVerifierInventory)
    {
        for (const auto backend : {DeviceType::CUDA, DeviceType::ROCm})
        for (const auto domain : {DeviceGenerationExecutionDomain::NativeDomain,
                                  DeviceGenerationExecutionDomain::HostedBoundary})
        for (const bool terminal : {false, true})
        {
            MemoryInputsFixture fixture(backend);
            auto scope = fixture.stage(terminal ? 32 : 0, terminal ? 64 : 32, true);
            scope.generation_domain = domain;
            fixture.rank.runtime.mtp.graph_capacity_draft_tokens = 15;
            fixture.family.max_decode_rows = resolveMTPRetainedTargetQueryRows(fixture.rank.runtime.mtp);
            fixture.family.max_mtp_draft_depth = resolveMTPRetainedDraftCapacity(fixture.rank.runtime.mtp);
            auto request = fixture.request();
            request.pipeline_stage = scope;
            const auto result = buildMoEOverlayMemoryPlanInputs(request, 1);
            const auto family = resolveMTPVerifierGraphFamily(mtpVerifierExecutionRole(
                declaredDeviceGenerationExecutionPolicy(backend, domain)));
            const auto role = terminal ? MTPGenerationParentRole::Controller : MTPGenerationParentRole::PipelineFollower;
            const MTPGraphOwnerPlan owners(fixture.rank.runtime.mtp, family, role);
            EXPECT_EQ(result.local_capacity.generation_domain, domain);
            EXPECT_EQ(result.local_capacity.generation_parent_role, role);
            EXPECT_EQ(result.local_capacity.captured_graph_plan.resident_executables.auxiliary_executable_count,
                result.local_capacity.activation_graph_family_count + owners.generalAuxiliaryExecutableSlotCount());
            EXPECT_EQ(result.local_capacity.captured_graph_plan.resident_executables.bounded_helper_executable_count,
                owners.boundedHelperExecutableSlotCount());
            if (backend == DeviceType::CUDA && domain == DeviceGenerationExecutionDomain::HostedBoundary)
            {
                const MTPGraphOwnerPlan wrong(fixture.rank.runtime.mtp, MTPVerifierGraphFamily::BoundedBuckets, role);
                EXPECT_GT(owners.generalAuxiliaryExecutableSlotCount(), wrong.generalAuxiliaryExecutableSlotCount());
            }
            request.pipeline_stage->generation_domain = static_cast<DeviceGenerationExecutionDomain>(255);
            EXPECT_THROW(buildMoEOverlayMemoryPlanInputs(request, 1), std::invalid_argument);
        }
    }

    /** @test Whole-main programs multiply real prefill/runtime/fixed owners while preserving shared helpers. */
    TEST(MoEOverlayMemoryPlanInputs, QueryProgramsPricePrefillAndRuntimeOwnersAndPreserveSnapshots)
    {
        MemoryInputsFixture fixture(DeviceType::ROCm);
        auto scope = fixture.stage(0, 32, true);
        fixture.model.flash_next.emplace();
        fixture.model.n_layers = 64; // Flash Next counts main separately from its predictor.
        fixture.model.flash_next->sparse_decoder_layers = {64}; // Predictor only: one main program.
        fixture.rank.runtime.mtp.graph_capacity_draft_tokens = 15;
        fixture.family.max_decode_rows = resolveMTPRetainedTargetQueryRows(fixture.rank.runtime.mtp);
        fixture.family.max_mtp_draft_depth = resolveMTPRetainedDraftCapacity(fixture.rank.runtime.mtp);
        auto request = fixture.request();
        request.pipeline_stage = scope;
        request.snapshot_capacity = {.per_accelerator_bytes = 4096};
        const auto one = buildMoEOverlayMemoryPlanInputs(request, 1);
        fixture.model.flash_next->sparse_decoder_layers = {63, 64}; // Main QSA lies outside this owned stage.
        ASSERT_EQ(fixture.model.sparseQueryProgramCount(), 2u);
        const auto two = buildMoEOverlayMemoryPlanInputs(request, 1);
        const auto one_serving = resolveCapturedServingGraphMemoryInventory(
            {},
            fixture.rank.runtime.mtp,
            MTPVerifierGraphFamily::ExactRows,
            MTPGenerationParentRole::PipelineFollower,
            DeviceGenerationExecutionDomain::HostedBoundary,
            1u);
        const auto two_serving = resolveCapturedServingGraphMemoryInventory(
            {},
            fixture.rank.runtime.mtp,
            MTPVerifierGraphFamily::ExactRows,
            MTPGenerationParentRole::PipelineFollower,
            DeviceGenerationExecutionDomain::HostedBoundary,
            2u);
        EXPECT_EQ(two.model_graph_identity_count - one.model_graph_identity_count,
                  two_serving.fixed_executable_count - one_serving.fixed_executable_count + 3u);
        EXPECT_EQ(one.model_graph_identity_count - one_serving.fixed_executable_count, 3u); // Bucket + two reserves.
        EXPECT_EQ(two.model_graph_identity_count - two_serving.fixed_executable_count, 6u); // Both programs retain the bucket and two original runtime identities.
        EXPECT_EQ(two_serving.mtp_graph_owners.sidecarGraphSlots(), one_serving.mtp_graph_owners.sidecarGraphSlots());
        EXPECT_EQ(two_serving.mtp_graph_owners.boundedHelperExecutableSlotCount(),
                  one_serving.mtp_graph_owners.boundedHelperExecutableSlotCount());
        EXPECT_EQ(two.local_capacity.captured_graph_plan.resident_executables.auxiliary_executable_count,
                  two.local_capacity.activation_graph_family_count + two_serving.mtp_graph_owners.generalAuxiliaryExecutableSlotCount());
        EXPECT_EQ(two.local_capacity.captured_graph_plan.resident_executables.model_graph_topology_variant_count, 1u);
        request.model_graph_topology_variant_count = 2;
        const auto diagnostics = buildMoEOverlayMemoryPlanInputs(request, 1);
        EXPECT_EQ(diagnostics.model_graph_identity_count, two.model_graph_identity_count);
        EXPECT_EQ(diagnostics.local_capacity.captured_graph_plan.resident_executables.auxiliary_executable_count,
                  two.local_capacity.captured_graph_plan.resident_executables.auxiliary_executable_count);
        EXPECT_EQ(diagnostics.local_capacity.captured_graph_plan.resident_executables.model_graph_topology_variant_count, 2u);
    }

}
